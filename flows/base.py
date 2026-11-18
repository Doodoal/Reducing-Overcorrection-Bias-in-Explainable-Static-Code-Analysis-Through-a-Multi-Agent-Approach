import asyncio
import inspect
import logging
import threading
import uuid
from pydantic import BaseModel
from google.adk.events import Event
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.workflow import FunctionNode, JoinNode, Workflow
from defense.base import DefenseAgent
from prosecution.base import ProsecutionAgent
from judge.base import JudgeAgent
from utils import compare_verdicts

APP_NAME = "code_review_flow"
USER_ID = "evaluator"


class _HideReportedNodeErrors(logging.Filter):
    """
    ADK logs every failing node with its full traceback, then raises the
    error to Flow.run, where evaluation.py reports it in one line and keeps
    the traceback in skipped.jsonl. Hide ADK's copy: with rate limits it is
    a wall of text for every failed request.
    """
    MESSAGES = ("Node execution failed with exception", "Root node %s failed.")

    def filter(self, record):
        return record.msg not in self.MESSAGES


for _logger_name in ("google_adk.google.adk.workflow._node_runner", "google_adk.google.adk.runners"):
    logging.getLogger(_logger_name).addFilter(_HideReportedNodeErrors())

Messages = list[dict[str, str]]  # [{"type": "human" | "ai", "content": ...}]


class FlowState(BaseModel):
    """
    Schema of the ADK session state shared by the nodes of a flow.

    ADK checks every write against it: a step that returns an undeclared key
    (e.g. a typo) or a value of the wrong type fails instead of silently
    adding a new key. Declare new fields here when a flow needs them.
    """
    # Inputs of a run
    run_id: str
    requirement: str
    code: str

    defense_verdict: bool | None = None
    defense_result: str | None = None
    defense_explanation: str | None = None
    defense_messages: Messages = []

    prosecution_verdict: bool | None = None
    prosecution_result: str | None = None
    prosecution_explanation: str | None = None
    prosecution_messages: Messages = []

    agreement: bool | None = None
    judge_needed: bool | None = None
    judge_result: str | None = None
    judge_messages: Messages = []

    final_verdict: bool | None = None
    final_verdict_explanation: str | None = None
    winner: str | None = None


def route_after_comparison(state: dict):
    if state["defense_verdict"] == state["prosecution_verdict"]:
        return "agreement"
    return "disagreement"


def step(func, name: str, router=None) -> FunctionNode:
    """
    Wrap a `func(state) -> dict` step as an ADK workflow node.

    The returned dict is written to the session state. If a router is given,
    it is called with the updated state and its return value is emitted as
    the route that the graph's conditional edges match on.
    """
    async def run(ctx):
        state = ctx.state.to_dict()
        updates = func(state)
        if inspect.isawaitable(updates):
            updates = await updates
        updates = updates or {}

        # Assigning through ctx.state validates against the FlowState schema.
        for key, value in updates.items():
            ctx.state[key] = value

        route = router({**state, **updates}) if router else None
        return Event(route=route) if route is not None else None

    return FunctionNode(func=run, name=name)


def end_node() -> FunctionNode:
    """A no-op node marking where a branch of the flow finishes."""
    def end():
        return None

    # Not "end": that is a reserved word in Mermaid diagrams.
    return FunctionNode(func=end, name="END")


# ADK is async. Flow.run is called from many worker threads (see
# evaluation.py), so every flow runs on one shared background event loop.
_loop = None
_loop_lock = threading.Lock()


def run_coroutine(coroutine):
    global _loop
    with _loop_lock:
        if _loop is None:
            _loop = asyncio.new_event_loop()
            threading.Thread(target=_loop.run_forever, daemon=True).start()
    return asyncio.run_coroutine_threadsafe(coroutine, _loop).result()



class Flow:
    """
    To change the flow, just overwrite the build_graph method. Nodes exchange data through the session state, whose fields are declared in FlowState.
    """
    name = "Baseline flow"
    description = "This is the baseline flow, where the defense and prosecution agents evaluate the code in parallel, and if they disagree, a judge agent deliberates."
    state_schema = FlowState
    defense: DefenseAgent
    prosecution: ProsecutionAgent
    judge: JudgeAgent
    result: dict

    def __init__(self, defense: DefenseAgent, prosecution: ProsecutionAgent, judge: JudgeAgent = None):
        self.defense = defense
        self.prosecution = prosecution
        self.judge = judge
        self.graph = self.build_graph()
        self.session_service = InMemorySessionService()
        self.runner = Runner(
            app_name=APP_NAME,
            node=self.graph,
            session_service=self.session_service
        )

    def build_graph(self) -> Workflow:

        # Nodes
        defense_evaluation = step(self.defense.evaluate, "defense_evaluation")
        defense_explanation = step(self.defense.explain, "defense_explanation")
        prosecution_evaluation = step(self.prosecution.evaluate, "prosecution_evaluation")
        evaluations_done = JoinNode(name="evaluations_done")
        verdicts_comparison = step(compare_verdicts, "verdicts_comparison", router=route_after_comparison)
        judge_deliberation = step(self.judge.deliberate, "judge_deliberation")
        end = end_node()

        return Workflow(
            name="baseline_flow",
            state_schema=self.state_schema,
            edges=[
                # Initial parallel evaluations, then wait for both
                ("START", (defense_evaluation, prosecution_evaluation), evaluations_done, verdicts_comparison),

                # Route based on agreement
                (verdicts_comparison, {
                    "agreement": end,
                    "disagreement": defense_explanation
                }),

                # Explanation followed by judge deliberation
                (defense_explanation, judge_deliberation, end)
            ]
        )

    def agents(self):
        return [agent for agent in (self.defense, self.prosecution, self.judge) if agent is not None]

    def draw_mermaid(self) -> str:
        """Mermaid flowchart of the workflow graph (used in the HTML report)."""
        def node_id(node):
            return "START" if node.name == "__START__" else node.name

        lines = ["flowchart TD"]
        for edge in self.graph.graph.edges:
            arrow = f"-->|{edge.route}|" if edge.route is not None else "-->"
            lines.append(f"    {node_id(edge.from_node)} {arrow} {node_id(edge.to_node)}")
        return "\n".join(lines)

    async def run_async(self, requirement: str, code: str, thread_id: str) -> dict:
        # Each run (including each retry of the same evaluation) gets fresh
        # sessions, so a failed attempt never leaks into the next one.
        run_id = f"{thread_id}-{uuid.uuid4().hex[:8]}"
        initial_state = self.state_schema(run_id=run_id, requirement=requirement, code=code)

        await self.session_service.create_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id=run_id,
            state=initial_state.model_dump()
        )

        try:
            # Read the stream to the end even after an error: when one
            # parallel node fails, the workflow still has to stop the others.
            # Raising here at once would delete the sessions below while those
            # nodes are still running (they then fail with SessionNotFoundError).
            error = None
            async for event in self.runner.run_async(user_id=USER_ID, session_id=run_id):
                if event.error_code and error is None:
                    error = RuntimeError(f"{event.error_code}: {event.error_message}")
            if error is not None:
                raise error

            session = await self.session_service.get_session(
                app_name=APP_NAME, user_id=USER_ID, session_id=run_id
            )
            return dict(session.state)

        finally:
            await self.session_service.delete_session(
                app_name=APP_NAME, user_id=USER_ID, session_id=run_id
            )
            for agent in self.agents():
                await agent.end_session(run_id)

    def run(self, requirement: str, code: str, thread_id: str) -> dict:
        result = run_coroutine(self.run_async(requirement, code, thread_id))
        self.result = result
        return result
