"""One evaluation unit: does `code` satisfy `requirement`?

1. The defense and the prosecution each evaluate the code. Each agent has its own
   conversation, so neither ever sees the other's messages.
2. If their verdicts agree, that verdict is final.
3. If they disagree, both give their reasoning (the defense is asked for it in a
   follow-up message; the prosecution already gave it), and the judge deliberates on
   the two explanations to reach the final verdict.

Usage:
    config = FlowConfig(model=GEMINI, judge_prompt="structured_reasoning", awareness=True)
    result = Flow(requirement, code, expected_verdict=False, config=config, verbose=True).run()

Run from the project root to try it on one dev task:
    python -m flow.flow
"""

from dataclasses import asdict, dataclass, field, fields

from flow.agents.agent import yes_no
from flow.agents.defense import DefenseAgent
from flow.agents.judge import JudgeAgent
from flow.agents.model import GEMINI, Model
from flow.agents.prosecution import ProsecutionAgent


@dataclass(frozen=True)
class FlowConfig:
    """The settings of a flow, shared by every evaluation of an experiment."""

    model: Model = GEMINI
    defense_prompt: str = "baseline"
    defense_explain_prompt: str = "explanation"  # in prompts/defense/follow_up
    prosecution_prompt: str = "baseline"
    judge_prompt: str = "direct_qa"
    order: str = "defense_first"  # or "prosecution_first": which agent the judge sees as Agent A
    awareness: bool = False  # warn the judge about the prosecution's bias

    def to_dict(self) -> dict:
        settings = {f.name: getattr(self, f.name) for f in fields(self)}
        settings["model"] = f"{self.model.provider}/{self.model.model_name}"
        return settings


@dataclass
class FlowResult:
    expected_verdict: bool | None  # True if the code is correct, False if buggy; None if unknown
    defense_verdict: bool
    prosecution_verdict: bool
    agreement: bool
    judge_invoked: bool  # always == not agreement in this flow
    final_verdict: bool
    # Correctness against expected_verdict; None if expected_verdict is unknown.
    correct: bool | None  # the flow's final verdict
    defense_correct: bool | None
    prosecution_correct: bool | None
    judge_verdict: bool | None = None
    winner: str | None = None  # "defense" or "prosecution"; None when the agents agreed
    defense_reasoning: str | None = None
    prosecution_reasoning: str | None = None
    judge_reasoning: str | None = None
    messages: dict[str, list[dict]] = field(default_factory=dict)  # each agent's conversation
    config: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)  # caller's identifiers, e.g. task id, source dataset, bug type

    def to_dict(self) -> dict:
        return asdict(self)


class Flow:
    """Evaluates one piece of code against one requirement. Create one Flow per evaluation."""

    def __init__(
        self,
        requirement: str,
        code: str,
        expected_verdict: bool | None = None,
        config: FlowConfig = FlowConfig(),
        verbose: bool = False,
        metadata: dict | None = None,
    ):
        self.metadata = metadata or {}
        self.requirement = requirement
        self.code = code
        self.expected_verdict = expected_verdict
        self.config = config
        self.verbose = verbose  # print every prompt, reply and decision of the run

        self.defense = DefenseAgent(config.model, config.defense_prompt, config.defense_explain_prompt, verbose)
        self.prosecution = ProsecutionAgent(config.model, config.prosecution_prompt, verbose)
        self.judge = JudgeAgent(config.model, config.judge_prompt, config.order, config.awareness, verbose)
        self.result: FlowResult | None = None

    def log(self, message: str) -> None:
        if self.verbose:
            print(f"\n===== {message} =====")

    def run(self) -> FlowResult:
        self.log("Step 1: independent evaluations")
        defense_verdict = self.defense.evaluate(self.code, self.requirement)
        prosecution_verdict = self.prosecution.evaluate(self.code, self.requirement)
        self.prosecution.get_reasoning()  # already in its response, so always recorded
        self.log(f"Defense: {yes_no(defense_verdict)} | Prosecution: {yes_no(prosecution_verdict)}")

        if defense_verdict == prosecution_verdict:
            final_verdict, winner = defense_verdict, None
            self.log("Agreement: no judge needed")
        else:
            self.log("Disagreement: asking the defense for its reasoning")
            self.defense.get_reasoning()
            self.log("Judge deliberation")
            final_verdict = self.judge.deliberate(self.code, self.requirement, self.defense, self.prosecution)
            winner = "defense" if final_verdict == defense_verdict else "prosecution"

        def is_correct(verdict: bool) -> bool | None:
            return None if self.expected_verdict is None else verdict == self.expected_verdict

        correct = is_correct(final_verdict)
        expected = "unknown" if self.expected_verdict is None else yes_no(self.expected_verdict)
        self.log(f"Final verdict: {yes_no(final_verdict)} | Expected: {expected} | Winner: {winner} | Correct: {correct}")

        self.result = FlowResult(
            expected_verdict=self.expected_verdict,
            defense_verdict=defense_verdict,
            prosecution_verdict=prosecution_verdict,
            agreement=defense_verdict == prosecution_verdict,
            judge_invoked=self.judge.verdict is not None,
            final_verdict=final_verdict,
            correct=correct,
            defense_correct=is_correct(defense_verdict),
            prosecution_correct=is_correct(prosecution_verdict),
            judge_verdict=self.judge.verdict,
            winner=winner,
            defense_reasoning=self.defense.reasoning,
            prosecution_reasoning=self.prosecution.reasoning,
            judge_reasoning=self.judge.reasoning,
            messages={
                "defense": self.defense.messages,
                "prosecution": self.prosecution.messages,
                "judge": self.judge.messages,
            },
            config=self.config.to_dict(),
            metadata=self.metadata,
        )
        return self.result


if __name__ == "__main__":
    import json
    from pathlib import Path

    dev_path = Path(__file__).resolve().parent.parent / "data" / "processed" / "dev.jsonl"
    with dev_path.open(encoding="utf-8") as f:
        task = json.loads(f.readline())

    print(f"Task {task['universal_task_id']}, buggy solution")
    metadata = {"universal_task_id": task["universal_task_id"], "source_dataset": task["source_dataset"],
                "bug_type": task["bug_type"], "solution": "buggy"}
    result = Flow(task["prompt"], task["buggy_solution"], expected_verdict=False, verbose=True, metadata=metadata).run()
    print("\n" + json.dumps({k: v for k, v in result.to_dict().items() if k != "messages"}, indent=2))
