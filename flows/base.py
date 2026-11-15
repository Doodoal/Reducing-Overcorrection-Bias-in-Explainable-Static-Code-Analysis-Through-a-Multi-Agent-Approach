from typing import TypedDict, Annotated
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from defense.base import DefenseAgent
from prosecution.base import ProsecutionAgent
from judge.base import JudgeAgent
from models import GEMINI
from utils import compare_verdicts
from evaluation import TestCase, TestDataSet

class AgentState(TypedDict):
    requirement: str
    code: str
    expected_verdict: bool
    defense_verdict: bool
    prosecution_verdict: bool
    final_verdict: bool | None

    final_verdict_explanation: str | None

    agreement: bool
    judge_needed: bool
    
    prosecution_result: str
    prosecution_explanation: str

    defense_result: str
    defense_explanation: str

    judge_result: str

    defense_messages: Annotated[list[AnyMessage], add_messages]    
    prosecution_messages: Annotated[list[AnyMessage], add_messages]
    judge_messages: Annotated[list[AnyMessage], add_messages]


def route_after_comparison(state: AgentState):
    if state["defense_verdict"] == state["prosecution_verdict"]:
        return "agreement"
    return "disagreement"



class Flow:
    """
    To change the flow, just overwrite the build_graph method. Pay attention to the attributes of the AgentState class, as they are used to pass information between the nodes in the graph.
    """
    name = "Baseline flow"
    description = "This is the baseline flow, where the defense and prosecution agents evaluate the code in parallel, and if they disagree, a judge agent deliberates."
    defense: DefenseAgent
    prosecution: ProsecutionAgent
    judge: JudgeAgent
    result: dict

    def __init__(self, defense: DefenseAgent, prosecution: ProsecutionAgent, judge: JudgeAgent = None):
        self.defense = defense
        self.prosecution = prosecution
        self.judge = judge
        self.build_graph()

    def build_graph(self):

        self.builder = StateGraph(AgentState)

        # Add nodes
        self.builder.add_node("defense_evaluation", self.defense.evaluate)
        self.builder.add_node("defense_explanation", self.defense.explain)
        self.builder.add_node("prosecution_evaluation", self.prosecution.evaluate)
        self.builder.add_node("verdicts_comparison", compare_verdicts)
        self.builder.add_node("judge_deliberation", self.judge.deliberate)

        # Initial parallel evaluations
        self.builder.add_edge(START, "defense_evaluation")
        self.builder.add_edge(START, "prosecution_evaluation")

        # Wait for both evaluations
        self.builder.add_edge("defense_evaluation", "verdicts_comparison")
        self.builder.add_edge("prosecution_evaluation", "verdicts_comparison")

        # Route based on agreement
        self.builder.add_conditional_edges(
            "verdicts_comparison",
            route_after_comparison,
            {
                "agreement": END,
                "disagreement": "defense_explanation"
            }
        )

        # Explanation followed by judge deliberation
        self.builder.add_edge("defense_explanation", "judge_deliberation")
        self.builder.add_edge("judge_deliberation", END)
        # Compile with a checkpointer
        memory = InMemorySaver()
        self.graph = self.builder.compile(checkpointer=memory)


    def run(self, requirement: str, code: str, thread_id: str):
        result = self.graph.invoke(
            {
                "requirement": requirement,
                "code": code
            },
            config={
                "configurable": {
                    "thread_id": thread_id
                }
            }
        )
        self.result = result
        return result

