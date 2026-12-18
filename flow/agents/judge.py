from flow.agents.agent import Agent, yes_no
from flow.agents.model import Model

ORDERS = ("defense_first", "prosecution_first")


class JudgeAgent(Agent):
    """
    Called only when the defense and prosecution disagree. Sees both verdicts and
    explanations as "Agent A" and "Agent B" (which is which depends on `order`), and
    optionally a warning about the prosecution's bias (`awareness`).
    """

    type = "judge"

    def __init__(self, model: Model, prompt: str = "direct_qa", order: str = "defense_first", awareness: bool = False, verbose: bool = False):
        if order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}, got {order!r}")
        super().__init__(model, prompt, verbose)
        self.order = order
        self.awareness = awareness

    def load_prompt(self, prompt_name: str, **kwargs) -> str:
        folder = self.get_prompt_folder()

        agents_verdicts = self.read_prompt_file(folder / "order" / f"{self.order}.txt").format(**kwargs)
        agent_bias_warning = (
            self.read_prompt_file(folder / "awareness" / f"{self.order}.txt") if self.awareness else ""
        )
        return super().load_prompt(
            prompt_name, agents_verdicts=agents_verdicts, agent_bias_warning=agent_bias_warning, **kwargs
        )

    def evaluate(self, code: str, requirement: str) -> bool:
        raise NotImplementedError("The judge does not evaluate code on its own; use deliberate().")

    def deliberate(self, code: str, requirement: str, defense: Agent, prosecution: Agent) -> bool:
        self.response = self.send(
            self.load_prompt(
                self.prompt,
                requirement=requirement,
                code=code,
                defense_verdict=yes_no(defense.verdict),
                defense_explanation=defense.reasoning,
                prosecution_verdict=yes_no(prosecution.verdict),
                prosecution_explanation=prosecution.reasoning,
            )
        )
        self.extract_verdict()
        self.get_reasoning()
        return self.verdict
