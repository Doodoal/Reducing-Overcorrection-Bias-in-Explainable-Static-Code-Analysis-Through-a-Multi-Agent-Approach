from flow.agents.agent import Agent, parse_reasoning
from flow.agents.model import Model


class DefenseAgent(Agent):
    type = "defense"

    def __init__(self, model: Model, prompt: str = "adjusted_baseline", explain_prompt: str = "explanation", verbose: bool = False):
        super().__init__(model, prompt, verbose)
        self.explain_prompt = explain_prompt  # file name in prompts/defense/follow_up, without ".txt"

    def get_reasoning(self) -> str:
        """Ask the agent, in the same conversation, to explain its previous answer."""
        follow_up = self.read_prompt_file(self.get_prompt_folder() / "follow_up" / f"{self.explain_prompt}.txt")
        reply = self.send(follow_up)
        self.reasoning = parse_reasoning(reply)
        return self.reasoning
