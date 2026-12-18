from flow.agents.agent import Agent
from flow.agents.model import Model


class ProsecutionAgent(Agent):
    """Gives its reasoning in its first response; get_reasoning() parses it from there."""

    type = "prosecution"

    def __init__(self, model: Model, prompt: str = "adjusted_baseline", verbose: bool = False):
        super().__init__(model, prompt, verbose)
