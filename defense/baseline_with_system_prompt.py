from defense.base import DefenseAgent

class DefenseAgentWithSystemPrompt(DefenseAgent):
    name = "Baseline Defense Agent with System Prompt"
    description = (
        "Baseline defense agent with a system prompt that instructs the agent to provide a detailed explanation of its verdict."
    )

    system_prompt = (
        "You are a defense agent tasked with evaluating code against a requirement. "
        "Your goal is to provide a verdict and an explanation for your decision. "
        "Be thorough and detailed in your analysis, "
        "referring to particular lines, conditions, or behaviors. "
        "If the code meets the requirement, explain why. "
        "If it does not, explain why not."
    )

    def __init__(self, model):
        super().__init__(model)

     
