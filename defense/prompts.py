from agent import PromptSet

_EXPLAIN_PROMPT = (
    "Give a BRIEF explanation of your previous answer, "
    "referring to particular lines, conditions, or behaviors. "
    "If the code meets the requirement, explain why. "
    "If it does not, explain why not."
)

BASELINE = PromptSet(
    name="Baseline",
    description="Baseline defense agent, using the same prompt as the direct prompt in the paper.",
    base_prompt=(
        "Below is a requirement describing what a Python "
        "function is expected to do:\n\n"
        "{requirement}\n\n"
        "And here is the implementation of the function:\n\n"
        "```python\n{code}\n```\n\n"
        "Please ignore any indentation error and lack of "
        "type hinting! Does the code satisfy the requirement?\n\n"
        "Answer only with YES or NO."
    ),
    explain_prompt=_EXPLAIN_PROMPT
)


WITH_SYSTEM_PROMPT = PromptSet(
    name="Baseline Defense Agent with System Prompt",
    description=(
        "Baseline defense agent with a system prompt that instructs the agent to provide a detailed explanation of its verdict."
    ),
    system_prompt=(
        "You are a software engineer tasked with evaluating Python code against a requirement."
        "Please ignore any indentation error and lack of type hinting!\n\n"
    ),
    base_prompt=(
            "Below is a requirement describing what a Python "
            "function is expected to do:\n\n"
            "{requirement}\n\n"
            "And here is the implementation of the function:\n\n"
            "```python\n{code}\n```\n\n"
            "Does the code satisfy the requirement?\n\n"
            "Answer only with YES or NO."
        ),
    explain_prompt=_EXPLAIN_PROMPT
)