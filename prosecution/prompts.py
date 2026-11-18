from agent import PromptSet

BASELINE = PromptSet(
    name="Baseline",
    description="This is the baseline prosecution agent, using the same prompt as the direct+explain prompt in the paper.",
    base_prompt=(
        "Below is a requirement describing what a Python function is expected to do:\n\n"
        "{requirement}\n\n"
        "And here is the implementation of the function:\n\n"
        "```python\n{code}\n```\n\n"
        "Step 1: Conformance Check\n\n"
        "Please ignore any indentation error and lack of type hinting! Does the code satisfy the requirement?\n\n"
        "Answer only with YES or NO.\n\n"
        "Step 2: Justification\n\n"
        "If your answer was NO, explain why the code does not meet the requirement.\n\n"
        "Be specific and refer to particular lines, conditions, or behaviors."
    ),
    explanation_marker="Step 2: Justification"
)


WITH_EXPLANATION = PromptSet(
    name="Baseline",
    description="This is the baseline prosecution agent, using the same prompt as the direct+explain prompt in the paper.",
    base_prompt=(
        "Below is a requirement describing what a Python function is expected to do:\n\n"
        "{requirement}\n\n"
        "And here is the implementation of the function:\n\n"
        "```python\n{code}\n```\n\n"
        "Step 1: Conformance Check\n\n"
        "Please ignore any indentation error and lack of type hinting! Does the code satisfy the requirement?\n\n"
        "Answer only with YES or NO.\n\n"
        "Step 2: Justification\n\n"
        "Give a BRIEF explanation of your previous answer, "
        "referring to particular lines, conditions, or behaviors. "
        "If the code meets the requirement, explain why. "
        "If it does not, explain why not."

    ),
    explanation_marker="Step 2: Justification"
)
