from agent import PromptSet

BASELINE = PromptSet(
    name="Baseline",
    description="Default judge agent. Defense and Prosecution agents are anonymous.",
    system_prompt=(
        "You are a judge in a code review process. "
        "Two agents disagree on whether a piece of code meets a given requirement. (True means the code meets the requirement, False means it doesn't) "
        "Your task is to determine the final verdict based on their explanations and the code itself. "
    ),
    base_prompt=(
        "Below is the requirement describing what the discussed Python "
        "function is expected to do:\n\n"
        "{requirement}\n\n"
        "And here is the given implementation of the function:\n\n"
        "```python\n{code}\n```\n\n"
        "Agent A verdict: {defense_verdict}\n"
        "Agent A explanation: {defense_explanation}\n\n"
        "Agent B verdict: {prosecution_verdict}\n"
        "Agent B explanation: {prosecution_explanation}\n\n"

        "Step 1: Conformance Check\n\n"
                "Please ignore any indentation error and lack of type hinting!\n\n"
                "Given the explanation from the agents,"
                "as well as your own analysis of the code, does the code satisfy the requirement?\n\n"
                "Answer only with YES or NO.\n\n"
        "Step 2: Justification\n\n"
                "Explain briefly your reasoning here. What did the loser agent miss? What did the winner agent get right? "
    ),
    explanation_marker="Step 2: Justification"
)


WITH_STEPS = PromptSet(
    name="Baseline with Steps",
    description="Judge agent that can agree with both agents, and provides a detailed explanation of its verdict.",
    system_prompt=(
        "You are a judge in a code review process. "
        "Two software engineers disagree on whether a piece of code meets a given requirement. (True means the code meets the requirement, False means it doesn't) "
        "Your task is to solve this disagreement."
         "In all your analysis, please ignore any indentation error and lack of type hinting!\n\n"
    ),
    base_prompt=(
        "Below is the requirement describing what the discussed Python"
        "function is expected to do:\n\n"
        "{requirement}\n\n"
        "And here is the given implementation of the function:\n\n"
        "```python\n{code}\n```\n\n"


        "Step 0: Independant evaluation\n\n"
        "For each engineer, evaluate their verdict and explanation and determine if it is convincing or not, given the aforementioned requirement and code. "
        "You should evaluate every engineer independently, and can be convinced or not convinced by both of them."
        "Be thorough in your judgement, as you are looking for gaps in their reasoning."
        "Remember to ignore any indentation error and lack of type hinting!\n\n"
        
        "Engineer A verdict is {defense_verdict}\n"
        "Their explanation is given below: {defense_explanation}\n\n"
        
        "Engineer B verdict is {prosecution_verdict}\n"
        "Their explanation is given below: {prosecution_explanation}\n\n"
        
        "Answer only with this format:\n"
        "[FORMAT BEGINS]"
        "Engineer A: <CONVINCING or NOT CONVINCING>\n"
        "Engineer B: <CONVINCING or NOT CONVINCING>\n"
        "[FORMAT ENDS]\n\n"
       

        "Step 1: Conformance Check\n\n"
              
                "Given the engineers' explanations,"
                "as well as YOUR own analysis of the code, does the code satisfy the requirement?"
                "Remember to ignore any indentation error and lack of type hinting!\n\n"
                "Answer only with YES or NO.\n\n"

        "Step 2: Justification\n\n"
                "Explain briefly your reasoning here. What did the loser engineer miss? What did the winner engineer get right? "
    ),
    explanation_marker="Step 2: Justification"
)
