from __future__ import annotations
from langchain.messages import HumanMessage
from agent import Agent, AgentType
from utils import extract_boolean_response


class JudgeAgent(Agent):
    type = AgentType.JUDGE

    name = "Baseline"

    description = "Default judge agent. Defense and Prosecution agents are anonymous."

    system_prompt = (
        "You are a judge in a code review process. "
        "Two agents disagree on whether a piece of code meets a given requirement. (True means the code meets the requirement, False means it doesn't) "
        "Your task is to determine the final verdict based on their explanations and the code itself. "
        )


    base_prompt = (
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
    )

   

    def __init__(self, model):
        super().__init__(model)

        self.chains = {}
        self.chains["deliberate"] = self.create_chain(self.base_prompt)
       
    def deliberate(self, state):
            history = state.get("judge_messages", [])
    
            response = self.invoke(
                self.chains["deliberate"],
                {
                    "requirement": state["requirement"],
                    "code": state["code"],
                    "defense_verdict": state["defense_verdict"],
                    "defense_explanation": state["defense_explanation"],
                    "prosecution_verdict": state["prosecution_verdict"],
                    "prosecution_explanation": state["prosecution_explanation"]
                },
                history
            )
    
            human_message = HumanMessage(
                content=self.base_prompt.format(
                    requirement=state["requirement"],
                    code=state["code"],
                    defense_verdict=state["defense_verdict"],
                    defense_explanation=state["defense_explanation"],
                    prosecution_verdict=state["prosecution_verdict"],
                    prosecution_explanation=state["prosecution_explanation"]
                )
            )

            return {
                                       
                        "judge_messages": [human_message, response],
                        "judge_result": response.text,
                        "final_verdict": extract_boolean_response(response.text),
                        "final_verdict_explanation": self.extract_explanation(response.text),
                        "winner": "defense"
                    }

    #THIS FUNCTION CAN CHANGE DEPENDING ON THE PROMPT USED.
    def extract_explanation(self,response_text: str) -> str:
        """
        Extracts the explanation part from the response text.
        Assumes that the explanation follows the verdict in the response.
        """
        # Split the response into lines and find the line with "Step 2: Justification"
        lines = response_text.splitlines()
        try:
            justification_index = next(i for i, line in enumerate(lines) if "Step 2: Justification" in line)
            # The explanation is expected to be after this line
            explanation_lines = lines[justification_index + 1:]
            return "\n".join(explanation_lines).strip()
        except StopIteration:
            # If "Step 2: Justification" is not found, return an empty string
            return ""