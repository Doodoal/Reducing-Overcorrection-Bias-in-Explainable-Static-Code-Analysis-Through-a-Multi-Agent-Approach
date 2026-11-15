from __future__ import annotations
from langchain.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory
from agent import Agent, AgentType
from utils import extract_boolean_response

class DefenseAgent(Agent):
    type = AgentType.DEFENSE

    name = "Baseline"

    description = "Baseline defense agent, using the same prompt as the direct prompt in the paper."

    base_prompt = (
        "Below is a requirement describing what a Python "
        "function is expected to do:\n\n"
        "{requirement}\n\n"
        "And here is the implementation of the function:\n\n"
        "```python\n{code}\n```\n\n"
        "Please ignore any indentation error and lack of "
        "type hinting! Does the code satisfy the requirement?\n\n"
        "Answer only with YES or NO."
    )

    explain_prompt = (
        "Give a BRIEF explanation of your previous answer, "
        "referring to particular lines, conditions, or behaviors. "
        "If the code meets the requirement, explain why. "
        "If it does not, explain why not."
    )


    def __init__(self, model):
        super().__init__(model)

        self.chains = {}
        self.chains["evaluate"] = self.create_chain(self.base_prompt)
        self.chains["explain"] = self.create_chain(self.explain_prompt)

    def evaluate(self, state):
           history = state.get("defense_messages", [])
   
           response = self.invoke(
               self.chains["evaluate"],
               {
                   "requirement": state["requirement"],
                   "code": state["code"]
               },
               history
           )
   
           human_message = HumanMessage(
               content=self.base_prompt.format(
                   requirement=state["requirement"],
                   code=state["code"]
               )
           )
   
           return {
               "defense_messages": [human_message, response],
               "defense_result": response.text,
               "defense_verdict": extract_boolean_response(response.text),
                "defense_explanation": "Not requested by Judge. Explanation will be provided if requested."
           }

    def explain(self, state):
        history = state.get("defense_messages", [])

        response = self.invoke(
            self.chains["explain"],
            {},
            history
        )

        human_message = HumanMessage(
            content=self.explain_prompt
        )

      

        return {
            "defense_messages": [human_message, response],
            "defense_explanation": response.text
        }
   
