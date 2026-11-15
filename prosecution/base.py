from __future__ import annotations
from langchain.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory
from agent import Agent, AgentType
from utils import extract_boolean_response

class ProsecutionAgent(Agent):
    type = AgentType.PROSECUTION
  
    name = "Baseline"
    description = "This is the baseline prosecution agent, using the same prompt as the direct+explain prompt in the paper."
    base_prompt = (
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
    )

    def __init__(self, model):
        super().__init__(model)

        self.chains = {}
        self.chains["evaluate"] = self.create_chain(self.base_prompt)
      
    def evaluate(self, state):
          history = state.get("prosecution_messages", [])
  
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
              "prosecution_messages": [human_message, response],
              "prosecution_result": response.text,
              "prosecution_verdict":  extract_boolean_response(response.text),
              "prosecution_explanation": self.extract_explanation(response.text)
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