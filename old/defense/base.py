from __future__ import annotations
from agent import Agent, AgentType
from defense import prompts
from utils import extract_boolean_response


class DefenseAgent(Agent):
    type = AgentType.DEFENSE
    default_prompts = prompts.BASELINE

    async def evaluate(self, state):
        messages = await self.invoke(
            self.prompts.base_prompt,
            {
                "requirement": state["requirement"],
                "code": state["code"]
            },
            state["run_id"]
        )
        response_text = messages[-1]["content"]

        return {
            "defense_messages": state.get("defense_messages", []) + messages,
            "defense_result": response_text,
            "defense_verdict": extract_boolean_response(response_text),
            "defense_explanation": "Not requested by Judge. Explanation will be provided if requested."
        }

    async def explain(self, state):
        # Same session as evaluate(), so the model sees its previous answer.
        messages = await self.invoke(self.prompts.explain_prompt, {}, state["run_id"])

        return {
            "defense_messages": state.get("defense_messages", []) + messages,
            "defense_explanation": messages[-1]["content"]
        }
