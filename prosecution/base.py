from __future__ import annotations
from agent import Agent, AgentType
from prosecution import prompts
from utils import extract_boolean_response, extract_section


class ProsecutionAgent(Agent):
    type = AgentType.PROSECUTION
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
            "prosecution_messages": state.get("prosecution_messages", []) + messages,
            "prosecution_result": response_text,
            "prosecution_verdict": extract_boolean_response(response_text),
            "prosecution_explanation": extract_section(
                response_text, self.prompts.explanation_marker
            )
        }
