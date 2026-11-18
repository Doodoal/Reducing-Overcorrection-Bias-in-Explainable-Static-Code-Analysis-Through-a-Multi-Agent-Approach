from __future__ import annotations
from agent import Agent, AgentType
from judge import prompts
from utils import extract_boolean_response, extract_section


class JudgeAgent(Agent):
    type = AgentType.JUDGE
    default_prompts = prompts.BASELINE

    async def deliberate(self, state):
        messages = await self.invoke(
            self.prompts.base_prompt,
            {
                "requirement": state["requirement"],
                "code": state["code"],
                "defense_verdict": state["defense_verdict"],
                "defense_explanation": state["defense_explanation"],
                "prosecution_verdict": state["prosecution_verdict"],
                "prosecution_explanation": state["prosecution_explanation"]
            },
            state["run_id"]
        )
        response_text = messages[-1]["content"]
        final_verdict = extract_boolean_response(response_text)

        return {
            "judge_messages": state.get("judge_messages", []) + messages,
            "judge_result": response_text,
            "final_verdict": final_verdict,
            "final_verdict_explanation": extract_section(
                response_text, self.prompts.explanation_marker
            ),
            # The agents disagree here, so exactly one of them matches the judge.
            "winner": (
                "defense"
                if final_verdict == state["defense_verdict"]
                else "prosecution"
            )
        }
