from dataclasses import dataclass
from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from models import Model

APP_NAME = "code_review_court"
USER_ID = "evaluator"


class AgentType:
    PROSECUTION = "prosecution"
    DEFENSE = "defense"
    JUDGE = "judge"


@dataclass(frozen=True)
class PromptSet:
    """
    One prompting technique for one agent role.

    Prompts are str.format templates: {requirement}, {code}, ... are filled in
    from the flow state. To try a new technique, define a new PromptSet in the
    role's prompts.py instead of subclassing the agent.
    """
    name: str
    description: str
    base_prompt: str
    system_prompt: str | None = None
    # Follow-up prompt, used by the defense when the judge asks for reasons.
    explain_prompt: str | None = None
    # The explanation is the text after this line of the model's answer.
    # None means the whole answer is the explanation.
    explanation_marker: str | None = None


class Agent:
    """
    Base class for the defense, prosecution and judge agents.

    Each agent wraps one Google ADK LlmAgent with its own Runner and session
    service. Every flow run gets a private session per agent (keyed by the
    run id), so an agent only ever sees its own conversation history.

    Subclass an agent only to change its behaviour (what it does with the
    state); change its wording by passing a different PromptSet.
    """
    type: AgentType
    default_prompts: PromptSet

    def __init__(self, model: Model, prompts: PromptSet | None = None):
        self.prompts = prompts or self.default_prompts
        self.model_provider = model.provider
        self.model_name = model.name

        self.llm_agent = LlmAgent(
            name=self.type,
            model=model.adk_model(),
            before_model_callback=self._apply_system_prompt
        )
        self.session_service = InMemorySessionService()
        self.runner = Runner(
            app_name=APP_NAME,
            agent=self.llm_agent,
            session_service=self.session_service
        )
        self.call_count = 0

    # Read by the report (specs.json) through these attribute names.
    @property
    def name(self):
        return self.prompts.name

    @property
    def description(self):
        return self.prompts.description

    @property
    def system_prompt(self):
        return self.prompts.system_prompt

    @property
    def base_prompt(self):
        return self.prompts.base_prompt

    @property
    def explain_prompt(self):
        return self.prompts.explain_prompt

    def _apply_system_prompt(self, callback_context, llm_request):
        """
        ADK adds its own identity text ("You are an agent...") to the system
        instruction. Replace it with exactly this agent's system prompt so the
        prompts sent to the model are the ones defined in this project.
        """
        llm_request.config.system_instruction = self.system_prompt or None
        return None

    async def invoke(self, prompt: str, inputs: dict, session_id: str):
        """
        Fill the prompt template with the inputs and send it as the next user
        turn of this agent's session.

        Returns the new messages (the user prompt and the model reply), in
        the {"type": ..., "content": ...} format stored in the run history.
        """
        self.call_count += 1
        text = prompt.format(**inputs)

        session = await self.session_service.get_session(
            app_name=APP_NAME, user_id=USER_ID, session_id=session_id
        )
        if session is None:
            await self.session_service.create_session(
                app_name=APP_NAME, user_id=USER_ID, session_id=session_id
            )

        reply = ""
        async for event in self.runner.run_async(
            user_id=USER_ID,
            session_id=session_id,
            new_message=types.Content(role="user", parts=[types.Part(text=text)])
        ):
            if event.error_code:
                raise RuntimeError(
                    f"{self.type} model call failed: "
                    f"{event.error_code} {event.error_message}"
                )
            if event.is_final_response() and event.content and event.content.parts:
                reply = "".join(
                    part.text for part in event.content.parts
                    if part.text and not part.thought
                )

        return [
            {"type": "human", "content": text},
            {"type": "ai", "content": reply}
        ]

    async def end_session(self, session_id: str):
        """Free the conversation kept for one flow run."""
        session = await self.session_service.get_session(
            app_name=APP_NAME, user_id=USER_ID, session_id=session_id
        )
        if session is not None:
            await self.session_service.delete_session(
                app_name=APP_NAME, user_id=USER_ID, session_id=session_id
            )
