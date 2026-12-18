import os
from dotenv import load_dotenv
load_dotenv()


# Model-name prefixes LiteLLM uses to pick a provider. Gemini models are
# served natively by ADK, every other provider goes through LiteLLM.
LITELLM_PREFIXES = {
    "openai": "openai",
    "anthropic": "anthropic",
    "mistral": "mistral",
    "deepseek": "deepseek",
}


class Model:
    def __init__(self, name: str, provider: str, api_key:str):
        self.name = os.getenv(name, "NOT_SET")
        self.provider = provider
        self.api_key = os.getenv(api_key, "NOT_SET")

    def adk_model(self):
        """
        Return the model in the form Google ADK expects: a plain model name
        for Gemini, or a LiteLlm wrapper for the other providers.
        """
        if self.provider == "google_genai":
            # ADK's Gemini client reads GOOGLE_API_KEY from the environment.
            return self.name

        if self.provider not in LITELLM_PREFIXES:
            raise ValueError(f"Unsupported model provider: {self.provider!r}")

        try:
            from google.adk.models.lite_llm import LiteLlm
        except ImportError as error:
            raise ImportError(
                f"The {self.provider!r} provider needs LiteLLM. "
                "Install it with: pip install litellm"
            ) from error

        return LiteLlm(
            model=f"{LITELLM_PREFIXES[self.provider]}/{self.name}",
            api_key=self.api_key
        )

#TODO: For self hosted models,  make a similar class.


OPENAI = Model(name="OPENAI_MODEL_NAME", provider="openai", api_key="OPENAI_API_KEY")
GEMINI = Model(name="GOOGLE_MODEL_NAME", provider="google_genai", api_key="GOOGLE_API_KEY")
CLAUDE = Model(name="ANTHROPIC_MODEL_NAME", provider="anthropic", api_key="ANTHROPIC_API_KEY")
MISTRAL = Model(name="MISTRAL_MODEL_NAME", provider="mistral", api_key="MISTRAL_API_KEY")
DEEPSEEK = Model(name="DEEPSEEK_MODEL_NAME", provider="deepseek", api_key="DEEPSEEK_API_KEY")



