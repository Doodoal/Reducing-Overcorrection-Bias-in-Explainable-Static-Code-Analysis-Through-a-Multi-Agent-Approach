import os
from dotenv import load_dotenv
load_dotenv()


class Model:
    def __init__(self, name: str, provider: str, api_key:str):
        self.name = os.getenv(name, "NOT_SET")
        self.provider = provider
        self.api_key = os.getenv(api_key, "NOT_SET")

#TODO: For self hosted models,  make a similar class. 


OPENAI = Model(name="OPENAI_MODEL_NAME", provider="openai", api_key="OPENAI_API_KEY")
GEMINI = Model(name="GOOGLE_MODEL_NAME", provider="google_genai", api_key="GOOGLE_API_KEY")
CLAUDE = Model(name="ANTHROPIC_MODEL_NAME", provider="anthropic", api_key="ANTHROPIC_API_KEY")
MISTRAL = Model(name="MISTRAL_MODEL_NAME", provider="mistral", api_key="MISTRAL_API_KEY")
DEEPSEEK = Model(name="DEEPSEEK_MODEL_NAME", provider="deepseek", api_key="DEEPSEEK_API_KEY")



