"""Model candidates and the code that calls them.

A Model sends a conversation (a list of {"role": "user" | "assistant", "content": str}
messages) to its provider and returns the reply text.

- provider "google": called with the google-genai SDK.
- any other provider: called through the Vercel AI Gateway, which speaks the OpenAI
  API. The model id sent is "<provider>/<model_name>", e.g. "mistral/mistral-small".
"""

import os
import threading
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

AI_GATEWAY_BASE_URL = "https://ai-gateway.vercel.sh/v1"

# Settings the OpenAI client accepts as arguments; any other setting is sent in the
# request body as is (e.g. Mistral's "random_seed", DeepSeek's "thinking").
_OPENAI_ARGUMENTS = {"temperature", "top_p", "n", "seed", "max_tokens", "stop"}


@dataclass(frozen=True)
class Model:
    provider: str
    model_name: str
    api_key: str  # name of the environment variable holding the key
    settings: dict = field(default_factory=dict)

    def complete(self, messages: list[dict]) -> str:
        if self.provider == "google":
            return self._complete_google(messages)
        return self._complete_gateway(messages)

    def _complete_google(self, messages: list[dict]) -> str:
        from google.genai import types

        contents = [
            types.Content(
                role="model" if message["role"] == "assistant" else "user",
                parts=[types.Part(text=message["content"])],
            )
            for message in messages
        ]
        response = _google_client(self._key()).models.generate_content(
            model=self.model_name,
            contents=contents,
            config=types.GenerateContentConfig(**self.settings),
        )
        if not response.text:
            raise RuntimeError(f"{self.model_name} returned an empty response: {response}")
        return response.text

    def _complete_gateway(self, messages: list[dict]) -> str:
        arguments = {k: v for k, v in self.settings.items() if k in _OPENAI_ARGUMENTS}
        extra_body = {k: v for k, v in self.settings.items() if k not in _OPENAI_ARGUMENTS}
        model_id = self.model_name if "/" in self.model_name else f"{self.provider}/{self.model_name}"

        response = _gateway_client(self._key()).chat.completions.create(
            model=model_id,
            messages=messages,
            extra_body=extra_body or None,
            **arguments,
        )
        text = response.choices[0].message.content
        if not text:
            raise RuntimeError(f"{model_id} returned an empty response: {response}")
        return text

    def _key(self) -> str:
        key = os.getenv(self.api_key)
        if not key:
            raise RuntimeError(f"Environment variable {self.api_key} is not set")
        return key


# One client per (provider, key), shared by all calls and threads. Creation is locked:
# two threads creating a client at once would leave a duplicate that closes its
# connection when garbage-collected, breaking calls still using it.
_clients: dict[tuple[str, str], object] = {}
_clients_lock = threading.Lock()


def _client(kind: str, api_key: str, create):
    with _clients_lock:
        if (kind, api_key) not in _clients:
            _clients[(kind, api_key)] = create()
        return _clients[(kind, api_key)]


def _google_client(api_key: str):
    from google import genai

    return _client("google", api_key, lambda: genai.Client(api_key=api_key))


def _gateway_client(api_key: str):
    from openai import OpenAI

    return _client("gateway", api_key, lambda: OpenAI(api_key=api_key, base_url=AI_GATEWAY_BASE_URL))


# Longest reply allowed. Normal replies stay under ~1,000 tokens; the cap stops a reply
# stuck in a repetition loop (e.g. "14.5000000...") from running for ~65,000 characters.
MAX_OUTPUT_TOKENS = 4096

# Model candidates:

GEMINI = Model(
    provider="google",
    model_name=os.getenv("GOOGLE_MODEL_NAME", "gemini-3.1-flash-lite"),
    api_key="GOOGLE_API_KEY",
    settings={
        "temperature": 0,
        "top_p": 1.0,
        "candidate_count": 1,
        "seed": 42,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
    },
)

DEEPSEEK_MODEL = Model(
    provider="deepseek",
    model_name=os.getenv("DEEPSEEK_MODEL_NAME", "deepseek-1.0"),
    api_key="AI_GATEWAY_API_KEY",
    settings={
        "temperature": 0,
        "top_p": 1.0,
        "n": 1,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "thinking": {"type": "disabled"},
    },
)

MISTRAL_MODEL = Model(
    provider="mistral",
    model_name=os.getenv("MISTRAL_MODEL_NAME", "mistral-1.0"),
    api_key="AI_GATEWAY_API_KEY",
    settings={
        "temperature": 0,
        "top_k": 1,
        "random_seed": 42,
        "n": 1,
        "max_tokens": MAX_OUTPUT_TOKENS,
    },
)
