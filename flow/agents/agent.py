import re
from pathlib import Path

from flow.agents.model import Model

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

_VERDICT = re.compile(r"<VERDICT>\s*(YES|NO)\s*</VERDICT>", re.IGNORECASE)
_REASONING = re.compile(r"<REASONING>(.*?)</REASONING>", re.IGNORECASE | re.DOTALL)
# Models sometimes open <REASONING> and never close it: the reasoning then runs up to the
# verdict, or to the end of the reply.
_UNCLOSED_REASONING = re.compile(r"<REASONING>(.*?)(?=<VERDICT>|\Z)", re.IGNORECASE | re.DOTALL)


class ParsingError(ValueError):
    """The model's response does not follow the expected format."""

    def __init__(self, message: str, response: str):
        super().__init__(f"{message}\nResponse:\n{response}")
        self.response = response


def parse_verdict(response: str) -> bool:
    """<VERDICT>YES</VERDICT> -> True, <VERDICT>NO</VERDICT> -> False."""
    answers = {answer.upper() for answer in _VERDICT.findall(response)}
    if len(answers) != 1:
        problem = "No <VERDICT> tag found" if not answers else "Conflicting <VERDICT> tags"
        raise ParsingError(problem, response)
    return answers.pop() == "YES"


def parse_reasoning(response: str) -> str:
    """
    The text inside <REASONING>...</REASONING>. When the closing tag is missing, the text
    from <REASONING> up to <VERDICT> (or the end of the reply). A reply with a closing tag
    is parsed exactly as before.
    """
    match = _REASONING.search(response) or _UNCLOSED_REASONING.search(response)
    if not match or not match.group(1).strip():
        raise ParsingError("No <REASONING> tag found", response)
    return match.group(1).strip()


def yes_no(verdict: bool) -> str:
    return "YES" if verdict else "NO"


class Agent:
    """
    One agent of a flow. It keeps its own conversation (self.messages), so it never
    sees the messages of the other agents. Create new agents for every flow run.
    """

    type: str  # name of the agent's folder in flow/prompts

    def __init__(self, model: Model, prompt: str, verbose: bool = False):
        self.model = model
        self.verbose = verbose  # print every message of the conversation
        self.prompt = prompt  # prompt file name without ".txt", e.g. "adjusted_baseline"
        self.messages: list[dict] = []
        self.response: str | None = None
        self.verdict: bool | None = None
        self.reasoning: str | None = None

    def get_prompt_folder(self) -> Path:
        return PROMPTS_DIR / self.type

    def read_prompt_file(self, path: Path) -> str:
        if not path.exists():
            raise FileNotFoundError(f"Prompt file not found: {path}")
        return path.read_text(encoding="utf-8")

    def load_prompt(self, prompt_name: str, **kwargs) -> str:
        template = self.read_prompt_file(self.get_prompt_folder() / f"{prompt_name}.txt")
        return template.format(**kwargs)

    def send(self, text: str) -> str:
        """Send a user message in this agent's conversation and return the reply."""
        self.messages.append({"role": "user", "content": text})
        if self.verbose:
            print(f"\n----- {self.type.upper()} <- prompt -----\n{text}")
        reply = self.model.complete(self.messages)
        self.messages.append({"role": "assistant", "content": reply})
        if self.verbose:
            print(f"\n----- {self.type.upper()} -> reply -----\n{reply}")
        return reply

    def evaluate(self, code: str, requirement: str) -> bool:
        self.response = self.send(self.load_prompt(self.prompt, requirement=requirement, code=code))
        return self.extract_verdict()

    def extract_verdict(self) -> bool:
        self.verdict = parse_verdict(self.response)
        return self.verdict

    def get_reasoning(self) -> str:
        self.reasoning = parse_reasoning(self.response)
        return self.reasoning
