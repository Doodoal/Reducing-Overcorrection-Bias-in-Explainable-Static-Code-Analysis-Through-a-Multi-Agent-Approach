import re
from datetime import datetime
from pathlib import Path


def slug(text: str, max_length: int = 60) -> str:
    """Lower-case, filesystem-safe version of a name: "Baseline flow" -> "baseline-flow"."""
    text = re.sub(r"[^A-Za-z0-9._]+", "-", str(text)).strip("-._").lower()
    if len(text) > max_length:
        text = text[:max_length].rsplit("-", 1)[0]
    return text or "unnamed"


def run_dir(dataset: str, name: str, parent="out") -> Path:
    """
    Create and return <parent>/<YYYY-MM-DD>/<HH-MM>_<dataset>_<name>, e.g.
    out/2026-11-18/14-03_human-eval_baseline. A numeric suffix is added if
    the name is taken (two runs started in the same minute).
    """
    now = datetime.now()
    day = Path(parent) / now.strftime("%Y-%m-%d")
    base = f"{now.strftime('%H-%M')}_{slug(dataset)}_{slug(name)}"
    path = day / base
    number = 2
    while path.exists():
        path = day / f"{base}_{number}"
        number += 1
    path.mkdir(parents=True)
    return path

# Markdown noise that may surround an answer: bold/italics, code ticks,
# quotes, headings, blockquotes and bullet dashes.
_NOISE = r"[\s*_`\"'>#\-]*"

# Labels models commonly put in front of the answer.
_LABEL = r"(?:step\s*\d+|final\s+answer|answer|verdict|decision|response|result)"

# Separator between a label and its answer, e.g. ":", ":**", " - ".
_SEP = r"[\s*_`]*[:\-–—][\s*_`]*"

# 1) The answer alone on a line:  YES   **NO**   `yes`.   - NO
_STANDALONE = re.compile(
    rf"^{_NOISE}(YES|NO){_NOISE}\.?{_NOISE}$",
    re.IGNORECASE | re.MULTILINE,
)

# 2) The answer right after a label:  Step 1: NO   **Verdict:** YES   Answer - no.
#    The answer must end its clause (end of line or punctuation), so prose such
#    as "Step 2: No issues were found" is NOT treated as an answer.
_LABELED = re.compile(
    rf"^{_NOISE}{_LABEL}{_SEP}(YES|NO)\b[*_`\"']*(?=\s*(?:$|[.,;:!(\-–—]))",
    re.IGNORECASE | re.MULTILINE,
)


def extract_boolean_response(response: str) -> bool:
    """
    Extract a YES/NO verdict from a model response.

    Collects standalone YES/NO lines and labeled answers such as
    "Step 1: NO". Repeated answers are fine as long as they agree;
    contradictory answers or no answer at all raise ValueError.
    """

    answers = {
        match.upper()
        for pattern in (_STANDALONE, _LABELED)
        for match in pattern.findall(response)
    }

    if len(answers) == 1:
        return answers.pop() == "YES"

    if len(answers) > 1:
        raise ValueError(
            f"Conflicting YES/NO answers found in: {response!r}"
        )

    raise ValueError(
        f"Could not find a YES or NO answer in: {response!r}"
    )



def extract_section(response: str, marker: str | None) -> str:
    """
    Return the text after the first line containing `marker`, e.g. the
    explanation after "Step 2: Justification". Without a marker, the whole
    response is returned. If the marker is missing, an empty string is returned.
    """
    if marker is None:
        return response.strip()

    lines = response.splitlines()
    for index, line in enumerate(lines):
        if marker in line:
            return "\n".join(lines[index + 1:]).strip()
    return ""


def compare_verdicts(state: dict) -> dict:
    agreement = state["defense_verdict"] == state["prosecution_verdict"]
    return {
        "agreement": agreement,
        "judge_needed": not agreement,
        "final_verdict": state["defense_verdict"] if agreement else None,
        "final_verdict_explanation": "Both sides agree." if agreement else "Not decided yet",
        "winner": "N/A" if agreement else "Not decided yet"
    }