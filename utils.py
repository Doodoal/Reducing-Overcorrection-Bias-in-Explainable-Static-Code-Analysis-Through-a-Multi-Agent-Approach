import re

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



def compare_verdicts(state: dict) -> bool:
    agreement = state["defense_verdict"] == state["prosecution_verdict"]
    return {
        "agreement": agreement,
        "judge_needed": not agreement,
        "final_verdict": state["defense_verdict"] if agreement else None,
        "final_verdict_explanation": "Both sides agree." if agreement else "Not decided yet",
        "winner": "N/A" if agreement else "Not decided yet"
    }