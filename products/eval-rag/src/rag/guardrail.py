from __future__ import annotations

import re

NOT_CONFIDENT = "I'm not confident enough to answer this from the documents."

GRADE_PROMPT = """You are a strict grader. Given the CONTEXT and an ANSWER, rate how fully
the answer's claims are supported by the context. Reply with ONLY a number from 0 to 1,
where 1 means every claim is supported and 0 means unsupported.

CONTEXT:
{context}

ANSWER:
{answer}

Score:"""


_NUM = r"(\d+(?:\.\d+)?|\.\d+)"
# "Score: 0.8", "groundedness = .85", "I'd rate it 0.3", "Overall score is 1".
_LABELED = re.compile(
    r"(?:score[sd]?|groundedness|rating|rate[sd]?|grade[sd]?|overall)\b[^\d.\n]{0,20}?" + _NUM,
    re.IGNORECASE,
)
_FRACTION = re.compile(_NUM + r"\s*/\s*(10|100|1)\b")
# A number on its own, not part of a word, a range ("0 to 1") or a list marker ("1. ...").
_BARE = re.compile(r"(?<![\w.])" + _NUM + r"(?![\w]|\.\w|\s*(?:to|-|–)\s*\d)")
_LIST_MARKER = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)


def _in_unit_range(value: float) -> float | None:
    return value if 0.0 <= value <= 1.0 else None


def parse_score(text: str) -> float:
    """Read the grader's 0-1 score from its reply, failing closed (0.0) when unsure.

    Graders often explain before scoring ("1. The first claim is unsupported ...
    Score: 0.2"), so the *first* number in the reply is not the score. In order:
    the last "n/10" style fraction, the last labelled score, then the last bare
    number in [0, 1] that is not a list marker or part of a "0 to 1" range. A
    score outside [0, 1] with no scale is ambiguous and reads as 0.0, so a
    confused grader can only make the guardrail stricter, never looser.
    """
    clean = text.replace("*", "").replace("`", "")
    fraction = _FRACTION.findall(clean)
    if fraction:
        num, scale = fraction[-1]
        return _in_unit_range(float(num) / float(scale)) or 0.0
    labeled = _LABELED.findall(clean)
    if labeled:
        return _in_unit_range(float(labeled[-1])) or 0.0
    body = _LIST_MARKER.sub(" ", clean)
    for match in reversed(_BARE.findall(body)):
        value = _in_unit_range(float(match))
        if value is not None:
            return value
    return 0.0


def grade_with_raw(llm, answer: str, contexts: list[str]) -> tuple[float, str]:
    """Grade and also return the grader's raw reply (for eval diagnostics)."""
    prompt = GRADE_PROMPT.format(context="\n\n".join(contexts), answer=answer)
    raw = llm.invoke(prompt)
    return parse_score(raw), raw


def grade_groundedness(llm, answer: str, contexts: list[str]) -> float:
    return grade_with_raw(llm, answer, contexts)[0]


def apply(groundedness: float, threshold: float) -> tuple[bool, str | None]:
    if groundedness < threshold:
        return False, NOT_CONFIDENT
    return True, None
