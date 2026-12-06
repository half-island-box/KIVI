# coding=utf-8
"""Small, reproducible needle-in-a-haystack (NIAH) subset for M3.

RULER/NIAH at 32k+ does not fit a 24GB card (the ``T x vocab`` logits tensor is
the bottleneck), so M3 uses a controlled <=8k single-needle subset:

- haystack built from a fixed neutral-sentence pool, repeated to an exact
  token budget;
- one numeric needle inserted at a depth fraction ``[0, 1]``;
- a fixed question appended after the haystack;
- greedy generation, exact substring match on the needle.

The token-level construction is deterministic given ``(tokenizer, length,
depth, seed)`` and does not need a dataset download.  Pure functions only, so
the CPU tests can use a stub tokenizer.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

__all__ = [
    "DEFAULT_DEPTHS",
    "DEFAULT_LENGTHS",
    "DEFAULT_NEEDLE",
    "DEFAULT_QUESTION",
    "NiahCase",
    "build_case",
    "extract_answer",
    "score_predictions",
]

DEFAULT_LENGTHS = (1024, 2048, 4096, 8192)
DEFAULT_DEPTHS = (0.0, 0.25, 0.5, 0.75, 1.0)
DEFAULT_NEEDLE = "The magic number is 84317. Remember this number."
DEFAULT_QUESTION = "\nQuestion: What is the magic number?\nAnswer:"

# Neutral, topic-free filler.  Repeating a small pool keeps the haystack
# reproducible and avoids any benchmark-contamination question.
_FILLER_SENTENCES = (
    "The sun rises in the east and sets in the west.",
    "Rivers flow from high ground toward the sea.",
    "A library keeps its books in a quiet room.",
    "Many birds travel long distances each year.",
    "The train leaves the station on the hour.",
    "A small shop on the corner sells fresh bread.",
    "Clouds gather slowly before the rain arrives.",
    "The garden has rows of vegetables and herbs.",
    "A map shows roads, rivers, and mountain ranges.",
    "The clock in the hall chimes every morning.",
)


@dataclass(frozen=True)
class NiahCase:
    """One generated NIAH instance and its expected answer."""

    token_ids: List[int]
    answer: str
    context_length: int
    depth: float
    seed: int
    needle_offset: int
    prompt: Optional[str] = None

    @property
    def length(self) -> int:
        return len(self.token_ids)


def _encode(tokenizer, text: str) -> List[int]:
    try:
        return list(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def _filler_ids(tokenizer) -> List[int]:
    return _encode(tokenizer, " ".join(_FILLER_SENTENCES))


def build_case(
    tokenizer,
    context_length: int,
    depth: float,
    *,
    needle: str = DEFAULT_NEEDLE,
    question: str = DEFAULT_QUESTION,
    seed: int = 0,
    add_bos: bool = True,
) -> NiahCase:
    """Build one case with exactly ``context_length`` haystack+needle tokens.

    ``depth=0`` inserts the needle first, ``depth=1`` last.  The question is
    appended after the haystack and is not part of ``context_length``.
    """
    if context_length < 1:
        raise ValueError(f"context_length must be >= 1, got {context_length}")
    if not (0.0 <= depth <= 1.0):
        raise ValueError(f"depth must be in [0, 1], got {depth}")
    needle_ids = _encode(tokenizer, needle)
    if not needle_ids:
        raise ValueError("needle tokenised to nothing")
    if len(needle_ids) >= context_length:
        raise ValueError(
            f"needle has {len(needle_ids)} tokens, context_length={context_length} "
            "is too small"
        )
    filler = _filler_ids(tokenizer)
    if not filler:
        raise ValueError("filler tokenised to nothing")

    budget = context_length - len(needle_ids)
    rng = random.Random(seed)
    # Rotate the filler start so seeds are distinct but still deterministic.
    start = rng.randrange(len(filler)) if len(filler) > 1 else 0
    filler = (filler[start:] + filler[:start])
    filler = (filler * math.ceil(budget / len(filler)))[:budget]
    offset = int(round(depth * budget))
    offset = max(0, min(budget, offset))
    haystack = filler[:offset] + needle_ids + filler[offset:]

    ids = haystack + _encode(tokenizer, question)
    if add_bos:
        bos = getattr(tokenizer, "bos_token_id", None)
        if bos is not None:
            ids = [int(bos)] + ids
            offset += 1
    return NiahCase(
        token_ids=ids,
        answer=_canonical_answer(needle),
        context_length=context_length,
        depth=depth,
        seed=seed,
        needle_offset=offset,
    )


def _canonical_answer(needle: str) -> str:
    """Pull the numeric needle out of the sentence (fallback: whole needle)."""
    digits = []
    current = []
    for character in needle:
        if character.isdigit():
            current.append(character)
        elif current:
            digits.append("".join(current))
            current = []
    if current:
        digits.append("".join(current))
    return max(digits, key=len) if digits else needle.strip()


def _normalise(text: str) -> str:
    return " ".join(text.lower().replace(",", "").split())


def extract_answer(prediction: str, answer: str) -> bool:
    """Exact (normalised) substring check — NIAH scoring is pass/fail."""
    return _normalise(answer) in _normalise(prediction)


def score_predictions(
    cases: Sequence[NiahCase], predictions: Sequence[str]
) -> Dict[str, object]:
    """Aggregate pass/fail by context length and depth."""
    if len(cases) != len(predictions):
        raise ValueError(
            f"{len(cases)} cases but {len(predictions)} predictions"
        )
    by_length: Dict[int, List[int]] = {}
    by_depth: Dict[float, List[int]] = {}
    records = []
    for case, prediction in zip(cases, predictions):
        correct = int(extract_answer(prediction, case.answer))
        by_length.setdefault(case.context_length, []).append(correct)
        by_depth.setdefault(case.depth, []).append(correct)
        records.append(
            {
                "context_length": case.context_length,
                "depth": case.depth,
                "seed": case.seed,
                "correct": bool(correct),
                "prediction": prediction,
                "answer": case.answer,
            }
        )

    def _mean(values: Iterable[int]) -> float:
        values = list(values)
        return sum(values) / len(values) if values else 0.0

    total = [record["correct"] for record in records]
    return {
        "overall_accuracy": _mean(total),
        "cases": len(records),
        "by_length": {
            str(length): _mean(values) for length, values in sorted(by_length.items())
        },
        "by_depth": {
            f"{depth:.2f}": _mean(values) for depth, values in sorted(by_depth.items())
        },
        "records": records,
    }
