"""Prompt sets of the exactness and reproducibility tests (deterministic, no file needed).

build() returns 214 prompts, each {"name", "prompt"}:
  - the 90 held-out speed prompts and the 24 output-test prompts of bench/prompts.py;
  - 84 short question prompts (7 instructions x 12 subjects);
  - 8 long prompts aimed above 2051 prompt tokens (beyond that length the model's attention selects
    blocks through the QSA indexer) and 8 aimed above 4096 (the default limit of the prompt cache,
    QE_PROMPT_CACHE_LEN). Their real token counts come back in the server's usage block and the tests
    report how many exceeded each threshold. They need QE_MAX_CONTEXT of 8192 or more.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
from common import filler  # noqa: E402
from prompts import CATEGORIES, PROMPTS, speed_prompts  # noqa: E402

_ASKS = ["Explain %s to a beginner in a few paragraphs.", "List the five most common mistakes people make with %s and how to avoid them.",
         "Write a short dialogue between a teacher and a student about %s.", "Give a step-by-step plan to learn %s in one month.",
         "Explique %s en francais, avec un exemple concret.", "Write a one-page memo to a manager about %s.",
         "Compare two approaches to %s and say when each is preferable."]
_SUBJECTS = ["database indexing", "double-entry bookkeeping", "sourdough baking", "public-key cryptography", "garden composting",
             "unit testing", "first aid for burns", "reading a topographic map", "network subnetting", "tuning a guitar",
             "writing a cover letter", "the rules of chess openings"]
# (threshold in prompt tokens, characters of filler text). The sizes assume 4 to 6 characters per
# token; the real counts are checked by the tests, not assumed.
LONG_SIZES = ((2051, 14000), (4096, 28000))


def build(long_per_size=8):
    out = []
    for cat in CATEGORIES:
        out += [{"name": f"{cat}-{i:02d}", "prompt": p} for i, p in enumerate(speed_prompts(cat))]
    out += [{"name": f"base-{i:02d}", "prompt": p} for i, p in enumerate(PROMPTS)]
    out += [{"name": f"ask-{a}-{s:02d}", "prompt": ask % subj} for a, ask in enumerate(_ASKS) for s, subj in enumerate(_SUBJECTS)]
    for threshold, chars in LONG_SIZES:
        for i in range(long_per_size):
            text = filler(chars, salt=threshold + i)
            out.append({"name": f"long{threshold}-{i}", "long": threshold,
                        "prompt": text + f"\n\nAbove is a log. Summarise in about 300 words what entries {threshold + i}-10 to {threshold + i}-40 say, then list every profession that appears."})
    return out


if __name__ == "__main__":
    ps = build()
    print(len(ps), "prompts,", len({p["prompt"] for p in ps}), "distinct")
