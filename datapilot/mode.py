"""Review mode switch.  One environment variable controls which architecture is active.

    DATAPILOT_MODE=cie3   -> linear Generative-AI app (default for the CIE3 review)
    DATAPILOT_MODE=see    -> full agentic system (use for the SEE / final exam)

CIE3 : ingestion + profiling + quality audit -> ONE free-form LLM planner (English -> JSON plan)
       -> in-process execution -> Markdown/HTML report.
SEE  : adds routing (intent / SQL analyst / free-form), self-repair loops, validation layers A-D,
       verified narration and the sandboxed worker process.
"""
from __future__ import annotations

import os


def mode() -> str:
    m = os.environ.get("DATAPILOT_MODE", "cie3").strip().lower()
    return "see" if m == "see" else "cie3"


def is_cie3() -> bool:
    return mode() == "cie3"


def is_see() -> bool:
    return mode() == "see"
