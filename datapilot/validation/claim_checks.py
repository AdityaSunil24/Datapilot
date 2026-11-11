"""Layer D: claim-to-evidence support.

A report claim is accepted only if (1) its quantitative tokens are linked to stored results and agree with
them, (2) the results it relies on passed validation, and (3) its wording does not exceed what the
computation can support (causal language, significance wording, correlation sign/strength words).

The lexical checks (causal language, overclaiming words) are heuristics with documented patterns; they can
miss paraphrases. They are reported as heuristics, never as proof that a claim is correct.
"""
from __future__ import annotations

import re
from typing import Any

from ..reporting.evidence import (Claim, NumberRef, bound_holds, iter_numeric_values, number_matches,
                                  number_tokens, strip_ids)
from ..tools.results import ExecutionRecord, StepResult, resolve_path
from .findings import Finding
from .statistical_checks import ALPHA

# ---------------------------------------------------------------------------------------- lexicons
# Unambiguous causal wording. 'increases/decreases' alone are NOT flagged: they are common, legitimate
# descriptions of association ("rating rises as size increases").
CAUSAL = re.compile(
    r"\b(caus(?:e|es|ed|ing)|causal(?:ly)?|lead(?:s|ing)? to|led to|result(?:s|ed|ing)? in|due to|because of|"
    r"driv(?:es|en|ing) by|drives?|determin(?:es|ed|ing)|responsible for|(?:the )?(?:effect|impact|influence) of .{1,40}? on|"
    r"(?:boosts?|improves?|reduces?|lowers?|raises?) (?:the )?\w+ (?:by|of))\b", re.I)
# Wording that makes a causal word part of a disclaimer rather than a claim.
CAUSAL_GUARD = re.compile(
    r"\b(not|no|cannot|can't|does not|do not|doesn't|without|neither|rather than|instead of|nor|"
    r"association|associated|correlat\w*|observational|confound\w*|should not be interpreted|"
    r"not (?:necessarily )?causal|not imply|not establish|not evidence)\b", re.I)
SIGNIFICANT = re.compile(r"\b(statistically\s+)?significan(?:t|tly)\b", re.I)
NEG_SIG = re.compile(r"\b(not|no|non-?|in|without)\s+(?:statistically\s+)?significan(?:t|tly)\b|\binsignificant\b", re.I)
OVERCLAIM = re.compile(r"\b(prov(?:es|ed|en)|definitive(?:ly)?|certain(?:ly)?|undoubtedly|confirms?|guarantees?|always|never)\b", re.I)
POSITIVE_ASSOC = re.compile(r"\bpositive(?:ly)?\b", re.I)
NEGATIVE_ASSOC = re.compile(r"\bnegative(?:ly)?\b", re.I)
STRENGTH = re.compile(r"\b(negligible|weak|moderate|strong|very strong)\b", re.I)

# |r| bands used both by the report text generator and by this check (conventional, documented thresholds)
R_BANDS = [(0.1, "negligible"), (0.3, "weak"), (0.5, "moderate"), (1.01, "strong")]


def r_band(r: float) -> str:
    a = abs(r)
    return next(label for hi, label in R_BANDS if a < hi)


def _f(sev: str, check: str, claim: Claim, msg: str, rid: str | None = None, **ev: Any) -> Finding:
    return Finding(layer="D", check=check, severity=sev, message=f"[{claim.claim_id}] {msg}",
                   result_id=rid, evidence={"claim_id": claim.claim_id, **ev})


def resolve_numeric(ref: NumberRef, results: dict[str, StepResult], rec: ExecutionRecord) -> tuple[bool, Any, str]:
    """Resolve a reference to a stored value. 'EXEC' addresses the execution record itself."""
    try:
        if ref.result_id == "EXEC":
            cur: Any = rec
            for m in re.finditer(r"\[(\d+)\]|([^.\[\]]+)", ref.path):
                idx, key = m.group(1), m.group(2)
                cur = cur[int(idx)] if idx is not None else (cur[key] if isinstance(cur, dict) else getattr(cur, key))
            return True, cur, ""
        r = results.get(ref.result_id)
        if r is None:
            return False, None, f"unknown result id {ref.result_id}"
        if r.status != "ok":
            return False, None, f"result {ref.result_id} failed and cannot support claims"
        return True, resolve_path(r, ref.path), ""
    except (KeyError, IndexError, AttributeError, TypeError):
        return False, None, f"path {ref.path!r} does not exist in {ref.result_id}"


def _exec_values(rec: ExecutionRecord):
    yield float(rec.n_rows_source)
    yield float(rec.n_rows_cleaned)
    for e in rec.cleaning_effects:
        for v in (e.rows_before, e.rows_after, e.n_non_missing_before, e.n_converted, e.n_new_missing, e.n_failed_parse):
            if v is not None:
                yield float(v)


def check_claims(claims: list[Claim], rec: ExecutionRecord, prior: list[Finding]) -> list[Finding]:
    results = {r.result_id: r for r in rec.results}
    failed = {f.result_id for f in prior if f.severity == "FAIL" and f.result_id}
    warned = {f.result_id for f in prior if f.severity == "WARN" and f.result_id}
    F: list[Finding] = []
    seen_ids: set[str] = set()
    for c in claims:
        if c.claim_id in seen_ids:
            F.append(_f("FAIL", "claim_id_unique", c, "duplicate claim id"))
        seen_ids.add(c.claim_id)
        cited = [x for x in c.result_ids if x != "EXEC"]
        cites_exec = "EXEC" in c.result_ids
        tokens = number_tokens(c.text)
        quantitative = bool(tokens)

        # D1 evidence presence ---------------------------------------------------------------
        if c.kind in ("observation", "inconclusive") and not (c.result_ids or c.numbers):
            F.append(_f("FAIL" if quantitative else "WARN", "evidence_present", c,
                        "claim cites no result id" + (" but contains numbers" if quantitative else "")))
        elif c.kind == "interpretation" and not c.result_ids:
            F.append(_f("WARN" if not quantitative else "FAIL", "evidence_present", c, "interpretation cites no result id"))

        # D2 referenced results exist, are ok, and survived validation -----------------------
        for rid in cited:
            r = results.get(rid)
            if r is None:
                F.append(_f("FAIL", "result_exists", c, f"cites unknown result id {rid}", rid))
            elif r.status != "ok":
                F.append(_f("FAIL", "result_ok", c, f"cites result {rid} whose step failed", rid))
            elif rid in failed:
                F.append(_f("FAIL", "result_validated", c, f"relies on result {rid} that FAILED validation", rid))
            elif rid in warned:
                F.append(_f("WARN", "result_validated", c, f"relies on result {rid} that carries validation warnings", rid))

        # D3 numbers: each token must be linked and agree ----------------------------------------
        by_text: dict[str, list[NumberRef]] = {}
        for ref in c.numbers:
            by_text.setdefault(ref.text, []).append(ref)
        pool: list[float] = []
        for rid in cited:
            r = results.get(rid)
            if r is not None and r.status == "ok":
                pool.extend(iter_numeric_values(r))
        if cites_exec:
            pool.extend(_exec_values(rec))
        for tok, rel in tokens:
            refs = [x for x in by_text.get(tok, []) if x.relation == rel]
            if refs:
                outcomes = []
                for ref in refs:
                    ok, val, why = resolve_numeric(ref, results, rec)
                    if ok and ref.absolute and isinstance(val, (int, float)) and not isinstance(val, bool):
                        val = abs(val)
                    if not ok:
                        outcomes.append(("FAIL", why))
                    elif ref.result_id != "EXEC" and ref.result_id in failed:
                        outcomes.append(("FAIL", f"linked result {ref.result_id} failed validation"))
                    elif (rel == "eq" and number_matches(val, tok)) or (rel != "eq" and bound_holds(val, tok, rel)):
                        outcomes.append(("PASS", ""))
                    else:
                        outcomes.append(("FAIL", f"claim says {'' if rel == 'eq' else ('<' if rel == 'lt' else '>') + ' '}{tok} but {ref.result_id}:{ref.path} = {val!r}"))
                if any(o[0] == "PASS" for o in outcomes):
                    continue
                F.append(_f("FAIL", "number_matches_evidence", c, f"number {tok} does not match its linked evidence: {outcomes[0][1]}",
                            refs[0].result_id, token=tok))
            elif rel == "eq" and any(number_matches(v, tok) for v in pool):
                F.append(_f("WARN", "number_linked", c, f"number {tok} equals a stored value in a cited result but is not linked to a specific field", token=tok))
            else:
                F.append(_f("FAIL", "number_supported", c, f"number {tok} is not supported by any cited result", token=tok))

        # D4 causal language ------------------------------------------------------------------
        if c.kind != "limitation":
            visible = strip_ids(c.text)  # quoted column names / data labels are untrusted and must not influence the lexical checks
            m = CAUSAL.search(visible)
            if m and not CAUSAL_GUARD.search(visible):
                F.append(_f("FAIL", "causal_language", c,
                            f"causal wording {m.group(0)!r} is not supported: the analyses are descriptive/associational (lexical heuristic)", phrase=m.group(0)))

        # D5 significance wording -----------------------------------------------------------------
        text_wo_ids = strip_ids(c.text)
        has_sig = SIGNIFICANT.search(text_wo_ids) is not None
        if has_sig:
            negated = NEG_SIG.search(text_wo_ids) is not None
            pvals = []
            for rid in cited:
                r = results.get(rid)
                if r is not None and r.status == "ok" and isinstance(r.values.get("p_value"), (int, float)):
                    pvals.append((rid, r.values["p_value"]))
            if not pvals:
                F.append(_f("WARN", "significance_wording", c, "uses 'significant' but cites no p-value"))
            else:
                for rid, p in pvals:
                    if negated and p < ALPHA:
                        F.append(_f("FAIL", "significance_wording", c, f"says not significant but p={p:.3g} < {ALPHA}", rid))
                    elif not negated and p >= ALPHA:
                        F.append(_f("FAIL", "significance_wording", c, f"says significant but p={p:.3g} >= {ALPHA}", rid))
        if OVERCLAIM.search(text_wo_ids) and c.kind != "limitation":
            F.append(_f("WARN", "overclaiming_words", c, f"absolute wording {OVERCLAIM.search(text_wo_ids).group(0)!r} is stronger than a sample analysis supports"))

        # D6 correlation sign / strength words vs the cited coefficient -------------------------------
        for rid in cited:
            r = results.get(rid)
            if r is None or r.status != "ok" or r.op != "correlation" or not isinstance(r.values.get("r"), (int, float)):
                continue
            rv = r.values["r"]
            if re.search(r"\b(correlation|association|relationship)\b", text_wo_ids, re.I):
                if POSITIVE_ASSOC.search(text_wo_ids) and rv < 0:
                    F.append(_f("FAIL", "direction_consistent", c, f"says positive but r={rv:.3g}", rid))
                if NEGATIVE_ASSOC.search(text_wo_ids) and rv > 0:
                    F.append(_f("FAIL", "direction_consistent", c, f"says negative but r={rv:.3g}", rid))
                sm = STRENGTH.search(text_wo_ids)
                if sm and sm.group(1).lower().replace("very ", "") != r_band(rv):
                    F.append(_f("WARN", "strength_consistent", c,
                                f"says {sm.group(1).lower()} but |r|={abs(rv):.3g} is {r_band(rv)} by the documented bands (<0.1 negligible, <0.3 weak, <0.5 moderate, else strong)", rid))
    return F


def claim_verdicts(findings: list[Finding]) -> dict[str, str]:
    """claim_id -> PASS/WARN/FAIL from layer-D findings (worst wins; claims with no finding are PASS)."""
    rank = {"PASS": 0, "INFO": 0, "WARN": 1, "FAIL": 2}
    out: dict[str, str] = {}
    for f in findings:
        cid = f.evidence.get("claim_id")
        if f.layer != "D" or not cid:
            continue
        cur = out.get(cid, "PASS")
        out[cid] = f.severity if rank[f.severity] > rank[cur] else cur
    return out
