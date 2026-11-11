"""Human-facing layer: question->column hints, plain-language diagnoses with solutions, optional data fixes,
and a template-generated plain-language summary. No LLM is used here; every number in the summary is read from a
stored result (cited by result id)."""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

from .config import HEUR
from .planning.schemas import Plan
from .profiling import DatasetProfile
from .tools.results import ExecutionRecord, StepResult

_STOP = set("the a an of in on for to and or is are was were be by per with from at as what which who how many much does do did "
            "me my i want show give find tell between based each every all any its it this that than then there their "
            "have has had can could should would highest lowest best worst top most least average avg mean total number count "
            "higher lower more less bigger smaller larger".split())


def _stem(w: str) -> str:
    for suf in ("ing", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def _words(text: str) -> list[str]:
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text))
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower())]


# --------------------------------------------------------------------------------------------- 1. hints for the planner
def column_hints(question: str, profile: DatasetProfile) -> str:
    """Deterministic mapping of the user's words to columns / values / intent. Passed to the planner as hints."""
    q = question.lower()
    qtok = [t for t in _words(question) if t not in _STOP and len(t) > 2]
    lines: list[str] = []
    intent = []
    if re.search(r"\b(average|avg|mean)\b", q):
        intent.append("aggregate=mean")
    if re.search(r"\b(total|sum)\b", q):
        intent.append("aggregate=sum")
    if re.search(r"\b(how many|number of|count)\b", q):
        intent.append("aggregate=count")
    if re.search(r"\b(highest|most|best|top|maximum|max|largest|biggest)\b", q):
        intent.append("rank=descending (answer = first row)")
    if re.search(r"\b(lowest|least|worst|minimum|min|smallest)\b", q):
        intent.append("rank=ascending (answer = first row)")
    if re.search(r"\b(by|per|each|based on|across|grouped|for every)\b", q):
        intent.append("a grouping column is requested (words after by/per/each/based on)")
    if intent:
        lines.append("INTENT: " + "; ".join(intent))
    matched: set[str] = set()
    qw = _words(question)
    covered: set[int] = set()  # question word positions already explained by a full multi-word column name
    for c in profile.columns:
        ct_ = _words(c.name)
        if len(ct_) >= 2:
            for i in range(len(qw) - len(ct_) + 1):
                if qw[i:i + len(ct_)] == ct_:
                    covered.update(range(i, i + len(ct_)))
                    matched.update(ct_)
                    lines.append(f'EXACT: the question contains the full column name "{c.name}" ({c.inferred_type}); use this column, not a column whose name is only part of it')
                    break
    qtok = [t for i, t in enumerate(qw) if i not in covered and t not in _STOP and len(t) > 2]
    for c in profile.columns:
        ctok = _words(c.name)
        hit = None
        for qt in qtok:
            for ct in ctok:
                if qt == ct or (len(qt) > 3 and len(ct) > 3 and difflib.SequenceMatcher(None, qt, ct).ratio() >= HEUR.name_match_ratio):
                    hit = qt
        if hit:
            matched.add(hit)
            lines.append(f'"{hit}" ~ column "{c.name}" ({c.inferred_type})')
        else:  # a value of a categorical column mentioned in the question
            for v, _n in (c.top_values or [])[:5]:
                if isinstance(v, str) and len(v) > 2 and v.lower() in q:
                    lines.append(f'value "{v}" occurs in column "{c.name}" -> filter {c.name} eq "{v}"')
                    break
    unmatched = [t for t in qtok if t not in matched and not any(t in _words(v) for c in profile.columns for v, _ in (c.top_values or []))]
    num = [c.name for c in profile.columns if c.inferred_type == "numeric"]
    cat = [c.name for c in profile.columns if c.inferred_type == "categorical"]
    numtext = [c.name for c in profile.columns if c.numeric_parse_fraction and c.numeric_parse_fraction >= HEUR.numeric_text_fraction and c.inferred_type != "numeric"]
    lines.append("NUMERIC (measures): " + ", ".join(num[:25]))
    lines.append("CATEGORICAL (groupers): " + ", ".join(cat[:25]))
    if numtext:
        lines.append("NUMBERS STORED AS TEXT (need a to_numeric cleaning rule): " + ", ".join(numtext[:15]))
    if unmatched:
        lines.append(f"NO COLUMN NAME MATCHES: {', '.join(unmatched[:6])}. Map each to the column whose meaning is closest and say so in `assumptions`; "
                     "if no column plausibly fits, return status=needs_clarification with ONE question listing the candidate columns.")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------- 2. diagnoses (reason + solution)
@dataclass
class Diagnosis:
    reason: str
    solution: str
    hint: str | None = None  # text that can be appended to the question to retry


def _close(name: str, profile: DatasetProfile, n: int = 3) -> list[str]:
    return difflib.get_close_matches(name, [c.name for c in profile.columns], n=n, cutoff=0.4)


def diagnose_plan_issues(issues, profile: DatasetProfile) -> list[Diagnosis]:
    out: list[Diagnosis] = []
    cats = [c.name for c in profile.columns if c.inferred_type == "categorical"][:8]
    for i in issues:
        code, msg = i.code, i.message
        q = re.search(r"'([^']+)'", msg) or re.search(r'"([^"]+)"', msg)
        col = q.group(1) if q else None
        if code == "UNKNOWN_COLUMN" and col:
            m = _close(col, profile)
            out.append(Diagnosis(f"The plan used a column called '{col}' that does not exist in this dataset.",
                                 "Pick one of the existing columns" + (f": {', '.join(m)}." if m else ". See the column list in the Data & profile tab."),
                                 f"Use the existing column '{m[0]}' instead of '{col}'." if m else None))
        elif code == "TYPE_MISMATCH" and "numbers stored as text" in msg:
            out.append(Diagnosis(f"Column '{col}' holds numbers as text (for example '1,234' or '$4.99'), so it cannot be averaged or compared as it is.",
                                 "DataPilot converts such columns automatically with a to_numeric cleaning rule. If you still see this, retry planning.",
                                 f"Convert column '{col}' to numbers with a to_numeric cleaning rule and use the converted column."))
        elif code == "TYPE_MISMATCH" and ("cannot define groups" in msg or "not a grouping variable" in msg):
            out.append(Diagnosis(f"Column '{col}' cannot be used to form groups (it is a date, an identifier-like column, or numeric with too many distinct values).",
                                 "Group by a categorical column instead" + (f", for example: {', '.join(cats)}." if cats else "."),
                                 "Group by a categorical column such as " + (cats[0] if cats else "a category column") + "."))
        elif code == "TYPE_MISMATCH":
            out.append(Diagnosis(f"A step expected a numeric column but '{col}' is not numeric ({msg[:140]}).",
                                 "Use a numeric column, or clean this one (to_numeric) if it stores numbers as text.",
                                 f"Use a numeric column for the measure; '{col}' is not numeric." if col else None))
        elif code == "MANY_GROUPS":
            out.append(Diagnosis(f"Grouping by '{col}' produces very many groups; individual group results will be tiny and unstable.",
                                 "Add a minimum group size, group by a broader column, or ask for the top N only.", None))
        elif code in ("LLM_OUTPUT", "NOT_A_VALID_PLAN"):
            out.append(Diagnosis("The language model returned a plan in an unusable format.",
                                 "Retry, shorten or simplify the question, or build the plan by hand (panel below). A larger model also helps.", None))
        elif code.startswith("SQL"):
            out.append(Diagnosis(f"The SQL step was rejected for safety or syntax reasons: {msg[:160]}",
                                 "Ask the question without SQL wording; DataPilot allows read-only SELECT statements on the table `data` only.", None))
        elif code.startswith("FILTER"):
            out.append(Diagnosis(f"A filter in the plan is not valid for its column: {msg[:160]}",
                                 "Use comparison filters (>, <) only on numeric columns; use equals/in for categories.", None))
        else:
            out.append(Diagnosis(f"{code}: {msg[:200]}",
                                 "Rephrase the question naming the exact columns, or use the manual plan builder.",
                                 None))
    seen, uniq = set(), []
    for d in out:
        if d.reason not in seen:
            seen.add(d.reason)
            uniq.append(d)
    return uniq


def diagnose_step_error(op: str, message: str) -> tuple[str, str]:
    """(plain reason, suggested fix) for a step that did not produce a result."""
    m = (message or "").lower()
    if "unknown column" in m or "not found" in m:
        return "A column named in this step does not exist.", "Check the column spelling in the Data & profile tab and re-plan."
    if "not numeric" in m or "numeric" in m and "required" in m:
        return "The step needs a numeric column but received text.", "Convert the column to numbers (to_numeric cleaning) or choose a numeric column."
    if "fewer than" in m or "no rows remain" in m or "too few" in m or "at least" in m:
        return "There were not enough observations after removing missing values and applying filters.", "Lower min_group_size, relax filters, or choose a column with fewer missing values."
    if "two" in m and "level" in m or "exactly 2" in m:
        return "The test needs a grouping column with exactly two groups.", "Use anova_oneway/kruskal for more than two groups, or filter to two groups."
    if "timeout" in m or "timed out" in m:
        return "The step took too long.", "Use the DuckDB engine for big files, enable the large-file sample, or reduce the number of steps."
    if "memory" in m:
        return "The step ran out of memory.", "Use the DuckDB engine or the large-file sample option."
    return f"The step failed ({(message or 'unknown error')[:160]}).", "Re-plan with a simpler question, or build this step by hand."


# --------------------------------------------------------------------------------------------- 3. optional data fixes
@dataclass
class DataFix:
    fix_id: str
    label: str
    detail: str
    kind: str  # "drop_duplicates" | "exclude_extreme"
    column: str | None = None
    side: str | None = None
    bound: float | None = None


def suggest_data_fixes(profile: DatasetProfile) -> list[DataFix]:
    fixes: list[DataFix] = []
    if profile.n_duplicate_rows:
        fixes.append(DataFix("dup", f"Remove {profile.n_duplicate_rows} fully duplicated rows",
                             "Rows identical in every column are counted once. The source file is not modified.", "drop_duplicates"))
    for w in profile.warnings:
        if w.code == "ISOLATED_EXTREME":
            e = w.evidence
            op = ">" if e["side"] == "max" else "<"
            fixes.append(DataFix(f"ext:{w.column}:{e['side']}", f"Exclude {w.column} {op} {e['nearest_other']:g} (isolated value {e['value']:g})",
                                 "This value is cut off from all others. It may be a data error or a genuine extreme, so only tick this if you judge it to be an error. Rows are filtered in the steps that use this column.",
                                 "exclude_extreme", w.column, e["side"], float(e["nearest_other"])))
    return fixes


def apply_data_fixes(plan: Plan, fixes: list[DataFix]) -> Plan:
    if not fixes:
        return plan
    d = plan.model_dump(mode="json")
    for f in fixes:
        if f.kind == "drop_duplicates":
            if not any(r.get("rule") == "drop_duplicates" for r in d["cleaning"]) and len(d["cleaning"]) < 12:
                d["cleaning"].append({"rule": "drop_duplicates", "subset": None})
            d["assumptions"].append("User-approved fix: fully duplicated rows were removed before analysis.")
        elif f.kind == "exclude_extreme":
            op = "le" if f.side == "max" else "ge"
            used = False
            for st in d["steps"]:
                if st["op"] == "sql_query":
                    continue
                vals = [x for v in st["params"].values() for x in (v if isinstance(v, list) else [v])]
                if f.column in vals and len(st["filters"]) < 8:
                    st["filters"].append({"column": f.column, "op": op, "value": f.bound})
                    used = True
            if used:
                d["assumptions"].append(f"User-approved fix: rows with {f.column} {'>' if f.side == 'max' else '<'} {f.bound:g} were excluded because the user judged them to be data errors.")
    return Plan.model_validate(d)


# --------------------------------------------------------------------------------------------- 4. plain-language summary
def _p(p: float | None) -> str:
    if p is None:
        return "p is not available"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _strength(r: float) -> str:
    a = abs(r)
    return "very weak" if a < 0.1 else "weak" if a < 0.3 else "moderate" if a < 0.5 else "strong" if a < 0.7 else "very strong"


def _g(v) -> str:
    return f"{v:,.2f}" if isinstance(v, float) else f"{v:,}" if isinstance(v, int) else str(v)


def _step_summary(r: StepResult, plan: Plan) -> list[str]:
    v, rid, P = r.values, r.result_id, r.params
    out: list[str] = []
    if r.op == "group_aggregate":
        rows = r.tables.get("groups", [])
        gb = P.get("group_by", [])
        aggs = [a for a in P.get("aggs", []) if a != "count"] or ["n"]
        key = P.get("sort_by") or aggs[0]
        rows = [x for x in rows if x.get(key) is not None]
        if rows:
            top = rows[0]
            name = " / ".join(str(top.get(g)) for g in gb)
            tgt = P.get("target") or "rows"
            tied = [x for x in rows if x.get(key) == top.get(key)]
            direction = "lowest" if P.get("ascending") else "highest"
            s = (f"Grouping by {', '.join(gb)} and taking the {key} of {tgt}, the {direction} group is **{name}** with {key} = {_g(top[key])} "
                 f"(based on {_g(top.get('n', '?'))} observation{'s' if top.get('n') != 1 else ''}) [{rid}].")
            if len(tied) > 1:
                s += f" At least {len(tied)} groups share exactly this value, so there is no single winner."
            if isinstance(top.get("n"), (int, float)) and top["n"] < HEUR.small_group_n:
                s += (" Caution: this group is very small, so its value says little about quality or performance; "
                      f"re-run with a larger minimum group size (e.g. {HEUR.small_group_n} or more) for a more trustworthy ranking.")
            out.append(s)
    elif r.op == "value_counts":
        rows = r.tables.get("counts", [])
        if rows:
            t = rows[0]
            out.append(f"The most frequent value of **{P.get('column')}** is **{t['value']}**, appearing {_g(t['count'])} times ({t['proportion'] * 100:.1f}% of rows) [{rid}]. "
                       "This counts how often a value occurs; it is not a ranking by any measure.")
    elif r.op == "correlation" and "r" in v:
        d = "positive" if v["r"] > 0 else "negative"
        sig = "statistically distinguishable from zero" if (v.get("p_value") or 1) < 0.05 else "not statistically distinguishable from zero"
        out.append(f"**{P['x']}** and **{P['y']}** have a {_strength(v['r'])} {d} association (r = {v['r']:.2f}, n = {_g(v['n'])}, {_p(v.get('p_value'))}); "
                   f"it is {sig}. Higher {P['x']} tends to go with {'higher' if v['r'] > 0 else 'lower'} {P['y']}, but this does not show that one causes the other [{rid}].")
    elif r.op in ("ttest_welch", "mann_whitney") and "p_value" in v:
        sig = (v["p_value"] < 0.05)
        if r.op == "ttest_welch":
            out.append(f"Average **{P['value']}** is {_g(v['mean1'])} for {v['group1']} versus {_g(v['mean2'])} for {v['group2']} "
                       f"(difference {_g(v['mean_diff'])}, {_p(v['p_value'])}). The difference is {'statistically significant' if sig else 'not statistically significant'} [{rid}].")
        else:
            out.append(f"Typical (median) **{P['value']}** is {_g(v['median1'])} for {v['group1']} versus {_g(v['median2'])} for {v['group2']} "
                       f"({_p(v['p_value'])}); the difference is {'statistically significant' if sig else 'not statistically significant'} [{rid}].")
    elif r.op in ("anova_oneway", "kruskal") and "p_value" in v:
        sig = v["p_value"] < 0.05
        out.append(f"**{P['value']}** {'differs' if sig else 'does not clearly differ'} across **{P['group']}** groups ({_p(v['p_value'])}). "
                   f"{'The test does not say which groups differ.' if sig else 'This does not prove the groups are equal; the data may be too limited to detect a difference.'} [{rid}]")
    elif r.op == "chi2_independence" and "p_value" in v:
        sig = v["p_value"] < 0.05
        out.append(f"**{P['a']}** and **{P['b']}** are {'associated' if sig else 'not clearly associated'} ({_p(v['p_value'])}, Cramer's V = {v['cramers_v']:.2f}) [{rid}].")
    elif r.op == "linear_regression" and "r_squared" in v:
        out.append(f"The model explains {v['r_squared'] * 100:.1f}% of the variation in **{P['y']}** (R-squared = {v['r_squared']:.2f}, n = {_g(v['n'])}). "
                   "Coefficients describe association, not cause [" + rid + "].")
    elif r.op == "describe":
        for row in r.tables.get("summary", [])[:6]:
            if row.get("mean") is not None and row.get("min") is not None:
                out.append(f"**{row['column']}**: typical (median) value {_g(row['median'])}, mean {_g(row['mean'])}, ranging from {_g(row['min'])} to {_g(row['max'])} "
                           f"across {_g(row['count'])} non-missing values [{rid}].")
    elif r.op == "chart" and r.chart:
        out.append(f"A chart is included: {r.chart.title} [{rid}].")
    elif r.op == "sql_query":
        rows = r.tables.get("rows", [])
        keys = list(rows[0]) if rows else []
        if 0 < len(rows) <= 30 and len(keys) == 2 and isinstance(rows[0][keys[1]], (int, float)):
            out.append(f"{keys[1]} by {keys[0]}: " + "; ".join(f"{x[keys[0]]} = {_g(x[keys[1]])}" for x in rows) + f" [{rid}].")
        else:
            out.append(f"The query returned {_g(len(rows))} row(s); the first rows are shown in the tables below [{rid}].")
    return out


def build_summary(question: str, plan: Plan, rec: ExecutionRecord, profile: DatasetProfile, validation=None, fixes_applied: bool = False) -> list[str]:
    """Plain-language report paragraphs (markdown). Deterministic; numbers are copied from stored results."""
    fixes_applied = fixes_applied or any("User-approved fix" in a for a in plan.assumptions)
    P: list[str] = []
    P.append(f"You asked: *{question or 'manual analysis plan'}*. DataPilot analysed {_g(rec.n_rows_cleaned or rec.n_rows_source)} rows "
             f"({_g(profile.n_cols)} columns).")
    failed_ids = validation.failed_result_ids() if validation is not None else set()
    ok = [r for r in rec.results if r.status == "ok" and r.result_id not in failed_ids]
    withheld = [r for r in rec.results if r.status == "ok" and r.result_id in failed_ids]  # computed, but did not survive re-computation
    bad = [r for r in rec.results if r.status != "ok"]
    findings: list[str] = []
    for r in ok:
        findings += _step_summary(r, plan)
    if findings:
        P.append("**What the data show**")
        P += [f"- {x}" for x in findings]
    elif not bad and not withheld:
        P.append("No computed finding could be summarised in words; see the tables and charts below.")
    if withheld:
        P.append("**Withheld because verification failed**")
        for r in withheld:
            why = "; ".join(f.message[:170] for f in validation.for_result(r.result_id) if f.severity == "FAIL")[:360]
            P.append(f"- Step {r.step_id} ({r.op}): this result did not match an independent re-computation, so no conclusion is stated from it. Reason: {why}")
        if not findings:
            P.append("DataPilot could not produce a verified answer to this question. Try rephrasing it, naming the columns you mean, or checking the data for the issues listed in the audit.")
    if bad:
        P.append("**What could not be completed**")
        for r in bad:
            why, fix = diagnose_step_error(r.op, (r.error or {}).get("message", ""))
            P.append(f"- Step {r.step_id} ({r.op}): {why} Suggested fix: {fix}")
    caveats: list[str] = []
    if rec.sample_info and rec.sample_info.get("engine") != "duckdb":
        caveats.append("The file is large and was analysed on a random sample, so results are estimates for the full file.")
    for w in profile.warnings:
        if fixes_applied and w.code in ("ISOLATED_EXTREME", "DUPLICATE_ROWS") or (fixes_applied and "duplicated" in w.message):
            continue
        if w.code in ("ISOLATED_EXTREME", "NUMERIC_AS_TEXT") or (w.kind == "observed" and w.code not in ("MISSING_VALUES",)):
            caveats.append(f"{w.column + ': ' if w.column else ''}{w.message}")
    for r in ok:
        for a in r.assumptions:
            if a.status == "violated":
                caveats.append(f"step {r.step_id}: assumption '{a.name}' looks violated ({a.detail[:140]})")
    if caveats:
        P.append("**Data quality and reliability notes**")
        P += [f"- {c}" for c in caveats[:8]]
        if not fixes_applied and (profile.n_duplicate_rows or any(w.code == "ISOLATED_EXTREME" for w in profile.warnings)):
            P.append("- Suggested next step: tick the data fixes (remove duplicates / exclude the isolated extreme value) before running, then compare the results.")
    if validation is not None:
        n_fail = sum(f.severity == "FAIL" for f in validation.findings)
        n_warn = sum(f.severity == "WARN" for f in validation.findings)
        P.append(f"**Verification:** validation status {validation.overall} ({n_fail} failing, {n_warn} warning findings). "
                 + ("Treat any statement above with a failing check as unreliable." if n_fail else "All stored numbers were re-checked against independent calculations."))
    else:
        P.append("**Verification:** the validation stage was off, so none of this was independently checked.")
    return P
