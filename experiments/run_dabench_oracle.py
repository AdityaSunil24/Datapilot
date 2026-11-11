"""E1: tool accuracy vs the official DABench answer key (developer-authored plans). See docs/EVALUATION_PROTOCOL.md."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from datapilot.config import Limits
from datapilot.ingestion import load_csv
from datapilot.planning.schemas import Plan
from datapilot.reporting.claims import generate_claims
from datapilot.tools.executor import execute_isolated
from datapilot.validation.validator import validate
from experiments.scoring import matches, wilson

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data/real/dabench"
d, c = "describe", "correlation"
# id -> (file, {answer label: (kind, column(s), field)})  -- written from question text + column names only
SPEC = {
    0: ("test_ave.csv", {"mean_fare": (d, "Fare", "mean")}),
    9: ("GODREJIND.csv", {"mean_close_price": (d, "Close Price", "mean")}),
    24: ("insurance.csv", {"mean_age": (d, "age", "mean")}),
    26: ("insurance.csv", {"correlation_coefficient": (c, ("charges", "children"), "r")}),
    32: ("imp.score.ldlr.metabolome.csv", {"importance_score_std": (d, "importance.score", "std"), "importance_score_mean": (d, "importance.score", "mean")}),
    64: ("beauty and the labor market.csv", {"std_wage": (d, "wage", "std"), "mean_wage": (d, "wage", "mean")}),
    71: ("microsoft.csv", {"mean_volume": (d, "Volume", "mean"), "std_dev_volume": (d, "Volume", "std")}),
    73: ("microsoft.csv", {"correlation_coefficient": (c, ("High", "Low"), "r")}),
    208: ("fb_articles_20180822_20180829_df.csv", {"compound_mean": (d, "compound", "mean"), "compound_std": (d, "compound", "std")}),
    216: ("ferret-Pitt-2-preinf-lib2-100_sitediffsel.csv", {"std_dev": (d, "abs_diffsel", "std"), "mean": (d, "abs_diffsel", "mean")}),
    218: ("ferret-Pitt-2-preinf-lib2-100_sitediffsel.csv", {"correlation_coefficient": (c, ("positive_diffsel", "negative_diffsel"), "r")}),
    320: ("0020200722.csv", {"mean_eventmsgtype": (d, "EVENTMSGTYPE", "mean")}),
    351: ("test_x.csv", {"correlation_coefficient": (c, ("Age", "Fare"), "r")}),
    372: ("2014_q4.csv", {"mean": (d, "Trips over the past 24-hours (midnight to 11:59 pm)", "mean")}),
    472: ("oecd_education_spending.csv", {"mean_value": (d, "Value", "mean")}),
    474: ("oecd_education_spending.csv", {"correlation_coefficient": (c, ("Value", "TIME"), "r")}),
    506: ("hotel_data.csv", {"average_reviews": (d, "review_count", "mean")}),
    517: ("titanic.csv", {"correlation_pclass_fare": (c, ("Pclass", "Fare"), "r")}),
    526: ("titanic_test.csv", {"correlation_coefficient": (c, ("Pclass", "Fare"), "r")}),
    542: ("abalone.csv", {"mean_length": (d, "Length", "mean")}),
    551: ("tree.csv", {"mean_dbh_cm": (d, "DBH_CM", "mean")}),
    643: ("random_stock_data.csv", {"std_volume": (d, "Volume", "std"), "min_volume": (d, "Volume", "min"), "max_volume": (d, "Volume", "max"), "mean_volume": (d, "Volume", "mean")}),
    649: ("DES=+2006261.csv", {"mean_x": (d, "X", "mean"), "std_dev_x": (d, "X", "std")}),
    650: ("DES=+2006261.csv", {"correlation_coefficient": (c, ("X", "Y"), "r")}),
    657: ("YAHOO-BTC_USD_D.csv", {"median_close": (d, "Close", "median"), "std_close": (d, "Close", "std"), "mean_close": (d, "Close", "mean")}),
    659: ("YAHOO-BTC_USD_D.csv", {"correlation_high_low": (c, ("High", "Low"), "r")}),
    666: ("my_test_01.csv", {"std_dev": (d, "MedianHouseValue", "std"), "mean_value": (d, "MedianHouseValue", "mean")}),
    719: ("auto-mpg.csv", {"median_mpg": (d, "mpg", "median"), "mean_mpg": (d, "mpg", "mean")}),
    737: ("Credit.csv", {"mean_income": (d, "Income", "mean"), "std_dev_income": (d, "Income", "std")}),
}


def main(out_path: Path) -> int:
    labels = {j["id"]: dict(j["common_answers"]) for j in map(json.loads, (D / "da-dev-labels.jsonl").open(encoding="utf-8"))}
    rows, n_ok_q = [], 0
    for qid, (fname, answers) in SPEC.items():
        ds = load_csv(D / "tables" / fname, Limits())
        steps = []
        for i, (kind, cols) in enumerate(sorted({(k, cl) for k, cl, _ in answers.values()}, key=str), 1):
            params = {"columns": [cols]} if kind == d else {"x": cols[0], "y": cols[1]}
            steps.append({"step_id": f"s{i}", "purpose": f"oracle plan for DABench question {qid}", "op": kind, "params": params})
        plan = Plan.model_validate({"status": "ready", "analysis_type": "descriptive", "steps": steps})
        with tempfile.TemporaryDirectory() as tmp:
            rec = execute_isolated(ds, plan, Path(tmp))
            vr = validate(plan, rec, ds, generate_claims(rec), Path(tmp))
        q_all = True
        for label, (kind, cols, field) in answers.items():
            want = labels[qid].get(label)
            val = None
            if want is None:
                continue
            for r in rec.results:
                if r.status != "ok":
                    continue
                if kind == d and r.params["columns"] == [cols]:
                    val = r.tables["summary"][0].get(field)
                if kind == c and (r.params["x"], r.params["y"]) == cols:
                    val = r.values.get(field)
            from experiments.scoring import matches as m
            ok = m(val, want)
            q_all &= ok
            rows.append({"question": qid, "file": fname, "label": label, "expected": want, "computed": val, "match": ok, "validation": vr.overall,
                         "validation_fail_checks": [f.check for f in vr.findings if f.severity == "FAIL"]})
        n_ok_q += q_all
    out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    k, n = sum(r["match"] for r in rows), len(rows)
    lo, hi = wilson(k, n)
    q_n = len(SPEC)
    fp = sum(1 for r in rows if r["match"] and r["validation"] == "FAIL")
    summary = {"experiment": "E1 tool accuracy vs DABench key (oracle plans)", "questions": q_n, "questions_all_values_match": n_ok_q,
               "labelled_values": n, "values_match": k, "value_accuracy": k / n, "wilson95": [lo, hi],
               "correct_values_with_validator_FAIL": fp}
    (out_path.with_suffix(".summary.json")).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    for r in rows:
        if not r["match"]:
            print("MISMATCH", r["question"], r["file"], r["label"], "expected", r["expected"], "computed", r["computed"])
    return 0


if __name__ == "__main__":
    sys.exit(main(ROOT / "experiments/results/e1_dabench_oracle.jsonl"))
