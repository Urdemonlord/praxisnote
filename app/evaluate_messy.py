"""Messy dictation eval: rules+keywords vs LLM extraction.

Semantic gold, so text fields score token F1. Urgency and billing
score exact. LLM extractions come from data/llm_extractions.json
when present, produced by an LLM given transcripts only, no gold.
"""
import json
import os
import re
import statistics
from collections import Counter

from .data_messy import write_messy
from .pipeline import DIAGNOSIS_TO_BILLING, FIELDS, PraxisPipeline

TEXT_FIELDS = ["complaint", "finding", "diagnosis", "action", "followup"]


def tokens(text):
    return Counter(re.findall(r"[a-zäöüß0-9]+", (text or "").lower()))


def token_f1(got, want):
    g, w = tokens(got), tokens(want)
    if not g or not w:
        return 0.0
    overlap = sum((g & w).values())
    if not overlap:
        return 0.0
    precision = overlap / sum(g.values())
    recall = overlap / sum(w.values())
    return 2 * precision * recall / (precision + recall)


def score_arm(cases, predictions):
    per_field = {f: [] for f in FIELDS}
    for case, pred in zip(cases, predictions):
        for field in TEXT_FIELDS:
            per_field[field].append(token_f1(pred.get(field), case["gold"][field]))
        for field in ("urgency", "billing_code"):
            per_field[field].append(
                1.0 if (pred.get(field) or "").lower()
                == case["gold"][field].lower() else 0.0)
    means = {f: round(statistics.mean(v), 4) for f, v in per_field.items()}
    means["overall"] = round(statistics.mean(
        [x for v in per_field.values() for x in v]), 4)
    return means


def run():
    cases = write_messy()
    pipeline = PraxisPipeline()
    rules_pred, latencies = [], []
    for case in cases:
        result = pipeline.run(case["transcript"])
        latencies.append(result["latency_ms"])
        rules_pred.append({f: result["fields"][f]["value"] for f in FIELDS})
    report = {
        "cases": len(cases),
        "scoring": "token F1 for text fields, exact for urgency and billing",
        "rules_keywords": score_arm(cases, rules_pred),
        "rules_latency_ms_p50": round(statistics.median(latencies), 2),
    }
    llm_path = "data/llm_extractions.json"
    if os.path.exists(llm_path):
        llm = json.load(open(llm_path, encoding="utf-8"))
        by_id = {row["id"]: row for row in llm}
        llm_pred = []
        for c in cases:
            row = dict(by_id[c["id"]])
            if not row.get("billing_code") and row.get("diagnosis"):
                # billing lookup is a system table, same for both arms
                row["billing_code"] = DIAGNOSIS_TO_BILLING.get(
                    row["diagnosis"].strip().lower())
            llm_pred.append(row)
        report["llm"] = score_arm(cases, llm_pred)
        report["llm_source"] = ("LLM extraction run, transcripts only, "
                                "no gold shown to the extractor")
    report["limit"] = ("synthetic dictation, 12 base scenarios cycled, "
                       "proves relative degradation, not clinical accuracy")
    with open("data/messy_eval_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
