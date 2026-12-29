"""Eval harness: locked synthetic set, field-level accuracy.

Exact-match per field against gold, plus triage accuracy and latency.
Synthetic data means a high score proves the pipeline, not clinical
validity. That limit is printed in every report.
"""
import json
import statistics

from .data_gen import write_dataset
from .pipeline import FIELDS, PraxisPipeline


def normalise(value):
    return (value or "").strip().lower().rstrip(".")


def run_eval(pipeline=None):
    pipeline = pipeline or PraxisPipeline()
    cases = write_dataset()
    per_field = {f: 0 for f in FIELDS}
    latencies, failures = [], []
    for case in cases:
        result = pipeline.run(case["transcript"])
        latencies.append(result["latency_ms"])
        for field in FIELDS:
            got = normalise(result["fields"][field]["value"])
            want = normalise(case["gold"][field])
            if got == want:
                per_field[field] += 1
            elif len(failures) < 10:
                failures.append({"case": case["id"], "field": field,
                                 "want": want, "got": got})
    n = len(cases)
    report = {
        "cases": n,
        "provider": "rules (no LLM key in eval env)"
                    if not __import__("os").environ.get("LLM_API_KEY") else "llm",
        "field_accuracy": {f: round(per_field[f] / n, 4) for f in FIELDS},
        "overall_field_accuracy": round(sum(per_field.values()) / (n * len(FIELDS)), 4),
        "latency_ms_p50": round(statistics.median(latencies), 2),
        "latency_ms_max": round(max(latencies), 2),
        "sample_failures": failures,
        "limit": "synthetic templates, proves pipeline mechanics, "
                 "not clinical validity or real-world accuracy",
    }
    with open("data/eval_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    return report


if __name__ == "__main__":
    print(json.dumps(run_eval(), indent=1))
