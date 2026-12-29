"""Indonesian messy dictation eval: rules arm versus LLM arm.

Rules arm runs with the LLM key removed from the environment.
LLM arm uses whatever provider LLM_API_KEY configures.
Text fields scored by token F1, urgency and billing exact.
"""
import json
import os
import re
import time

from .data_id import generate_id_cases
from .pipeline import PraxisPipeline

TEXT_FIELDS = ["complaint", "finding", "diagnosis", "action", "followup"]


def token_f1(pred, gold):
    if not pred:
        return 0.0
    pred_tokens = re.findall(r"[a-z0-9]+", pred.lower())
    gold_tokens = re.findall(r"[a-z0-9]+", gold.lower())
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = 0
    remaining = list(gold_tokens)
    for token in pred_tokens:
        if token in remaining:
            common += 1
            remaining.remove(token)
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def run_arm(pipeline, cases):
    scores = {f: [] for f in TEXT_FIELDS}
    urgency_hits, billing_hits, latencies = 0, 0, []
    for case in cases:
        started = time.time()
        result = pipeline.run(case["transcript"])
        latencies.append((time.time() - started) * 1000)
        gold = case["gold"]
        for field in TEXT_FIELDS:
            scores[field].append(
                token_f1(result["fields"][field]["value"], gold[field]))
        urgency_hits += result["fields"]["urgency"]["value"] == gold["urgency"]
        billing_hits += \
            result["fields"]["billing_code"]["value"] == gold["billing_code"]
    report = {f: round(sum(v) / len(v), 4) for f, v in scores.items()}
    report["urgency"] = round(urgency_hits / len(cases), 4)
    report["billing_code"] = round(billing_hits / len(cases), 4)
    report["overall"] = round(
        sum(report.values()) / len(report), 4)
    latencies.sort()
    report["latency_p50_ms"] = round(latencies[len(latencies) // 2], 2)
    return report


def main():
    cases = generate_id_cases(30)
    pipeline = PraxisPipeline()
    saved_key = os.environ.pop("LLM_API_KEY", None)
    rules = run_arm(pipeline, cases)
    report = {"cases": len(cases), "language": "id",
              "rules": rules, "llm": None,
              "limit": "synthetic messy dictation, gold by construction, "
                       "proves relative behaviour, not clinical validity"}
    if saved_key:
        os.environ["LLM_API_KEY"] = saved_key
        report["llm"] = run_arm(pipeline, cases)
        report["llm_model"] = os.environ.get("LLM_MODEL", "default")
    os.makedirs("data", exist_ok=True)
    with open("data/id_eval_report.json", "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
