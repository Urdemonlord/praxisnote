# APP-MAP: PraxisNote

Rule: an agent that adds, removes, or moves a screen or section updates
this map in the same change.

| Screen or section | Owning file |
|---|---|
| Page shell, header, layout | `static/index.html` |
| Transcript input, sample loader, create draft | `static/index.html` |
| Draft fields, confidence bars, source quotes | `static/index.html` |
| Approve, edit, reject actions | `static/index.html`, `app/main.py` |
| Eval panel | `static/index.html`, `app/evaluate.py` |
| Audit log panel | `static/index.html`, `app/main.py` |
| API routes, draft lifecycle, SQLite audit | `app/main.py` |
| Injection guard, PII redaction, triage, extraction | `app/pipeline.py` |
| Synthetic dataset, 50 locked cases | `app/data_gen.py`, `data/eval_cases.json` |
| Eval harness and report | `app/evaluate.py`, `data/eval_report.json` |
| Messy dictation dataset and eval | `app/data_messy.py`, `app/evaluate_messy.py`, `data/messy_eval_report.json` |
| Tests | `tests/test_pipeline.py` |
