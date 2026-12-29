# PraxisNote

AI scribe for medical practices, built as portfolio proof for AI Engineer
roles in healthtech. Draft first, human approves, every decision audited.

Live demo: https://praxisnote.meowlabs.id (synthetic data only, not for
clinical use)

A consultation transcript (German or English) becomes a structured draft:
complaint, finding, diagnosis, action, follow-up, urgency, billing code
suggestion. Every field carries confidence and, where possible, the source
sentence it came from. Nothing auto-saves. A doctor approves, edits, or
rejects, and the decision lands in an audit log. That is the human
oversight pattern the EU AI Act expects for clinical AI.

## Architecture

```
transcript
  -> injection guard        pattern score, blocks and routes to human
  -> PII redaction          email, phone, dates, insurance no, names
  -> triage router          TF-IDF + logistic regression, CPU, urgency
  -> extraction             LLM (OpenAI-compatible) when configured,
                            deterministic rules as baseline and fallback
  -> draft pending approval confidence + source quote per field
  -> human decision         approve / edit / reject, SQLite audit log
```

Small model first, LLM only where it earns its cost. Provider failure
falls back to rules and says so in the response, never silently.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --port 8000
# open http://localhost:8000
```

Optional LLM extraction, any OpenAI-compatible endpoint:

```bash
LLM_API_KEY=... LLM_BASE_URL=https://api.openai.com/v1 LLM_MODEL=gpt-4o-mini \
  .venv/bin/uvicorn app.main:app --port 8000
```

Docker: `docker build -t praxisnote . && docker run -p 8000:8000 praxisnote`

## Evaluation

50 synthetic locked cases, German and English, 12 conditions, gold fields
known by construction. Field-level exact match, run 29 Dec 2026:

| Field | Accuracy |
|---|---|
| complaint, finding, diagnosis, action, followup | 50/50 each |
| urgency (triage model) | 50/50 |
| billing_code (fictional SYN codes) | 50/50 |
| overall | 100% of fields, p50 latency 0.7 ms |

Read that number honestly: the transcripts are template-structured and the
rule extractor reads the segment markers, so 100% proves pipeline
mechanics, guardrails, and the eval harness. It does not prove clinical
validity or accuracy on messy real dictation. Next hardening step is an
unstructured transcript set where rules degrade and the LLM path must
beat them on the same locked set.

Messy dictation set, 30 cases, no segment markers, filler, shuffled
order, abbreviations. Token F1 for text fields, exact for urgency and
billing. Run 29 Dec 2026:

| Field | Rules + keywords | LLM extraction |
|---|---|---|
| complaint | 0.216 | 0.832 |
| finding | 0.375 | 0.710 |
| diagnosis | 0.857 | 0.952 |
| action | 0.350 | 0.809 |
| followup | 0.227 | 0.790 |
| urgency | 1.000 | 1.000 |
| billing_code | 0.800 | 0.733 |
| overall | 0.546 | 0.832 |

Reading: rules collapse without markers, the LLM earns its cost on
messy dictation, and the small triage model matches the LLM on urgency
at CPU cost. Billing lookup is worse after LLM extraction because free
diagnosis phrasing misses the exact-match code table. Canonicalising
diagnosis before lookup is the next fix. LLM arm was an LLM given
transcripts only, no gold. Still synthetic, 12 base scenarios cycled.

Tests: `.venv/bin/python -m unittest discover -s tests` (6 tests: dataset,
draft shape, emergency triage, injection block, PII redaction,
no invented fields).

## Limits

- Synthetic data only. No real patient data, no real billing codes.
- Rule extractor needs segment markers. Free dictation needs the LLM path.
- Triage model trains on template phrases. Real triage needs real data,
  clinical review, and regulatory work this demo does not claim.
- Single-file frontend for the MVP slice. React port is a later step.

## Stack

Python, FastAPI, scikit-learn, SQLite, vanilla JS frontend, Docker.
Chosen to match healthtech practice-management stacks: TypeScript and
React on the client, Python AI service, PostgreSQL in production,
Docker everywhere.
