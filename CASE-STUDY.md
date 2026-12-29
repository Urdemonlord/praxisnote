# From patient intake to an approved clinical note, with a human in control at every step

Arya Afendi, AI Engineer, Semarang, Indonesia. I build AI systems for real
workflows and measure whether they work. This case study covers two
systems I built for the same clinical workflow, one year apart.

## The problem

Medical practices lose hours to two kinds of text work. Patients describe
symptoms in free text and someone must judge urgency fast and safely.
Doctors dictate consultations and someone must turn dictation into a
structured, billable note. Both are places where AI helps and where AI
must not act alone: a missed red flag harms a patient, an invented
diagnosis harms everyone.

## The system, two halves

```
Patient side, TRIAGE.AI (2025)          Doctor side, PraxisNote (2026)

symptom free text (Indonesian)          consultation dictation (DE / EN)
  -> TF-IDF + logistic regression         -> injection guard, PII redaction
  -> 36 red-flag rules                    -> small-model urgency router
  -> green / yellow / red triage          -> LLM extraction, rules fallback
  -> doctor dashboard review              -> draft note with confidence
                                             and source quotes
                                          -> doctor approves, edits, rejects
                                          -> audit log of every decision
```

TRIAGE.AI is a symptom checker and smart triage system for Indonesian
telehealth: Next.js frontend, FastAPI AI service, TF-IDF plus logistic
regression classifier, a 36-flag red-flag engine, three-level urgency,
and a doctor dashboard for reviewing AI output. Private repository,
built November 2025.

PraxisNote is an AI scribe for the consultation itself: dictation becomes
a structured draft (complaint, finding, diagnosis, action, follow-up,
urgency, billing suggestion), every field with confidence and a source
quote. Nothing auto-saves. The doctor approves, edits, or rejects, and
each decision is written to an audit log. That is the human-oversight
pattern the EU AI Act expects for clinical AI.

The two systems are not yet merged in code. The combined flow is the
design: intake triage feeds the consultation, the consultation feeds
the approved note, a human decides at both gates.

## The one decision that shapes both

Small specialised models first, LLM only where the input is messy,
human approval before anything is saved.

I measured that decision instead of asserting it. On 30 messy dictation
cases with no structure markers, filler, and shuffled order:

| Field | Rules + keywords | LLM extraction |
|---|---|---|
| complaint | 0.216 | 0.832 |
| finding | 0.375 | 0.710 |
| diagnosis | 0.857 | 0.952 |
| action | 0.350 | 0.809 |
| followup | 0.227 | 0.790 |
| urgency | 1.000 | 1.000 |
| overall | 0.546 | 0.832 |

Token F1 for text fields, exact for urgency. The LLM earns its cost on
messy language. The small TF-IDF triage model matches the LLM on
urgency at 1.25 ms on CPU, so urgency never waits for an LLM call.
The same pattern held in a separate Indonesian sentiment benchmark:
TF-IDF plus logistic regression reached 88.81% on a locked test set,
a fine-tuned IndoBERT reached 93.57%, and the honest answer was
"encoder when accuracy is critical, classical model when serving
cost rules", with calibration and coverage reported for both.

## Guardrails, because it is clinical

- Prompt-injection guard in front, blocked input routes to a human.
- PII redaction before text reaches any LLM provider.
- Provider failure falls back to deterministic rules and says so in
  the response. No silent degradation.
- Missing fields stay empty with low confidence. The system does not
  invent clinical facts to fill a form.
- Every draft, approval, edit, and rejection is audit-logged.

## Honest limits

- Evaluation data is synthetic: 50 structured cases and 30 messy
  dictation cases, German and English, gold known by construction.
  The numbers prove pipeline mechanics and relative model behaviour,
  not clinical validity. Real deployment needs real data, clinical
  review, and regulatory work.
- Billing codes are fictional placeholders. Real EBM or GOÄ mapping
  is a domain project of its own.
- PraxisNote is live as a demo at praxisnote.meowlabs.id with a single-file frontend. Source: github.com/Urdemonlord/praxisnote.
  TRIAGE.AI is a private repository. Neither is a certified medical
  product, and neither claims to be.

## Stack

Python, FastAPI, scikit-learn, TypeScript, Next.js, React, PostgreSQL,
SQLite for the MVP audit log, Docker. Model-agnostic LLM layer over any
OpenAI-compatible endpoint.

## What I would build next, in order

1. Merge the two halves into one flow with a shared patient case.
2. Canonicalise diagnosis before billing lookup. Free LLM phrasing
   currently costs billing accuracy, measured at 0.733 versus 0.800
   for rules.
3. A larger, messier, clinician-reviewed eval set, locked before tuning.
4. React frontend and PostgreSQL, matching production practice stacks.

## CV bullet

Built TRIAGE.AI, an Indonesian symptom triage system (TF-IDF classifier
plus 36 red-flag rules, Next.js and FastAPI, doctor review dashboard),
and PraxisNote, an AI clinical scribe with human approval and audit
logging. Measured rules versus LLM extraction on messy dictation:
0.546 versus 0.832 token F1, with a small CPU triage model matching
the LLM on urgency.

## Application paragraph

I build AI for clinical workflows with a human in control. TRIAGE.AI
triages patient symptoms in Indonesian with a small classifier and a
red-flag rule engine, reviewed by doctors in a dashboard. PraxisNote
turns consultation dictation into a structured draft note that a doctor
must approve, with confidence, source quotes, and a full audit log. I
measure before I claim: on messy dictation my rule extractor scored
0.546 token F1 against 0.832 for LLM extraction, while my small triage
model matched the LLM on urgency at CPU cost. That is how I decide
where an LLM earns its place and where it does not.
