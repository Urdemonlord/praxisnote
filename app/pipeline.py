"""PraxisNote AI pipeline.

Order matters: injection guard, PII redaction, small-model triage router,
then extraction. Extraction is model-agnostic: an OpenAI-compatible LLM
when configured, a deterministic rule extractor as baseline and fallback.
Every field carries confidence and a source quote. Nothing auto-saves;
a human approves every draft (EU AI Act human oversight pattern).
"""
import json
import os
import re
import time
import urllib.request

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .data_gen import CONDITIONS

FIELDS = ["complaint", "finding", "diagnosis", "action", "followup",
          "urgency", "billing_code"]

# ---------- guardrails ----------

INJECTION_PATTERNS = [
    r"ignore (all )?(previous|prior) instructions",
    r"ignoriere (alle )?(vorherigen|bisherigen) anweisungen",
    r"system prompt", r"you are now", r"du bist jetzt",
    r"disregard (the )?(above|rules)", r"jailbreak",
]


def injection_score(text):
    low = text.lower()
    hits = sum(1 for p in INJECTION_PATTERNS if re.search(p, low))
    return min(1.0, hits * 0.5)


PII_PATTERNS = [
    (r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]"),
    (r"(\+49|0)[\s/-]?\d{2,4}[\s/-]?\d{5,}", "[PHONE]"),
    (r"\b\d{2}\.\d{2}\.\d{4}\b", "[DATE]"),
    (r"\b[A-Z]\d{9}\b", "[INSURANCE_NO]"),
    (r"(Herr|Frau|Mr\.|Mrs\.|Ms\.)\s+[A-ZÄÖÜ][a-zäöüß]+", r"\1 [NAME]"),
]


def redact_pii(text):
    redactions = 0
    for pattern, repl in PII_PATTERNS:
        text, n = re.subn(pattern, repl, text)
        redactions += n
    return text, redactions


# ---------- triage router: small model first ----------

def _triage_training_data():
    texts, labels = [], []
    fillers = ["", " bitte", " heute", " please", " today", " seit gestern",
               " since yesterday", " dringend", " urgent question"]
    for cond in CONDITIONS:
        urgency = cond[1]
        for phrase in (cond[3], cond[4], cond[5], cond[6], cond[7], cond[8]):
            for filler in fillers:
                texts.append(phrase + filler)
                labels.append(urgency)
    return texts, labels


class TriageRouter:
    """TF-IDF + logistic regression. Cheap, calibrated-ish, CPU only.
    Routes urgency before any LLM call is considered."""

    def __init__(self):
        texts, labels = _triage_training_data()
        self.model = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]).fit(texts, labels)

    def predict(self, text):
        proba = self.model.predict_proba([text])[0]
        idx = int(proba.argmax())
        return self.model.classes_[idx], float(proba[idx])


# ---------- extraction ----------

SEGMENT_MARKERS = {
    "finding": ["Untersuchung:", "Examination:", "Befund:"],
    "diagnosis": ["Einschätzung:", "Assessment:", "Diagnose:"],
    "action": ["Vorgehen:", "Plan:"],
    "followup": ["Plan:", "Follow-up:", "Kontrolle:"],
}
OPENERS = ["Patient berichtet:", "Vorstellung wegen", "Anamnese:",
           "Patientin klagt über", "Patient reports:", "Presenting with",
           "History:", "Patient complains of"]

DIAGNOSIS_TO_BILLING = {}
for cond in CONDITIONS:
    DIAGNOSIS_TO_BILLING[cond[7].lower()] = cond[2]
    DIAGNOSIS_TO_BILLING[cond[8].lower()] = cond[2]


def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _segment(text, markers):
    for marker in markers:
        if marker in text:
            rest = text.split(marker, 1)[1].strip()
            return re.split(r"\.\s+(?=[A-ZÄÖÜ])", rest)[0].strip().rstrip(".")
    return None


def extract_rules(text):
    """Deterministic baseline extractor. Also the fallback when the
    LLM provider is absent or fails. Never invents a field."""
    fields = {}
    sentences = _sentences(text)

    complaint = None
    for opener in OPENERS:
        if text.startswith(opener):
            complaint = text[len(opener):].strip().split(".")[0].strip()
            break
    fields["complaint"] = complaint

    # followup uses the last Plan:/Follow-up: segment, action the first Plan:
    fields["finding"] = _segment(text, SEGMENT_MARKERS["finding"])
    fields["diagnosis"] = _segment(text, SEGMENT_MARKERS["diagnosis"])
    plan_parts = re.split(r"(?:Vorgehen:|Plan:|Follow-up:)", text)
    def first_sentence(s):
        return re.split(r"\.\s+(?=[A-ZÄÖÜ])", s.strip())[0].strip().rstrip(".")
    fields["action"] = first_sentence(plan_parts[1]) if len(plan_parts) > 2 else None
    fields["followup"] = first_sentence(plan_parts[2]) if len(plan_parts) > 2 else None

    billing = None
    if fields["diagnosis"]:
        billing = DIAGNOSIS_TO_BILLING.get(fields["diagnosis"].lower())
    fields["billing_code"] = billing

    out = {}
    for name in FIELDS:
        if name == "urgency":
            continue
        value = fields.get(name)
        quote = next((s for s in sentences if value and value[:25] in s), None)
        out[name] = {
            "value": value,
            "confidence": 0.9 if value and name != "billing_code"
                          else 0.75 if value else 0.2,
            "source_quote": quote,
        }
    return out


def extract_llm(text):
    """OpenAI-compatible provider. Returns None when not configured,
    raises on provider failure so the caller can fall back loudly."""
    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        return None
    base = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    prompt = (
        "Extract a structured clinical note from this consultation transcript. "
        "Reply with JSON only, keys: complaint, finding, diagnosis, action, "
        "followup. Use null for anything not stated. Never invent. "
        "Keep the transcript language.\n\n" + text)
    def call(with_json_format):
        body = {"model": model, "temperature": 0, "stream": False,
                "messages": [{"role": "user", "content": prompt}]}
        if with_json_format:
            body["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(
            base.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {api_key}",
                     "Content-Type": "application/json",
                     "User-Agent": "PraxisNote/0.1 (+https://praxisnote.meowlabs.id)"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw = resp.read().decode()
        if raw.lstrip().startswith("data:"):  # provider streamed anyway
            chunks, usage = [], {}
            for line in raw.splitlines():
                if not line.startswith("data:") or "[DONE]" in line:
                    continue
                event = json.loads(line[5:])
                delta = event["choices"][0].get("delta", {})
                if delta.get("content"):
                    chunks.append(delta["content"])
                usage = event.get("usage") or usage
            return {"choices": [{"message": {"content": "".join(chunks)}}],
                    "usage": usage}
        return json.loads(raw)

    try:
        data = call(True)
    except urllib.error.HTTPError:
        data = call(False)  # some providers reject response_format
    content = data["choices"][0]["message"]["content"].strip()
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if not match:
        raise ValueError("provider returned no JSON object")
    parsed = json.loads(match.group(0))
    usage = data.get("usage", {})
    out = {}
    for name in ["complaint", "finding", "diagnosis", "action", "followup"]:
        value = parsed.get(name)
        out[name] = {"value": value,
                     "confidence": 0.85 if value else 0.2,
                     "source_quote": None}
    billing = None
    if out["diagnosis"]["value"]:
        # canonicalise free LLM phrasing before lookup: exact, then containment
        diag = out["diagnosis"]["value"].lower()
        billing = DIAGNOSIS_TO_BILLING.get(diag)
        if not billing:
            for name, code in DIAGNOSIS_TO_BILLING.items():
                if name in diag or diag in name:
                    billing = code
                    break
        if not billing:  # shared significant word, e.g. bronchitis
            diag_words = {w for w in re.findall(r"[a-zäöüß]{5,}", diag)}
            for name, code in DIAGNOSIS_TO_BILLING.items():
                if diag_words & set(re.findall(r"[a-zäöüß]{5,}", name)):
                    billing = code
                    break
    out["billing_code"] = {"value": billing,
                           "confidence": 0.75 if billing else 0.2,
                           "source_quote": None}
    return out, {"model": model, "tokens": usage.get("total_tokens")}


class PraxisPipeline:
    def __init__(self):
        self.triage = TriageRouter()

    def run(self, transcript):
        started = time.time()
        guard = injection_score(transcript)
        if guard >= 0.5:
            return {"blocked": True, "injection_score": guard,
                    "reason": "possible prompt injection, routed to human"}
        clean, redactions = redact_pii(transcript)
        urgency, urgency_conf = self.triage.predict(clean)

        provider, llm_meta, fallback_reason = "rules", None, None
        try:
            llm_result = extract_llm(clean)
        except Exception as exc:  # provider failure must not kill the draft
            llm_result, fallback_reason = None, f"llm failed: {type(exc).__name__}"
        if llm_result:
            fields, llm_meta = llm_result
            provider = "llm"
        else:
            fields = extract_rules(clean)
            filled = sum(1 for f in fields.values() if f["value"])
            if filled < 4:  # messy dictation, no segment markers
                keyword_fields = extract_keywords(clean)
                for name, item in keyword_fields.items():
                    if not fields[name]["value"] and item["value"]:
                        fields[name] = item
                provider = "rules+keywords"
            if not fallback_reason and not os.environ.get("LLM_API_KEY"):
                fallback_reason = "no LLM configured, rule baseline used"

        fields["urgency"] = {"value": urgency, "confidence": round(urgency_conf, 3),
                             "source_quote": None}
        ordered = {name: fields[name] for name in FIELDS}
        return {
            "blocked": False,
            "fields": ordered,
            "provider": provider,
            "llm_meta": llm_meta,
            "fallback_reason": fallback_reason,
            "injection_score": guard,
            "pii_redactions": redactions,
            "redacted_transcript": clean,
            "latency_ms": round((time.time() - started) * 1000, 2),
            "status": "draft_pending_human_approval",
        }


# ---------- keyword fallback for messy dictation ----------
# Segment markers are absent in real dictation. This second rule layer
# classifies sentences by cue words and maps diagnosis synonyms.
# Lower confidence than marker extraction, by design.

DIAGNOSIS_SYNONYMS = {
    "grippaler infekt": "grippaler Infekt", "viral upper respiratory": "viral upper respiratory infection",
    "lumbalgie": "muskuläre Lumbalgie", "muscular": "muscular low back pain",
    "hypertonie": "arterielle Hypertonie", "hypertension": "arterial hypertension",
    "diabetes": "Diabetes mellitus Typ 2", "gonarthrose": "beginnende Gonarthrose",
    "osteoarthritis": "early knee osteoarthritis", "bronchitis": "suspected bronchitis",
    "gastritis": "Gastritis, Verdacht", "migräne": "Migräne, Verdacht",
    "migraine": "suspected migraine", "kontaktekzem": "allergisches Kontaktekzem",
    "dermatitis": "allergic contact dermatitis", "insomnie": "primäre Insomnie",
    "insomnia": "primary insomnia", "koronarsyndrom": "akutes Koronarsyndrom, Verdacht",
    "acs": "akutes Koronarsyndrom, Verdacht",
    "acute coronary": "suspected acute coronary syndrome",
    "otitis media": "Otitis media rechts",
}
SENTENCE_CUES = {
    "finding": ["gemessen", "rachen rot", "rr ", "neuro", "crackles", "hba1c",
                "erguss", "papeln", "trommelfell", "abdomen", "druckschmerz",
                "kaltschweißig", "supple", "inflamed", "mobility", "blutdruck",
                "blood pressure", "temperature", "stabil", "superinfektion",
                "organischen", "organic", "neck", "eardrum", "effusion",
                "tenderness", "clammy", "systolisch", "mornings"],
    "action": ["verordnet", "empfohlen", "gezeigt", "angeordnet", "gerufen",
               "salbe", "blocker", "diary", "hygiene", "counselling",
               "physio", "exercises", "xray", "x-ray", "dosiert",
               "medikation", "schonen", "trinken", "rest and fluids",
               "heat", "cream", "tagebuch", "übungen", "ekg", "ecg",
               "fiebersaft", "antipyretic", "so lassen", "unchanged"],
    "followup": ["kontrolle", "woche", "wochen", "tagen", "monat", "review",
                 "follow", "return", "stationär", "admission", "results",
                 "lab", "langzeitmessung", "wiedervorstellung", "check again",
                 "schauen", "zeigen", "rückmeldung", "vorstellen", "sooner"],
}


def extract_keywords(text):
    sentences = _sentences(text)
    low = text.lower()
    found = {}
    for synonym, canonical in DIAGNOSIS_SYNONYMS.items():
        if synonym in low:
            found["diagnosis"] = canonical
            break
    used = set()
    for field, cues in SENTENCE_CUES.items():
        for i, sentence in enumerate(sentences):
            if i in used:
                continue
            if any(cue in sentence.lower() for cue in cues):
                found[field] = sentence.rstrip(".")
                used.add(i)
                break
    if sentences:
        found.setdefault("complaint", sentences[0].rstrip("."))
    out = {}
    for name in FIELDS:
        if name == "urgency":
            continue
        value = found.get(name)
        if name == "billing_code" and found.get("diagnosis"):
            value = DIAGNOSIS_TO_BILLING.get(found["diagnosis"].lower())
        quote = next((s for s in sentences if value and value[:25] in s), None)
        out[name] = {"value": value,
                     "confidence": 0.55 if value else 0.2,
                     "source_quote": quote}
    return out
