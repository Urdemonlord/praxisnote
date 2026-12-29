"""Messy dictation eval set. Free-form, no segment markers.

Filler words, shuffled order, abbreviations, typos, chatter, negations.
Gold fields are semantic, so scoring uses token F1, not exact match.
Still synthetic. Harder than data_gen templates, closer to dictation,
still not real patient data.
"""
import json
import os
import random

# Each entry: lang, urgency, billing, messy transcript, gold fields.
# Written as dictation a doctor might actually produce between patients.
MESSY = [
    ("de", "routine", "SYN-101",
     "also Frau äh Patientin seit Montag Fieber, Glieder tun weh, "
     "38,6 gemessen, Rachen rot. klingt nach grippalem Infekt. "
     "soll sich schonen, viel trinken. in ner Woche nochmal schauen",
     {"complaint": "Fieber und Gliederschmerzen seit Montag",
      "finding": "38,6 Grad, Rachen gerötet", "diagnosis": "grippaler Infekt",
      "action": "Ruhe und viel Flüssigkeit", "followup": "Kontrolle in einer Woche"}),
    ("en", "routine", "SYN-102",
     "back pain lower back about a week now, worse sitting. "
     "movement limited but neuro fine, no leg weakness. muscular most likely. "
     "physio and heat, come back if it gets worse",
     {"complaint": "lower back pain for one week",
      "finding": "limited mobility, no neurological deficits",
      "diagnosis": "muscular low back pain",
      "action": "physiotherapy and heat", "followup": "return if worse"}),
    ("de", "emergency", "SYN-111",
     "Brustschmerz seit ner Stunde, strahlt in linken Arm, kaltschweißig. "
     "RR 160/100. V.a. ACS. Notarzt ist gerufen, EKG läuft. "
     "geht stationär, keine Diskussion",
     {"complaint": "Brustschmerzen seit einer Stunde mit Ausstrahlung in den Arm",
      "finding": "kaltschweißig, Blutdruck 160 zu 100",
      "diagnosis": "akutes Koronarsyndrom Verdacht",
      "action": "Notarzt gerufen, EKG geschrieben",
      "followup": "stationäre Aufnahme"}),
    ("en", "urgent", "SYN-106",
     "cough ten days, productive, sounds rough. crackles right base. "
     "probably bronchitis, maybe worse. chest xray ordered, "
     "results in three days, sooner if breathless",
     {"complaint": "severe cough for ten days with sputum",
      "finding": "crackles at right base", "diagnosis": "suspected bronchitis",
      "action": "chest x-ray ordered", "followup": "results review in three days"}),
    ("de", "routine", "SYN-103",
     "Blutdruckkontrolle, daheim öfter über 150 systolisch. heute 148/92. "
     "Hypertonie soweit eingestellt. Medikation so lassen. "
     "Langzeitmessung in drei Monaten einplanen",
     {"complaint": "Blutdruck zu Hause oft über 150",
      "finding": "Blutdruck 148 zu 92", "diagnosis": "arterielle Hypertonie",
      "action": "Medikation unverändert", "followup": "Langzeitmessung in drei Monaten"}),
    ("en", "routine", "SYN-104",
     "diabetes review, mornings running high. hba1c came back 7.4. "
     "type 2, diet counselling offered, she seemed keen. labs again in six weeks",
     {"complaint": "diabetes, morning glucose elevated",
      "finding": "HbA1c 7.4 percent", "diagnosis": "type 2 diabetes",
      "action": "dietary counselling offered", "followup": "lab check in six weeks"}),
    ("de", "routine", "SYN-105",
     "rechtes Knie tut weh beim Treppensteigen, schon länger. "
     "leichter Erguss, stabil ist es. beginnende Gonarthrose passt. "
     "Übungen gezeigt, in vier Wochen Kontrolle",
     {"complaint": "Knieschmerzen rechts beim Treppensteigen",
      "finding": "leichter Erguss, Stabilität erhalten",
      "diagnosis": "beginnende Gonarthrose",
      "action": "Kräftigungsübungen gezeigt", "followup": "Kontrolle in vier Wochen"}),
    ("en", "urgent", "SYN-108",
     "bad headache since yesterday, photophobia a bit. neuro exam normal, "
     "neck supple, no fever. migraine most likely. diary for now, review two weeks",
     {"complaint": "severe headache since yesterday",
      "finding": "neurologically normal, neck supple",
      "diagnosis": "suspected migraine", "action": "headache diary",
      "followup": "review in two weeks"}),
    ("de", "routine", "SYN-109",
     "Ausschlag an beiden Armen, juckt stark. Papeln, gerötet, "
     "keine Superinfektion. allergisches Kontaktekzem denke ich. "
     "Kortisonsalbe aufgeschrieben, in zehn Tagen zeigen",
     {"complaint": "juckender Hautausschlag an beiden Armen",
      "finding": "erythematöse Papeln, keine Superinfektion",
      "diagnosis": "allergisches Kontaktekzem",
      "action": "kortisonhaltige Salbe", "followup": "Kontrolle in zehn Tagen"}),
    ("en", "routine", "SYN-110",
     "not sleeping for a month, wakes at 3am. no snoring, no meds causing it. "
     "primary insomnia picture. sleep hygiene talked through, "
     "check again in a month",
     {"complaint": "insomnia for one month",
      "finding": "no organic cause identified", "diagnosis": "primary insomnia",
      "action": "sleep hygiene discussed", "followup": "follow-up in one month"}),
    ("de", "routine", "SYN-107",
     "Magen drückt nach dem Essen, seit zwei Wochen. Bauch weich, "
     "epigastrisch druckschmerzhaft. Gastritis Verdacht. "
     "Säureblocker zwei Wochen, dann Rückmeldung",
     {"complaint": "Magenschmerzen nach dem Essen",
      "finding": "Abdomen weich, Druckschmerz epigastrisch",
      "diagnosis": "Gastritis Verdacht", "action": "Säureblocker zwei Wochen",
      "followup": "Kontrolle bei anhaltenden Beschwerden"}),
    ("de", "urgent", "SYN-112",
     "Kind, hohes Fieber zwei Tage, weint viel. rechtes Trommelfell rot. "
     "Otitis media rechts. Fiebersaft nach Gewicht dosiert. "
     "in zwei Tagen wieder vorstellen, früher wenn schlechter",
     {"complaint": "Kind mit hohem Fieber seit zwei Tagen",
      "finding": "Trommelfell rechts gerötet", "diagnosis": "Otitis media rechts",
      "action": "fiebersenkendes Mittel dosiert",
      "followup": "Kontrolle in zwei Tagen"}),
]

FILLER_DE = [" ähm", " also", " ja", " halt"]
FILLER_EN = [" um", " so", " yeah", " like"]


def generate_messy(n=30, seed=7):
    """30 cases: the 12 hand-written dictations, cycled with filler noise
    and shuffled sentence order on later cycles. Gold stays semantic."""
    rng = random.Random(seed)
    cases = []
    for i in range(n):
        lang, urgency, billing, transcript, gold = MESSY[i % len(MESSY)]
        cycle = i // len(MESSY)
        text = transcript
        if cycle >= 1:
            sentences = [s.strip() for s in text.split(". ") if s.strip()]
            rng.shuffle(sentences)
            text = ". ".join(sentences)
            filler = rng.choice(FILLER_DE if lang == "de" else FILLER_EN)
            text = text.replace(", ", f",{filler} ", 1)
        cases.append({
            "id": f"messy-{i + 1:03d}", "lang": lang, "transcript": text,
            "gold": {**gold, "urgency": urgency, "billing_code": billing},
        })
    return cases


def write_messy(path="data/messy_cases.json"):
    cases = generate_messy()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cases, fh, ensure_ascii=False, indent=1)
    return cases


if __name__ == "__main__":
    print(f"wrote {len(write_messy())} messy cases")
