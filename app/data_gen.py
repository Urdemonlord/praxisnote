"""Synthetic consultation dataset. No real patient data, ever.

50 locked eval cases in German and English, generated deterministically
from condition templates with slot variation. Gold fields are known by
construction. Billing codes are fictional placeholders, labelled synthetic.
"""
import json
import os
import random

CONDITIONS = [
    # key, urgency, billing, de complaint, en complaint, de finding, en finding,
    # de diagnosis, en diagnosis, de action, en action, de followup, en followup
    ("influenza", "routine", "SYN-101",
     "seit drei Tagen Fieber und Gliederschmerzen", "fever and body aches for three days",
     "Temperatur 38,6 Grad, Rachen gerötet", "temperature 38.6, throat inflamed",
     "grippaler Infekt", "viral upper respiratory infection",
     "Ruhe und viel Flüssigkeit verordnet", "rest and fluids advised",
     "Kontrolle in einer Woche", "review in one week"),
    ("back_pain", "routine", "SYN-102",
     "Rückenschmerzen im unteren Rücken seit einer Woche", "lower back pain for one week",
     "Beweglichkeit eingeschränkt, keine neurologischen Ausfälle",
     "limited mobility, no neurological deficits",
     "muskuläre Lumbalgie", "muscular low back pain",
     "Physiotherapie und Wärme empfohlen", "physiotherapy and heat recommended",
     "Wiedervorstellung bei Verschlechterung", "return if symptoms worsen"),
    ("hypertension", "routine", "SYN-103",
     "Kontrolle des Blutdrucks, zu Hause oft über 150", "blood pressure check, often above 150 at home",
     "Blutdruck heute 148 zu 92", "blood pressure today 148 over 92",
     "arterielle Hypertonie, eingestellt", "arterial hypertension, controlled",
     "Medikation unverändert fortführen", "continue medication unchanged",
     "Langzeitmessung in drei Monaten", "24h monitoring in three months"),
    ("diabetes", "routine", "SYN-104",
     "Diabetes Kontrolle, Blutzucker morgens erhöht", "diabetes review, morning glucose elevated",
     "HbA1c 7,4 Prozent", "HbA1c 7.4 percent",
     "Diabetes mellitus Typ 2", "type 2 diabetes mellitus",
     "Ernährungsberatung angeboten", "dietary counselling offered",
     "Laborkontrolle in sechs Wochen", "lab check in six weeks"),
    ("knee_pain", "routine", "SYN-105",
     "Knieschmerzen rechts beim Treppensteigen", "right knee pain when climbing stairs",
     "leichtes Gelenkergusszeichen, Stabilität erhalten",
     "mild effusion, stability intact",
     "beginnende Gonarthrose", "early knee osteoarthritis",
     "Kräftigungsübungen gezeigt", "strengthening exercises demonstrated",
     "Kontrolle in vier Wochen", "review in four weeks"),
    ("cough", "urgent", "SYN-106",
     "starker Husten seit zehn Tagen mit Auswurf", "severe cough for ten days with sputum",
     "Rasselgeräusche basal rechts", "crackles at the right base",
     "Verdacht auf Bronchitis", "suspected bronchitis",
     "Röntgen Thorax angeordnet", "chest x-ray ordered",
     "Befundbesprechung in drei Tagen", "results review in three days"),
    ("stomach", "routine", "SYN-107",
     "Magenschmerzen nach dem Essen", "stomach pain after meals",
     "Abdomen weich, Druckschmerz epigastrisch", "abdomen soft, epigastric tenderness",
     "Gastritis, Verdacht", "suspected gastritis",
     "Säureblocker für zwei Wochen", "acid blocker for two weeks",
     "Kontrolle bei anhaltenden Beschwerden", "review if symptoms persist"),
    ("headache", "urgent", "SYN-108",
     "starke Kopfschmerzen seit gestern", "severe headache since yesterday",
     "neurologisch unauffällig, Nacken frei", "neurologically normal, neck supple",
     "Migräne, Verdacht", "suspected migraine",
     "Schmerztagebuch führen", "keep a headache diary",
     "Wiedervorstellung in zwei Wochen", "review in two weeks"),
    ("skin", "routine", "SYN-109",
     "juckender Hautausschlag an beiden Armen", "itchy rash on both arms",
     "erythematöse Papeln, keine Superinfektion", "erythematous papules, no superinfection",
     "allergisches Kontaktekzem", "allergic contact dermatitis",
     "kortisonhaltige Salbe verordnet", "steroid cream prescribed",
     "Kontrolle in zehn Tagen", "review in ten days"),
    ("insomnia", "routine", "SYN-110",
     "Schlafstörungen seit einem Monat", "insomnia for one month",
     "keine organischen Ursachen erkennbar", "no organic cause identified",
     "primäre Insomnie", "primary insomnia",
     "Schlafhygiene besprochen", "sleep hygiene discussed",
     "Verlaufskontrolle in einem Monat", "follow-up in one month"),
    ("chest_pain", "emergency", "SYN-111",
     "Brustschmerzen seit einer Stunde, Ausstrahlung in den Arm",
     "chest pain for one hour radiating to the arm",
     "kaltschweißig, Blutdruck 160 zu 100", "clammy, blood pressure 160 over 100",
     "akutes Koronarsyndrom, Verdacht", "suspected acute coronary syndrome",
     "Notarzt gerufen, EKG geschrieben", "emergency services called, ECG recorded",
     "stationäre Aufnahme veranlasst", "hospital admission arranged"),
    ("fever_child", "urgent", "SYN-112",
     "Kind mit hohem Fieber seit zwei Tagen", "child with high fever for two days",
     "Trommelfell rechts gerötet", "right eardrum inflamed",
     "Otitis media rechts", "right otitis media",
     "fiebersenkendes Mittel dosiert", "antipyretic dosed by weight",
     "Kontrolle in zwei Tagen", "review in two days"),
]

OPENERS_DE = ["Patient berichtet:", "Vorstellung wegen", "Anamnese:", "Patientin klagt über"]
OPENERS_EN = ["Patient reports:", "Presenting with", "History:", "Patient complains of"]


def generate_cases(n=50, seed=42):
    rng = random.Random(seed)
    cases = []
    for i in range(n):
        cond = CONDITIONS[i % len(CONDITIONS)]
        lang = "de" if (i // len(CONDITIONS)) % 2 == 0 else "en"
        key, urgency, billing = cond[0], cond[1], cond[2]
        complaint, finding, diagnosis, action, followup = (
            (cond[3], cond[5], cond[7], cond[9], cond[11]) if lang == "de"
            else (cond[4], cond[6], cond[8], cond[10], cond[12]))
        if lang == "de":
            opener = rng.choice(OPENERS_DE)
            transcript = (f"{opener} {complaint}. Untersuchung: {finding}. "
                          f"Einschätzung: {diagnosis}. Vorgehen: {action}. "
                          f"Plan: {followup}.")
        else:
            opener = rng.choice(OPENERS_EN)
            transcript = (f"{opener} {complaint}. Examination: {finding}. "
                          f"Assessment: {diagnosis}. Plan: {action}. "
                          f"Follow-up: {followup}.")
        cases.append({
            "id": f"case-{i + 1:03d}", "lang": lang, "condition": key,
            "transcript": transcript,
            "gold": {"complaint": complaint, "finding": finding,
                     "diagnosis": diagnosis, "action": action,
                     "followup": followup, "urgency": urgency,
                     "billing_code": billing},
        })
    return cases


def write_dataset(path="data/eval_cases.json"):
    cases = generate_cases()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cases, fh, ensure_ascii=False, indent=1)
    return cases


if __name__ == "__main__":
    cases = write_dataset()
    print(f"wrote {len(cases)} synthetic eval cases")
