"""Indonesian messy dictation eval set. Synthetic, gold known by
construction. No markers, filler words, shuffled order, abbreviations,
the way dictation actually sounds in an Indonesian practice."""

# complaint, finding, diagnosis, action, followup, urgency, billing
SCENARIOS = [
    ("batuk udah tiga hari, semalam demam 38,6",
     "paru bersih, tenggorokan merah", "bronkitis",
     "istirahat, banyak minum, parasetamol kalau perlu",
     "kembali seminggu lagi kalau belum membaik", "routine", "SYN-106"),
    ("nyeri dada menjalar ke lengan kiri sejak satu jam, sesak napas",
     "tekanan darah 160/100, keringat dingin", "sindrom koroner akut",
     "EKG segera, oksigen, rujuk IGD",
     "rawat inap untuk observasi", "emergency", "SYN-111"),
    ("nyeri punggung bawah sejak dua minggu, susah membungkuk",
     "gerak terbatas, tidak ada defisit neurologis", "lumbalgi",
     "fisioterapi dan kompres hangat",
     "kontrol empat minggu lagi", "routine", "SYN-102"),
    ("kontrol tekanan darah, di rumah sering di atas 150",
     "tekanan darah hari ini 148/92", "hipertensi",
     "obat dilanjutkan seperti biasa",
     "cek tekanan darah 24 jam tiga bulan lagi", "routine", "SYN-103"),
    ("kontrol gula darah, gula pagi sering tinggi",
     "HbA1c 7,4 persen", "diabetes melitus tipe 2",
     "konseling pola makan ditawarkan",
     "cek lab enam minggu lagi", "routine", "SYN-104"),
    ("nyeri lutut kanan kalau naik tangga",
     "ada cairan ringan, stabilitas baik", "pengapuran lutut",
     "latihan penguatan otot diajarkan",
     "kontrol empat minggu lagi", "routine", "SYN-105"),
    ("nyeri ulu hati setelah makan, perut kembung",
     "perut lemas, nyeri tekan epigastrium", "gastritis",
     "obat penekan asam dua minggu",
     "kembali kalau keluhan menetap", "routine", "SYN-107"),
    ("sakit kepala hebat sejak kemarin, mual",
     "neurologis normal, leher tidak kaku", "migrain",
     "catat buku harian sakit kepala",
     "kontrol dua minggu lagi", "urgent", "SYN-108"),
    ("ruam gatal di kedua lengan sejak tiga hari",
     "papula kemerahan, tidak ada infeksi sekunder", "eksim",
     "salep kortikosteroid diresepkan",
     "kontrol sepuluh hari lagi", "routine", "SYN-109"),
    ("sulit tidur sejak sebulan, sering terbangun",
     "tidak ada penyebab organik", "insomnia",
     "edukasi kebersihan tidur",
     "kontrol sebulan lagi", "routine", "SYN-110"),
    ("anak demam tinggi dua hari, rewel",
     "gendang telinga kanan merah", "otitis media",
     "obat penurun demam sesuai berat badan",
     "kontrol dua hari lagi", "urgent", "SYN-112"),
    ("demam dan nyeri badan tiga hari, lemas",
     "suhu 38,6, tenggorokan merah", "infeksi saluran napas atas",
     "istirahat dan banyak minum",
     "kembali seminggu lagi", "routine", "SYN-101"),
]

FILLERS = ["eh dok, ", "jadi gini, ", "anu, ", "ya itu, ", ""]
TAILS = [", gitu aja sih.", ", ya kurang lebih begitu.", ".", ", dok."]


def generate_id_cases(n=30):
    cases = []
    for i in range(n):
        complaint, finding, diagnosis, action, followup, urgency, billing = \
            SCENARIOS[i % len(SCENARIOS)]
        variant = i // len(SCENARIOS)
        filler = FILLERS[i % len(FILLERS)]
        tail = TAILS[i % len(TAILS)]
        if variant == 0:
            transcript = (f"{filler}pasiennya {complaint}. {finding}. "
                          f"kayaknya {diagnosis}. disuruh {action}. "
                          f"{followup}{tail}")
        elif variant == 1:
            transcript = (f"{followup} ya. {filler}keluhannya {complaint}, "
                          f"pemeriksaan {finding}. diagnosis {diagnosis}, "
                          f"tindakan {action}{tail}")
        else:
            transcript = (f"{diagnosis} ini. {filler}{complaint}, "
                          f"{finding}. {action}, terus {followup}{tail}")
        cases.append({
            "id": f"id-{i + 1:02d}",
            "transcript": transcript,
            "gold": {
                "complaint": complaint, "finding": finding,
                "diagnosis": diagnosis, "action": action,
                "followup": followup, "urgency": urgency,
                "billing_code": billing,
            },
        })
    return cases
