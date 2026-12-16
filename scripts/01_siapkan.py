"""Langkah 1: bangun graf, lalu pilih 10 pertanyaan uji secara terstratifikasi.

Jalankan dari folder proyek:  python scripts/01_siapkan.py
"""
import csv
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import muat_graf, muat_pertanyaan  # noqa: E402

SEED = 42


def main():
    graf = muat_graf()
    print(f"Jumlah simpul : {graf.number_of_nodes():,}")
    print(f"Jumlah sisi   : {graf.number_of_edges():,}")
    relasi = sorted({r for _, _, r in graf.edges(keys=True)})
    print(f"Jenis relasi  : {len(relasi)} -> {', '.join(relasi)}")

    soal = {hop: muat_pertanyaan(hop) for hop in (1, 2, 3)}
    for hop, daftar in soal.items():
        print(f"Soal uji {hop}-hop: {len(daftar):,}")

    banyak_jawaban = [q for q in soal[1] + soal[2] if len(q["jawaban"]) > 1]
    bersyarat = [q for q in soal[2] if re.search(r"\b(same|share)", q["pertanyaan"])]

    # (nomor soal, tipe skenario di tugas, kumpulan kandidat)
    slot = [
        (1, "Fakta satu hop", soal[1]),
        (2, "Fakta satu hop", soal[1]),
        (3, "Fakta satu hop", soal[1]),
        (4, "Multi-hop (2 hop)", soal[2]),
        (5, "Multi-hop (2 hop)", soal[2]),
        (6, "Multi-hop (2 hop)", soal[2]),
        (7, "Multi-hop (3 hop)", soal[3]),
        (8, "Pengganti perbandingan: 3 hop", soal[3]),
        (9, "Jawaban lebih dari satu entitas", banyak_jawaban),
        (10, "Pengganti kendala: syarat same/share", bersyarat),
    ]

    acak = random.Random(SEED)
    terpakai = set()
    terpilih = []
    for nomor, tipe, kandidat in slot:
        q = acak.choice([k for k in kandidat if k["id"] not in terpakai])
        terpakai.add(q["id"])
        terpilih.append(
            {
                "no": nomor,
                "tipe": tipe,
                "id": q["id"],
                "pertanyaan": q["pertanyaan"],
                "entitas": q["entitas"],
                "jawaban_emas": "|".join(q["jawaban"]),
                "seed": SEED,
            }
        )
        if q["entitas"] not in graf:
            print(f"PERINGATAN: entitas '{q['entitas']}' tidak ada di graf")

    keluaran = ROOT / "configs" / "questions.csv"
    keluaran.parent.mkdir(exist_ok=True)
    with keluaran.open("w", newline="", encoding="utf-8") as f:
        penulis = csv.DictWriter(f, fieldnames=list(terpilih[0]))
        penulis.writeheader()
        penulis.writerows(terpilih)

    print()
    for t in terpilih:
        print(f"{t['no']:>2}. [{t['tipe']}] {t['pertanyaan']}")
    print(f"\nDisimpan ke {keluaran}")


if __name__ == "__main__":
    main()
