"""Langkah 2: ukur retrieval pada data DEV (tanpa memanggil LLM).

Jalankan:  python scripts/02_uji_retrieval.py
           python scripts/02_uji_retrieval.py --maks 300
"""
import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import muat_graf, muat_pertanyaan  # noqa: E402
from src.retrieval import MAKS_TRIPLE, ambil_subgraf, pilih_relasi  # noqa: E402

SEED = 42
JUMLAH_SAMPEL = 300


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--maks", type=int, default=MAKS_TRIPLE)
    maks = parser.parse_args().maks

    graf = muat_graf()
    hasil = []
    print(f"Batas triple: {maks}")
    print("soal   k  recall  lengkap  rata2_triple")
    for hop in (1, 2, 3):
        semua = muat_pertanyaan(hop, "dev")
        sampel = random.Random(SEED).sample(semua, min(JUMLAH_SAMPEL, len(semua)))
        for k in (1, 2, 3):
            recall, lengkap, ukuran = 0.0, 0, 0
            for q in sampel:
                relasi = pilih_relasi(q["pertanyaan"], q["entitas"])
                triple = ambil_subgraf(graf, q["entitas"], relasi, k, maks)
                simpul = {x for s, _, o in triple for x in (s, o)}
                emas = set(q["jawaban"])
                r = len(emas & simpul) / len(emas)
                recall += r
                lengkap += r == 1
                ukuran += len(triple)
            n = len(sampel)
            baris = {
                "hop_soal": hop,
                "k": k,
                "maks_triple": maks,
                "recall_jawaban": round(recall / n, 3),
                "proporsi_lengkap": round(lengkap / n, 3),
                "rata_triple": round(ukuran / n, 1),
                "n": n,
                "seed": SEED,
            }
            hasil.append(baris)
            print(
                f"{hop}-hop  {k}  {baris['recall_jawaban']:.3f}   "
                f"{baris['proporsi_lengkap']:.3f}    {baris['rata_triple']}"
            )

    keluaran = ROOT / "results" / f"retrieval_dev_maks{maks}.csv"
    keluaran.parent.mkdir(exist_ok=True)
    with keluaran.open("w", newline="", encoding="utf-8") as f:
        penulis = csv.DictWriter(f, fieldnames=list(hasil[0]))
        penulis.writeheader()
        penulis.writerows(hasil)
    print(f"Disimpan ke {keluaran}")


if __name__ == "__main__":
    main()
