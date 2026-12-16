"""Langkah 6: pisahkan kesalahan retrieval dan kesalahan generasi.

Jalankan:  python scripts/06_analisis_galat.py   (tanpa memanggil LLM)
Catatan: "ada di konteks" berarti entitasnya muncul di subgraf; itu belum
menjamin jalur relasi yang tepat juga terambil.
"""
import importlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import muat_graf  # noqa: E402
from src.retrieval import ambil_subgraf, pilih_relasi  # noqa: E402

evaluasi = importlib.import_module("04_evaluasi")
normal, pecah = evaluasi.normal, evaluasi.pecah


def main():
    soal = pd.read_csv(ROOT / "configs" / "questions.csv", keep_default_na=False)
    jawaban = pd.read_csv(ROOT / "results" / "jawaban.csv", keep_default_na=False)
    jawaban = jawaban.set_index(["id", "konfigurasi"]).jawaban_model
    graf = muat_graf()

    hasil = []
    for q in soal.to_dict("records"):
        relasi = pilih_relasi(q["pertanyaan"], q["entitas"])
        emas = q["jawaban_emas"].split("|")
        for k in (1, 2, 3):
            triple = ambil_subgraf(graf, q["entitas"], relasi, k)
            konteks = {normal(x) for s, _, o in triple for x in (s, o)}
            dijawab = set(pecah(jawaban[(q["id"], f"graphrag_k{k}")]))
            di_konteks = [e for e in emas if normal(e) in konteks]
            tidak_diambil = [e for e in emas if normal(e) not in konteks]
            tidak_disebut = [e for e in di_konteks if normal(e) not in dijawab]
            hasil.append(
                {
                    "no": q["no"],
                    "k": k,
                    "jumlah_emas": len(emas),
                    "emas_di_konteks": len(di_konteks),
                    "gagal_retrieval": len(tidak_diambil),
                    "gagal_generasi": len(tidak_disebut),
                    "contoh_gagal_generasi": "; ".join(tidak_disebut[:5]),
                }
            )

    tabel = pd.DataFrame(hasil)
    keluaran = ROOT / "results" / "analisis_galat.csv"
    tabel.to_csv(keluaran, index=False, encoding="utf-8")
    print(tabel.to_string(index=False))
    print(f"\nDisimpan ke {keluaran}")


if __name__ == "__main__":
    main()
