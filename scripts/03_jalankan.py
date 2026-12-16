"""Langkah 3: jawab 10 pertanyaan tanpa RAG dan dengan GraphRAG (k = 1, 2, 3).

Jalankan:  python scripts/03_jalankan.py
"""
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import muat_graf  # noqa: E402
from src.llm import GENERATOR, panggil, pesan_generator  # noqa: E402
from src.retrieval import ambil_subgraf, ke_teks, pilih_relasi  # noqa: E402


def main():
    soal = pd.read_csv(ROOT / "configs" / "questions.csv", keep_default_na=False)
    mulai = time.time()
    graf = muat_graf()
    print(f"Indexing: graf dibangun {time.time() - mulai:.1f} detik, 0 token LLM")

    hasil = []
    for q in soal.to_dict("records"):
        relasi = pilih_relasi(q["pertanyaan"], q["entitas"])
        for konfigurasi, k in [
            ("tanpa_rag", 0),
            ("graphrag_k1", 1),
            ("graphrag_k2", 2),
            ("graphrag_k3", 3),
        ]:
            triple, konteks = [], None
            if k:
                triple = ambil_subgraf(graf, q["entitas"], relasi, k)
                konteks = ke_teks(triple)
            r = panggil(
                pesan_generator(q["pertanyaan"], konteks),
                GENERATOR,
                f"{q['id']}:{konfigurasi}",
            )
            hasil.append(
                {
                    "no": q["no"],
                    "id": q["id"],
                    "konfigurasi": konfigurasi,
                    "jawaban_model": r["jawaban"],
                    "token_masuk": r["token_masuk"],
                    "token_keluar": r["token_keluar"],
                    "jumlah_triple": len(triple),
                    "finish_reason": r["finish_reason"],
                }
            )
            print(f"{q['no']:>2} {konfigurasi:<12} {r['jawaban'][:70]}")

    keluaran = ROOT / "results" / "jawaban.csv"
    keluaran.parent.mkdir(exist_ok=True)
    pd.DataFrame(hasil).to_csv(keluaran, index=False, encoding="utf-8")
    print(f"Disimpan ke {keluaran}")


if __name__ == "__main__":
    main()
