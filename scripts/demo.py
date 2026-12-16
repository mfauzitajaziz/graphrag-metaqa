"""Demo live satu pertanyaan:  python scripts/demo.py --no 4"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import muat_graf  # noqa: E402
from src.llm import GENERATOR, panggil, pesan_generator  # noqa: E402
from src.retrieval import ambil_subgraf, ke_teks, pilih_relasi  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no", type=int, default=4, choices=range(1, 11))
    nomor = parser.parse_args().no

    soal = pd.read_csv(ROOT / "configs" / "questions.csv", keep_default_na=False)
    q = soal[soal.no == nomor].iloc[0]
    graf = muat_graf()
    relasi = pilih_relasi(q.pertanyaan, q.entitas)
    triple = ambil_subgraf(graf, q.entitas, relasi, 3)

    print(f"Model      : {GENERATOR['model']} (temperature 0)")
    print(f"Pertanyaan : {q.pertanyaan}")
    print(f"Jawaban emas: {q.jawaban_emas}")
    print(f"Relasi     : {', '.join(sorted(relasi))}")
    print(f"Subgraf    : {len(triple)} triple, contoh:")
    print(ke_teks(triple[:5]))

    for nama, konteks in [("Tanpa RAG", None), ("GraphRAG", ke_teks(triple))]:
        r = panggil(pesan_generator(q.pertanyaan, konteks), GENERATOR,
                    "demo", pakai_cache=False)
        total = r["token_masuk"] + r["token_keluar"]
        print(f"\n== {nama} ==\n{r['jawaban']}")
        print(f"Token: masuk {r['token_masuk']}, keluar {r['token_keluar']}, total {total}")


if __name__ == "__main__":
    main()
