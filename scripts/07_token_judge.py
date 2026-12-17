"""Jumlahkan token LLM judge dari log (tanpa memanggil API).

Jalankan:  python scripts/07_token_judge.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "results" / "log_panggilan.jsonl"


def main():
    terakhir = {}  # entri terbaru untuk tiap penilaian
    with LOG.open(encoding="utf-8") as f:
        for c in map(json.loads, f):
            if c["label"].startswith("judge:"):
                terakhir[c["label"]] = c
    masuk = sum(c["token_masuk"] for c in terakhir.values())
    keluar = sum(c["token_keluar"] for c in terakhir.values())
    print(f"Vonis: {len(terakhir)} | token masuk {masuk}, keluar {keluar}, "
          f"total {masuk + keluar}")


if __name__ == "__main__":
    main()
