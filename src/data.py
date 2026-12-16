"""Membaca knowledge base dan pertanyaan MetaQA."""
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def _baca_baris(path):
    if not path.exists():
        raise SystemExit(f"File tidak ditemukan: {path}")
    return path.read_text(encoding="utf-8").splitlines()


def muat_graf(path=DATA / "kb.txt"):
    """Graf berarah G=(V,E). Tiap sisi menyimpan nama relasinya."""
    graf = nx.MultiDiGraph()
    for baris in _baca_baris(path):
        if not baris.strip():
            continue
        subjek, relasi, objek = baris.strip().split("|")
        # key=relasi membuat triple yang sama persis tidak tercatat dua kali
        graf.add_edge(subjek, objek, key=relasi, relasi=relasi)
    return graf


def muat_pertanyaan(hop, split="test"):
    """Format baris: pertanyaan dengan [entitas] <TAB> jawaban1|jawaban2"""
    path = DATA / f"{hop}-hop" / f"qa_{split}.txt"
    hasil = []
    for nomor, baris in enumerate(_baca_baris(path)):
        if not baris.strip():
            continue
        teks, jawaban = baris.strip().split("\t")
        entitas = teks[teks.index("[") + 1 : teks.index("]")]
        hasil.append(
            {
                "id": f"{hop}hop-{split}-{nomor:05d}",
                "hop": hop,
                "pertanyaan": teks.replace("[", "").replace("]", ""),
                "entitas": entitas,
                "jawaban": jawaban.split("|"),
            }
        )
    return hasil
