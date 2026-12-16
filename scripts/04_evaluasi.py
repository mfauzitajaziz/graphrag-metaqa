"""Langkah 4: EM, F1, Hit@1, LLM judge, Tabel 1, Tabel 2, dan ablasi.

Jalankan:  python scripts/04_evaluasi.py
Setelah mengisi kolom vonis_manual di results/cek_manual.csv, jalankan lagi.
"""
import json
import random
import re
import string
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llm import JUDGE, PROMPT_JUDGE, panggil  # noqa: E402

HASIL = ROOT / "results"
UTAMA = ["tanpa_rag", "graphrag_k3"]
NAMA = {"tanpa_rag": "Tanpa RAG (LLM saja)", "graphrag_k3": "GraphRAG"}
SEED = 42


def normal(teks):
    """Normalisasi gaya SQuAD."""
    teks = teks.lower()
    teks = "".join(c for c in teks if c not in string.punctuation)
    teks = re.sub(r"\b(a|an|the)\b", " ", teks)
    return " ".join(teks.split())


def pecah(jawaban):
    bagian = [normal(x) for x in re.split(r"\||\n", jawaban)]
    return [x for x in bagian if x]


def skor(jawaban, emas):
    daftar_emas = {normal(x) for x in emas.split("|")}
    prediksi = pecah(jawaban)
    em = int(normal(jawaban) in daftar_emas)
    hit1 = int(bool(prediksi) and prediksi[0] in daftar_emas)
    benar = len(set(prediksi) & daftar_emas)
    f1 = 0.0
    if benar:
        presisi = benar / len(set(prediksi))
        recall = benar / len(daftar_emas)
        f1 = 2 * presisi * recall / (presisi + recall)
    return em, round(f1, 3), hit1


def nilai_judge(baris):
    prompt = PROMPT_JUDGE.format(
        question=baris["pertanyaan"],
        gold_answers=baris["jawaban_emas"].replace("|", "; "),
        model_answer=baris["jawaban_model"],
    )
    r = panggil(
        [{"role": "user", "content": prompt}],
        JUDGE,
        f"judge:{baris['id']}:{baris['konfigurasi']}",
    )
    data = json.loads(r["jawaban"])
    if data["verdict"] not in ("benar", "salah"):
        raise ValueError(f"Vonis tidak dikenal: {data}")
    return data["verdict"], data["reason"]


def cek_manual(df):
    path = HASIL / "cek_manual.csv"
    kolom = ["no", "id", "konfigurasi", "pertanyaan", "jawaban_emas",
             "jawaban_model", "vonis_judge"]
    if not path.exists():
        lembar = df[df.konfigurasi.isin(UTAMA)][kolom].assign(vonis_manual="", catatan="")
        lembar.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"\nIsi kolom vonis_manual (benar/salah) di {path}")
        return
    # sep=None: Excel berbahasa Indonesia sering menyimpan CSV dengan titik koma
    lembar = pd.read_csv(path, sep=None, engine="python",
                         encoding="utf-8-sig", keep_default_na=False)
    sekarang = df.set_index(["id", "konfigurasi"]).jawaban_model
    basi = [r for r in lembar.itertuples()
            if str(r.jawaban_model) != str(sekarang[(r.id, r.konfigurasi)])]
    if basi:
        print(f"\nPERINGATAN: {len(basi)} jawaban di {path} sudah berubah. "
              "Hapus file itu, jalankan lagi, lalu periksa ulang.")
        return
    manual = lembar.vonis_manual.str.strip().str.lower()
    terisi = manual.isin(["benar", "salah"])
    if not terisi.any():
        print(f"\nvonis_manual di {path} belum diisi")
        return
    cocok = (manual[terisi] == lembar.vonis_judge[terisi]).sum()
    print(f"\nKesesuaian judge vs manual: {cocok}/{terisi.sum()} "
          f"({100 * cocok / terisi.sum():.0f}%)")


def main():
    soal = pd.read_csv(ROOT / "configs" / "questions.csv", keep_default_na=False)
    jawaban = pd.read_csv(HASIL / "jawaban.csv", keep_default_na=False)
    df = jawaban.merge(soal[["id", "tipe", "pertanyaan", "jawaban_emas"]], on="id")

    df[["EM", "F1", "Hit@1"]] = [
        skor(j, e) for j, e in zip(df.jawaban_model, df.jawaban_emas)
    ]

    # Judge: urutan diacak, nama konfigurasi tidak ikut dikirim
    df["vonis_judge"], df["alasan_judge"] = "", ""
    urutan = list(df.index[df.konfigurasi.isin(UTAMA)])
    random.Random(SEED).shuffle(urutan)
    for i in urutan:
        df.loc[i, ["vonis_judge", "alasan_judge"]] = nilai_judge(df.loc[i])

    df.to_csv(HASIL / "per_question.csv", index=False, encoding="utf-8")

    utama = df[df.konfigurasi.isin(UTAMA)]
    tabel1 = pd.DataFrame(
        [
            {
                "Konfigurasi": NAMA[k],
                "EM": g.EM.mean(),
                "Hit@1": g["Hit@1"].mean(),
                "Accuracy (judge)": (g.vonis_judge == "benar").mean(),
                "F1 rata-rata": round(g.F1.mean(), 3),
            }
            for k in UTAMA
            for g in [utama[utama.konfigurasi == k]]
        ]
    )

    token = utama.assign(total=utama.token_masuk + utama.token_keluar)
    token = token.pivot(index="no", columns="konfigurasi",
                        values=["token_masuk", "token_keluar", "total"])
    tabel2 = pd.DataFrame(
        {
            f"{judul} ({label})": token[(kolom, k)]
            for k, label in [("tanpa_rag", "tanpa"), ("graphrag_k3", "dengan")]
            for kolom, judul in [("token_masuk", "Masuk"),
                                 ("token_keluar", "Keluar"),
                                 ("total", "Total")]
        }
    )
    tabel2 = tabel2.astype(float)
    rata = tabel2.mean()
    tabel2.loc["Rata-rata"] = rata
    tabel2["Selisih (%)"] = (
        (tabel2["Total (dengan)"] - tabel2["Total (tanpa)"])
        / tabel2["Total (tanpa)"] * 100
    )
    tabel2 = tabel2.round(1)

    ablasi = (
        df[df.konfigurasi != "tanpa_rag"]
        .assign(total_token=lambda d: d.token_masuk + d.token_keluar)
        .groupby("konfigurasi")[["EM", "F1", "Hit@1", "jumlah_triple", "total_token"]]
        .mean()
        .round(3)
    )

    tabel1.to_csv(HASIL / "tabel1.csv", index=False)
    tabel2.to_csv(HASIL / "tabel2.csv", index_label="No")
    ablasi.to_csv(HASIL / "ablasi.csv")

    print("\nTabel 1\n" + tabel1.to_string(index=False))
    print("\nTabel 2\n" + tabel2.to_string())
    print("\nAblasi\n" + ablasi.to_string())
    cek_manual(df)


if __name__ == "__main__":
    main()
