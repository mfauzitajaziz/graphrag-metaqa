"""Langkah 5: pemeriksaan manual 20 vonis, satu per satu di terminal.

Jalankan:  python scripts/05_cek_manual.py
           python scripts/05_cek_manual.py --ulang   (mengulang dari awal)

Vonis judge dan nama konfigurasi disembunyikan sampai semua selesai dinilai.
"""
import argparse
import importlib
import random
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HASIL = ROOT / "results"
LEMBAR = HASIL / "cek_manual.csv"

evaluasi = importlib.import_module("04_evaluasi")  # normalisasi yang sama


def simpan(df):
    df.to_csv(LEMBAR, index=False, encoding="utf-8-sig")


def tampilkan(baris):
    emas = [x.strip() for x in baris.jawaban_emas.split("|")]
    model = [x.strip() for x in re.split(r"\||\n", baris.jawaban_model) if x.strip()]
    normal = evaluasi.normal
    kurang = [x for x in emas if normal(x) not in {normal(m) for m in model}]
    lebih = [x for x in model if normal(x) not in {normal(e) for e in emas}]

    print(f"Pertanyaan    : {baris.pertanyaan}")
    print(f"Jawaban emas  ({len(emas)}): {'; '.join(emas)}")
    print(f"Jawaban model ({len(model)}): {'; '.join(model)}")
    print(f"  Tidak disebut model : {'; '.join(kurang) or '-'}")
    print(f"  Di luar jawaban emas: {'; '.join(lebih) or '-'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ulang", action="store_true")
    ulang = parser.parse_args().ulang

    if not LEMBAR.exists():
        raise SystemExit("Jalankan scripts/04_evaluasi.py terlebih dahulu.")
    df = pd.read_csv(LEMBAR, sep=None, engine="python", encoding="utf-8-sig",
                     dtype=str, keep_default_na=False)
    if ulang:
        df["vonis_manual"], df["catatan"] = "", ""

    urutan = list(df.index)
    random.Random(7).shuffle(urutan)
    sisa = [i for i in urutan
            if df.at[i, "vonis_manual"].strip().lower() not in ("benar", "salah")]

    for hitung, i in enumerate(sisa, start=len(df) - len(sisa) + 1):
        print(f"\n===== {hitung}/{len(df)} =====")
        tampilkan(df.loc[i])
        pilihan = ""
        while pilihan not in ("b", "s", "q"):
            pilihan = input("Vonis Anda [b = benar, s = salah, q = keluar]: ")
            pilihan = pilihan.strip().lower()
        if pilihan == "q":
            print("Tersimpan. Jalankan lagi untuk melanjutkan.")
            return
        df.at[i, "vonis_manual"] = "benar" if pilihan == "b" else "salah"
        simpan(df)  # disimpan setiap kali, aman jika terhenti

    manual = df.vonis_manual.str.strip().str.lower()
    beda = df.index[manual != df.vonis_judge]
    cocok = len(df) - len(beda)
    print(f"\nKesesuaian judge vs manual: {cocok}/{len(df)} "
          f"({100 * cocok / len(df):.0f}%)")

    detail = pd.read_csv(HASIL / "per_question.csv", keep_default_na=False)
    detail = detail.set_index(["id", "konfigurasi"])
    for i in beda:
        baris = df.loc[i]
        print(f"\n----- Berbeda: soal {baris.no}, {baris.konfigurasi} -----")
        tampilkan(baris)
        alasan = detail.at[(baris.id, baris.konfigurasi), "alasan_judge"]
        print(f"Vonis Anda: {manual[i]} | Judge: {baris.vonis_judge} ({alasan})")
        if not df.at[i, "catatan"]:
            df.at[i, "catatan"] = input("Catatan (mengapa berbeda): ").strip()
            simpan(df)


if __name__ == "__main__":
    main()
