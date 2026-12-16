"""Setelan model, prompt, dan pemanggilan Groq (dengan log dan cache)."""
import hashlib
import json
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "results" / "log_panggilan.jsonl"

GENERATOR = {
    "model": "qwen/qwen3.8-27b",
    "temperature": 0,
    "reasoning_effort": "none",
    "max_completion_tokens": 1024,
    "seed": 42,
}
JUDGE = {
    "model": "openai/gpt-oss-120b",
    "temperature": 0,
    "reasoning_effort": "low",
    "max_completion_tokens": 1024,
    "seed": 42,
    "response_format": {"type": "json_object"},
}

# Instruksi sistem sama persis untuk semua konfigurasi
SISTEM = (
    "You answer questions about movies. Reply with the answer only: "
    "entity names separated by |, with no explanation. "
    "If facts are provided (subject | relation | object), answer from them. "
    "Always give your best answer, even if you are not sure."
)

PROMPT_JUDGE = """Anda adalah penilai. Nilai apakah JAWABAN MODEL setara maknanya dengan JAWABAN EMAS untuk PERTANYAAN.
Aturan: sinonim, singkatan, urutan daftar, dan perbedaan format penulisan dianggap benar. Jika JAWABAN EMAS berisi beberapa entitas (dipisahkan tanda ;), JAWABAN MODEL harus memuat semuanya. Jawaban yang kurang, salah, atau menambah fakta yang bertentangan dianggap salah. Jangan menilai gaya bahasa.
Keluaran hanya JSON: {{"verdict": "benar" | "salah", "reason": "satu kalimat"}}
PERTANYAAN: {question}
JAWABAN EMAS: {gold_answers}
JAWABAN MODEL: {model_answer}"""


def pesan_generator(pertanyaan, konteks=None):
    isi = f"Question: {pertanyaan}"
    if konteks is not None:
        isi = f"Facts:\n{konteks}\n\n{isi}"
    return [{"role": "system", "content": SISTEM}, {"role": "user", "content": isi}]


def _baca_cache():
    if not LOG.exists():
        return {}
    with LOG.open(encoding="utf-8") as f:
        return {c["kunci"]: c for c in map(json.loads, f)}


def panggil(pesan, setelan, label, pakai_cache=True):
    """Panggilan yang sama persis tidak diulang, supaya kuota tidak terbuang.

    pakai_cache=False (untuk demo): selalu memanggil API dan tidak menulis log.
    """
    mentah = json.dumps([pesan, setelan], sort_keys=True, ensure_ascii=False)
    kunci = hashlib.sha256(mentah.encode()).hexdigest()
    if pakai_cache:
        cache = _baca_cache()
        if kunci in cache:
            return cache[kunci]

    load_dotenv(ROOT / ".env")
    klien = Groq(max_retries=10)  # otomatis menunggu jika kena batas per menit
    respons = klien.chat.completions.create(messages=pesan, **setelan)
    pilihan = respons.choices[0]
    catatan = {
        "kunci": kunci,
        "label": label,
        "setelan": setelan,
        "pesan": pesan,
        "jawaban": (pilihan.message.content or "").strip(),
        "finish_reason": pilihan.finish_reason,
        "system_fingerprint": respons.system_fingerprint,
        "token_masuk": respons.usage.prompt_tokens,
        "token_keluar": respons.usage.completion_tokens,
        "waktu": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if pakai_cache:
        LOG.parent.mkdir(exist_ok=True)
        with LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(catatan, ensure_ascii=False) + "\n")
    return catatan
