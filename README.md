# GraphRAG untuk Multi-hop QA pada MetaQA

Sistem tanya-jawab berbasis Graph Retrieval-Augmented Generation (GraphRAG) pada
dataset MetaQA, dibandingkan dengan LLM yang sama tanpa RAG pada 10 pertanyaan uji.

## Alur

```mermaid
flowchart TD
    A[kb.txt: triple MetaQA] --> B[Graf NetworkX]
    Q[Pertanyaan + entitas] --> R[Pemilihan relasi lewat kata kunci]
    B --> C[Ekspansi k-hop dua arah]
    R --> C
    C --> D[Pangkas maks. 300 triple, ubah ke teks]
    D --> E[LLM: GraphRAG]
    Q --> F[LLM: tanpa RAG]
    E --> G[EM, F1, Hit@1, token, LLM judge, cek manual]
    F --> G
```

| Komponen | Setelan |
|---|---|
| Generator | `qwen/qwen3.8-27b` (Groq), temperature 0, reasoning_effort none, max 1024 token, seed 42 |
| Judge | `openai/gpt-oss-120b` (Groq), temperature 0, reasoning_effort low, keluaran JSON |
| Retrieval | k = 3, maks. 300 triple (dipilih dari data dev) |

## Instalasi

Diuji dengan Python 3.12.10 di Windows.

```powershell
git clone https://github.com/mfauzitajaziz/graphrag-metaqa.git
cd graphrag-metaqa
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Jika PowerShell menolak `Activate.ps1` (*running scripts is disabled*), lewati
aktivasi dan panggil Python di `.venv` langsung:
`.venv\Scripts\python.exe -m pip install -r requirements.txt`.

Buat file `.env` berisi API key dari https://console.groq.com (jangan di-commit):

```
GROQ_API_KEY=isi_key_anda
```

## Data

Dataset tidak disertakan. Unduh MetaQA (versi teks `vanilla`) dari
https://github.com/yuyuz/MetaQA, lalu susun seperti ini:

```
data/
├── kb.txt
├── 1-hop/  qa_dev.txt, qa_test.txt
├── 2-hop/  qa_dev.txt, qa_test.txt
└── 3-hop/  qa_dev.txt, qa_test.txt
```

## Demo cepat (Windows)

Setelah tiga langkah di atas selesai (instalasi, `.env`, dan folder `data/`),
klik dua kali **`jalankan_demo.bat`** di folder repo. Browser akan membuka
http://localhost:8501. Biarkan jendela hitamnya tetap terbuka selama demo.

Di halaman itu: pilih salah satu dari 10 soal uji, klik **Tanyakan ke AI dengan
dua cara**, lalu lihat (1) fakta yang diambil dari graf beserta gambarnya dan
(2) jawaban tanpa RAG dan GraphRAG berdampingan, lengkap dengan benar/salah dan
jumlah token. Istilah teknis dijelaskan lewat tombol 📖. Aplikasi ini
(`app/demo_app.py`) memakai kode `src/` yang sama dengan `scripts/demo.py`,
tidak memakai cache, dan tidak mengubah isi `results/`.

Jika file `.bat` menampilkan pesan `[!]`, berarti salah satu langkah di atas
belum dilakukan. Akun Groq gratis membatasi token per menit; beri jeda beberapa
detik antarklik (aplikasi otomatis menunggu lalu mencoba lagi).

## Menjalankan

Graf (indeks) dibangun di memori setiap kali skrip dijalankan, tanpa token LLM.

| Perintah | Fungsi |
|---|---|
| `python scripts/01_siapkan.py` | Statistik graf dan pemilihan 10 pertanyaan (seed 42) |
| `python scripts/02_uji_retrieval.py --maks 300` | Recall retrieval pada data dev |
| `python scripts/03_jalankan.py` | Jawaban tanpa RAG dan GraphRAG (k = 1, 2, 3) |
| `python scripts/04_evaluasi.py` | Metrik, judge, Tabel 1, Tabel 2, ablasi |
| `python scripts/05_cek_manual.py` | Pemeriksaan manual 20 vonis |
| `python scripts/06_analisis_galat.py` | Pisahkan kesalahan retrieval dan generasi |
| `python scripts/07_token_judge.py` | Total token judge |
| `python scripts/demo.py --no 4` | Demo langsung satu pertanyaan |
| `streamlit run app/demo_app.py` | Demo yang sama lewat antarmuka web (pilih soal, lihat subgraf, bandingkan jawaban dan token) |

Panggilan LLM disimpan di `results/log_panggilan.jsonl` dan dipakai ulang jika
permintaannya sama persis. Hapus file itu untuk memanggil API dari awal.
Hasilnya bisa sedikit berbeda karena penyedia tidak menjamin determinisme.

## Hasil (10 pertanyaan uji)

| Konfigurasi | EM | F1 | Hit@1 | Accuracy (judge) | Rata-rata token |
|---|---|---|---|---|---|
| Tanpa RAG | 0,20 | 0,16 | 0,20 | 0,10 | 100,0 |
| GraphRAG (k = 3) | 0,50 | 0,96 | 1,00 | 0,80 | 849,6 |

| Ablasi | EM | F1 | Hit@1 | Rata-rata token |
|---|---|---|---|---|
| k = 1 | 0,40 | 0,39 | 0,50 | 136,5 |
| k = 2 | 0,60 | 0,89 | 1,00 | 285,3 |
| k = 3 | 0,50 | 0,96 | 1,00 | 849,6 |

Vonis judge sesuai dengan pemeriksaan manual pada 20 dari 20 kasus.

Rincian per pertanyaan ada di `results/per_question.csv`. Daftar ID 10 pertanyaan
dan seed ada di `configs/questions.csv`. Prompt ada di `src/llm.py`.

## Keterbatasan

- Hanya 10 pertanyaan, sehingga hasil bersifat indikatif.
- Entitas awal diambil dari penanda pada dataset (tanpa entity linking).
- Aturan kata kunci khusus MetaQA dan ditulis setelah pertanyaan uji diketahui.
- Instruksi sistem diubah setelah uji pertama, karena opsi jawaban "unknown"
  membuat pembanding tanpa RAG tidak adil.

## Video demo

https://youtu.be/lUHYeSGxil8 (rekaman Zoom, dipercepat 1,3×; demo dijalankan langsung dari kode di repositori)

## Penggunaan AI

Claude (Anthropic) digunakan untuk membantu penulisan kode, perancangan prompt,
dan penyusunan dokumentasi.

## Lisensi

Kode: MIT (lihat `LICENSE`). Dataset MetaQA mengikuti lisensi dari pembuatnya.
