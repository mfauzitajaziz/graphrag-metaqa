"""Tampilan demo GraphRAG MetaQA (antarmuka web untuk demo langsung).

Jalankan dari folder repo:  streamlit run app/demo_app.py
Semua logika memakai kode repo apa adanya (retrieval, prompt, model, metrik).
Teks utama memakai bahasa sehari-hari; istilah teknis hanya muncul di tombol 📖.
"""
import importlib.util
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from groq import RateLimitError

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data import muat_graf  # noqa: E402
from src.llm import GENERATOR, panggil, pesan_generator  # noqa: E402
from src.retrieval import MAKS_TRIPLE, ambil_subgraf, ke_teks, pilih_relasi  # noqa: E402

# metrik EM/F1/Hit@1 diambil langsung dari scripts/04_evaluasi.py
_spec = importlib.util.spec_from_file_location("evaluasi", REPO / "scripts" / "04_evaluasi.py")
evaluasi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluasi)

BIRU, ORANYE, HIJAU, MERAH = "#2563C9", "#A85612", "#3E7B2E", "#B03A2E"
MAKS_GAMBAR = 40

# hubungan dalam kalimat sehari-hari: (label pendek, pola kalimat)
RELASI = {
    "directed_by": ("disutradarai oleh", "{s} disutradarai oleh {o}"),
    "written_by": ("ditulis oleh", "{s} ditulis oleh {o}"),
    "starred_actors": ("dibintangi", "{s} dibintangi {o}"),
    "release_year": ("tahun rilis", "{s} dirilis tahun {o}"),
    "has_genre": ("genre", "{s} bergenre {o}"),
    "in_language": ("bahasa", "{s} berbahasa {o}"),
    "has_imdb_rating": ("rating penonton", "{s} punya rating IMDb {o}"),
    "has_imdb_votes": ("popularitas", "{s} punya jumlah vote IMDb {o}"),
    "has_tags": ("topik", "{s} diberi topik {o}"),
}

# terjemahan, jenis soal (bahasa awam), dan cara menjawab untuk 10 soal uji
SOAL_AWAM = {
    1: ("Siapa saja pemain film Tension?", "Pertanyaan langsung",
        "Cukup satu fakta: lihat siapa yang membintangi film Tension."),
    2: ("Film apa saja yang dibintangi David O'Hara?", "Pertanyaan langsung",
        "Cukup satu fakta: cari film yang dibintangi David O'Hara."),
    3: ("Film Our Day Will Come termasuk genre apa?", "Pertanyaan langsung",
        "Cukup satu fakta: lihat genre film Our Day Will Come."),
    4: ("Siapa yang pernah menulis film bersama James Sallis?", "Pertanyaan bersambung (2 langkah)",
        "Langkah 1: cari film yang ditulis James Sallis. Langkah 2: lihat siapa penulis lain film itu."),
    5: ("Kapan film-film garapan sutradara Leontine Sagan dirilis?", "Pertanyaan bersambung (2 langkah)",
        "Langkah 1: cari film yang disutradarai Leontine Sagan. Langkah 2: lihat tahun rilisnya."),
    6: ("Siapa saja yang bermain di film-film tulisan Paddy Chayefsky?", "Pertanyaan bersambung (2 langkah)",
        "Langkah 1: cari film yang ditulis Paddy Chayefsky. Langkah 2: lihat siapa pemainnya."),
    7: ("Siapa sutradara film-film yang penulisnya juga menulis You Ain't Seen Nothin' Yet?",
        "Pertanyaan bersambung (3 langkah)",
        "Langkah 1: cari penulis You Ain't Seen Nothin' Yet. Langkah 2: cari film lain yang mereka tulis. "
        "Langkah 3: lihat sutradara film-film itu."),
    8: ("Film-film yang punya pemain sama dengan Equinox bergenre apa saja?",
        "Pertanyaan bersambung (3 langkah)",
        "Langkah 1: cari pemain Equinox. Langkah 2: cari film lain yang mereka bintangi. "
        "Langkah 3: lihat genre film-film itu."),
    9: ("Kapan saja film-film garapan sutradara Mark Waters dirilis?", "Pertanyaan dengan banyak jawaban",
        "Langkah 1: cari semua film Mark Waters. Langkah 2: kumpulkan semua tahun rilisnya."),
    10: ("Film apa saja yang penulis skenarionya sama dengan film Ordinary People?",
         "Pertanyaan dengan syarat “sama dengan”",
         "Langkah 1: cari penulis Ordinary People. Langkah 2: cari film lain yang ditulis orang yang sama."),
}

CONTOH_SENDIRI = [
    "who directed the films written by James Sallis",
    "what genre is Drive",
    "which actors starred in films directed by Nicolas Winding Refn",
    "when was Kismet released",
]

ISTILAH = {
    "ai": ("AI / LLM", """
**LLM (Large Language Model)** adalah jenis AI yang dilatih dari teks sangat banyak sehingga bisa
menjawab pertanyaan dalam bahasa manusia, seperti ChatGPT.

Di proyek ini dipakai model **Qwen 3.8 27B** lewat layanan **Groq**. Model ini tidak tersambung ke internet;
ia hanya “mengingat” apa yang pernah dipelajarinya, jadi bisa salah atau mengarang (disebut **halusinasi**).
"""),
    "rag": ("RAG & GraphRAG", """
**RAG (Retrieval-Augmented Generation)** = sebelum AI menjawab, sistem lebih dulu **mencari (retrieval)**
informasi yang relevan, lalu informasi itu **ditempelkan** ke pertanyaan. AI menjawab dengan melihat
informasi itu, seperti ujian *open book*.

**GraphRAG** = RAG yang mencari informasinya dari sebuah **knowledge graph** (peta hubungan), bukan dari
dokumen teks biasa. Inilah metode yang diuji di proyek ini.

**Tanpa RAG** = AI hanya diberi pertanyaan, seperti ujian *closed book*. Ini dipakai sebagai pembanding.
"""),
    "kg": ("Knowledge graph", """
**Knowledge graph** = kumpulan fakta yang disusun sebagai jaringan: setiap **titik (node)** adalah film,
orang, tahun, genre, dll., dan setiap **garis (edge)** adalah hubungan di antaranya.

Graf di proyek ini berasal dari dataset **MetaQA** (berkas `kb.txt`): sekitar **43 ribu titik** dan
**134 ribu fakta** film, dengan 9 jenis hubungan (sutradara, penulis, pemain, tahun rilis, genre, bahasa,
rating, jumlah vote, topik).
"""),
    "triple": ("Fakta (triple)", """
Setiap fakta di graf disimpan dalam bentuk **triple**: *subjek – relasi – objek*.

Contoh: `Drive | written_by | James Sallis` artinya “Drive ditulis oleh James Sallis”.

Kumpulan triple yang diambil untuk satu pertanyaan disebut **subgraf**. Subgraf inilah yang dikirim
ke AI sebagai “catatan”. Maksimal 300 triple dikirim supaya pesan tidak terlalu panjang.
"""),
    "entitas": ("Entitas awal", """
**Entitas** = nama benda yang dibicarakan, di sini nama film atau orang.

**Entitas awal** adalah nama yang disebut di pertanyaan dan menjadi **titik mulai** pencarian di graf.
Di dataset MetaQA, entitas ini sudah ditandai untuk setiap soal.
"""),
    "hop": ("Hop / langkah (k)", """
**Hop** = satu langkah berpindah dari satu titik ke titik lain di graf lewat satu hubungan.

- Soal **1 hop**: jawabannya cukup 1 fakta.
- Soal **2 atau 3 hop (multi-hop)**: jawabannya harus menyambung 2–3 fakta.

**k** = berapa langkah sistem menelusuri graf dari entitas awal. Laporan memakai **k = 3**, karena
pada uji coba di data dev nilai ini menemukan semua jawaban. Bisa diubah di *Pengaturan lanjutan*.
"""),
    "relasi": ("Pemilihan relasi", """
Sistem tidak mengambil semua hubungan, hanya yang **relevan** dengan pertanyaan. Caranya dengan
**aturan kata kunci**: misalnya kata *wrote / writer / screenplay* → relasi `written_by`,
kata *direct* → `directed_by`, kata *actor / star* → `starred_actors`.

Ini membuat catatan yang dikirim ke AI lebih pendek dan lebih fokus.
"""),
    "kunci": ("Kunci jawaban (gold answer)", """
**Gold answer** = jawaban benar yang sudah disediakan dataset MetaQA untuk setiap soal.

AI **tidak pernah melihat** kunci ini. Kunci hanya dipakai setelahnya untuk menilai apakah jawaban
AI benar atau salah.
"""),
    "dataset": ("Dataset MetaQA & 10 soal uji", """
**MetaQA** adalah dataset tanya-jawab film yang umum dipakai dalam penelitian. Isinya:
1. **knowledge graph** film (`kb.txt`), dan
2. puluhan ribu **soal + kunci jawaban**, dikelompokkan menjadi soal 1, 2, dan 3 hop.

Sesuai protokol tugas, dipilih **10 soal uji** secara acak (seed 42): 3 soal 1 hop, 3 soal 2 hop,
1 soal 3 hop, 1 soal perbandingan, 1 soal daftar, 1 soal dengan syarat. Karena MetaQA tidak punya
soal perbandingan dan soal bersyarat, keduanya diganti soal yang paling mirip (dijelaskan di laporan).
"""),
    "token": ("Token (unit teks)", """
**Token** = potongan kecil teks yang dibaca dan ditulis AI (kira-kira ¾ kata bahasa Inggris).

- **Token masuk**: panjang pesan yang dikirim ke AI (pertanyaan + catatan).
- **Token keluar**: panjang jawaban AI.

Layanan AI menagih biaya **per token** dan makin banyak token makin lambat. Karena itu proyek ini
juga mengukur berapa banyak token tambahan yang dibutuhkan GraphRAG.
"""),
    "nilai": ("Cara menilai (Hit@1, EM, F1, juri AI)", """
- **Hit@1**: nama **pertama** yang disebut AI termasuk kunci jawaban. Inilah yang dipakai untuk label
  ✓ Benar / ✗ Salah di halaman ini.
- **EM (Exact Match)**: seluruh jawaban **persis sama** dengan salah satu kunci (setelah huruf kecil,
  tanda baca, dan kata *a/an/the* dibuang).
- **F1**: seberapa banyak isi jawaban yang cocok dengan kunci (0–1). Berguna kalau kuncinya berisi
  banyak nama: menyebut sebagian saja tetap dapat nilai sebagian.
- **Accuracy (juri AI)**: di laporan, jawaban juga dinilai oleh AI lain (**LLM-as-a-judge**,
  model gpt-oss-120b) yang memutuskan benar/salah berdasarkan makna. Juri ini tidak dipanggil di demo.
"""),
    "pengaturan": ("Temperature & seed", """
**Temperature 0** membuat AI selalu memilih jawaban yang paling mungkin, sehingga hasilnya stabil
kalau diulang. **Seed 42** adalah angka acak tetap supaya pemilihan soal dan hasilnya bisa diulang
orang lain.
"""),
}


def tombol_istilah(*kunci):
    """Deretan tombol 📖; isinya baru muncul saat diklik."""
    kolom = st.columns(len(kunci) + max(0, 4 - len(kunci)))
    for kol, k in zip(kolom, kunci):
        judul, isi = ISTILAH[k]
        with kol.popover(f"📖 {judul}", width="stretch"):
            st.markdown(isi)


st.set_page_config(page_title="Demo: AI dengan catatan fakta", page_icon="🎬", layout="wide")
st.markdown(
    f"""<style>
    .block-container {{padding-top:2rem;max-width:1200px}}
    .langkah div, .soal, .kartu, .analogi {{color:#14213D}}
    .soal b, .kartu b, .analogi b, .langkah b {{color:#14213D}}
    .langkah {{display:flex;gap:12px;margin:6px 0 10px 0}}
    .langkah div {{flex:1;background:#F7F6F2;border-radius:10px;padding:12px 14px;font-size:.95rem}}
    .langkah b {{display:block;font-size:1.05rem;margin-bottom:2px}}
    .judul-langkah {{font-size:1.35rem;font-weight:700;margin:30px 0 4px 0}}
    .nomor {{display:inline-block;width:30px;height:30px;border-radius:50%;background:#14213D;color:white;
             text-align:center;line-height:30px;margin-right:8px;font-size:1rem}}
    .soal {{background:#FDFDFB;border:1px solid #e3e1da;border-radius:10px;padding:16px 18px}}
    .soal .q {{font-size:1.4rem;font-weight:600;margin:2px 0 2px 0}}
    .soal .asli {{color:#666;font-style:italic;margin-bottom:10px}}
    .kecil {{color:#666;font-size:.88rem}}
    .kartu {{border-radius:10px;padding:16px 18px;background:#FDFDFB;border:1px solid #e3e1da;min-height:230px}}
    .kartu h4 {{margin:0}}
    .jawab {{font-size:1.4rem;font-weight:600;margin:10px 0 8px 0}}
    .vonis {{display:inline-block;padding:4px 14px;border-radius:999px;font-weight:700;color:white;font-size:1rem}}
    .simpulan {{border-radius:10px;padding:16px 20px;font-size:1.12rem;margin-top:18px;
                background:#14213D;color:white;line-height:1.5}}
    .analogi {{background:#FFF7EC;border-left:5px solid {ORANYE};border-radius:6px;padding:12px 16px;margin:6px 0 10px 0}}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Menyiapkan peta fakta film (sekitar 10 detik, hanya sekali) ...")
def graf():
    return muat_graf()


@st.cache_resource(show_spinner=False)
def daftar_simpul():
    return sorted(graf().nodes, key=len, reverse=True)


@st.cache_data
def soal():
    return pd.read_csv(REPO / "configs" / "questions.csv", keep_default_na=False)


@st.cache_data
def ringkasan_laporan():
    t1 = pd.read_csv(REPO / "results" / "tabel1.csv")
    t2 = pd.read_csv(REPO / "results" / "tabel2.csv")
    return t1, t2


def tebak_entitas(pertanyaan):
    """Nama terpanjang dari graf yang muncul utuh di pertanyaan."""
    teks = f" {pertanyaan.lower()} "
    for n in daftar_simpul():
        if len(n) > 2 and f" {n.lower()} " in teks:
            return n
    return ""


def kalimat_fakta(s, r, o):
    return RELASI.get(r, (r, "{s} " + r + " {o}"))[1].format(s=s, o=o)


def judul_langkah(nomor, teks):
    st.markdown(f'<div class="judul-langkah"><span class="nomor">{nomor}</span>{teks}</div>',
                unsafe_allow_html=True)


def angka(x, d=1):
    return f"{x:,.{d}f}".replace(",", "#").replace(".", ",").replace("#", ".")


def gambar_graf(triple, entitas, emas):
    emas = {e.strip() for e in emas.split("|") if e.strip()}
    simpul = {x for s, _, o in triple for x in (s, o)}
    aman = lambda t: t.replace('"', "'")  # noqa: E731
    baris = ['digraph G {', 'rankdir=LR; bgcolor="transparent";',
             'node [shape=box, style="rounded,filled", fillcolor="#F7F6F2", '
             'color="#9aa3b5", fontname="Helvetica", fontsize=11];',
             'edge [color="#9aa3b5", fontname="Helvetica", fontsize=9, fontcolor="#555"];']
    for n in simpul:
        if n == entitas:
            baris.append(f'"{aman(n)}" [fillcolor="{BIRU}", fontcolor="white", color="{BIRU}"];')
        elif n in emas:
            baris.append(f'"{aman(n)}" [fillcolor="#DCEBD5", color="{HIJAU}"];')
    for s, r, o in triple:
        baris.append(f'"{aman(s)}" -> "{aman(o)}" [label="{RELASI.get(r, (r,))[0]}"];')
    baris.append("}")
    return "\n".join(baris)


def panggil_aman(pesan, coba=4):
    """Akun Groq gratis membatasi token keluaran per menit; tunggu lalu ulangi."""
    for i in range(coba):
        try:
            return panggil(pesan, GENERATOR, "demo", pakai_cache=False)
        except RateLimitError:
            if i == coba - 1:
                raise
            info = st.info(f"Layanan AI sedang membatasi jumlah permintaan per menit. Menunggu 20 detik "
                           f"lalu mencoba lagi ({i + 1}/{coba - 1}) ...")
            time.sleep(20)
            info.empty()


def kartu_jawaban(judul, sub, warna, r, emas):
    total = r["token_masuk"] + r["token_keluar"]
    skor = evaluasi.skor(r["jawaban"], emas) if emas else None
    benar = bool(skor[2]) if skor else None
    teks = f'<div class="kartu" style="border-top:6px solid {warna}">'
    teks += f'<h4 style="color:{warna}">{judul}</h4><div class="kecil">{sub}</div>'
    teks += f'<div class="jawab">{(r["jawaban"] or "(kosong)").replace("|", ", ")}</div>'
    if benar is not None:
        teks += (f'<span class="vonis" style="background:{HIJAU if benar else MERAH}">'
                 f'{"✓ Benar" if benar else "✗ Salah"}</span>')
    teks += (f'<div class="kecil" style="margin-top:10px">Panjang teks yang diproses AI: '
             f'<b>{total}</b> unit (pesan {r["token_masuk"]} + jawaban {r["token_keluar"]})</div>')
    teks += "</div>"
    st.markdown(teks, unsafe_allow_html=True)
    return total, benar, skor


# ======================= pembuka =======================
st.title("🎬 Apakah AI menjawab lebih tepat jika diberi catatan fakta?")
st.markdown(
    """<div class="analogi"><b>Bayangkan dua murid mengerjakan soal tentang film.</b><br>
    Murid pertama harus menjawab <b>dari ingatannya saja</b>. Murid kedua boleh <b>membuka catatan</b>
    yang berisi fakta-fakta yang berhubungan dengan soal itu. Halaman ini melakukan hal yang sama pada
    sebuah AI penjawab pertanyaan, lalu membandingkan jawabannya dengan kunci jawaban.</div>""",
    unsafe_allow_html=True,
)
st.markdown(
    """<div class="langkah">
    <div><b>① Pilih pertanyaan</b>Soal tentang film yang sudah punya kunci jawaban.</div>
    <div><b>② Cari catatan fakta</b>Sistem membuka “peta” berisi ribuan fakta film dan mengambil
    yang berhubungan dengan soal.</div>
    <div><b>③ Bandingkan jawaban</b>AI ditanya dua kali: tanpa catatan, lalu dengan catatan.
    Mana yang benar, dan berapa “biaya”-nya?</div>
    </div>""",
    unsafe_allow_html=True,
)
st.caption("Klik tombol 📖 untuk melihat nama istilah teknisnya.")
tombol_istilah("ai", "rag", "kg", "dataset")

with st.sidebar:
    st.header("Pengaturan")
    mode = st.radio("Jenis pertanyaan", ["10 soal uji (ada kunci jawaban)", "Tulis pertanyaan sendiri"])
    with st.expander("Pengaturan lanjutan"):
        k = st.select_slider("Seberapa jauh catatan dicari (langkah)", options=[1, 2, 3], value=3,
                             help="1 = hanya fakta yang langsung berhubungan dengan nama di soal. "
                                  "3 = ikut menelusuri sampai 3 sambungan. Laporan memakai 3.")
        st.caption(f"AI: {GENERATOR['model']} · temperature {GENERATOR['temperature']} · "
                   f"seed {GENERATOR['seed']} · maks. {MAKS_TRIPLE} fakta per soal")
        with st.popover("📖 Istilah di pengaturan", width="stretch"):
            st.markdown(ISTILAH["hop"][1])
            st.markdown(ISTILAH["pengaturan"][1])

    st.divider()
    st.subheader("Hasil lengkap di laporan")
    t1, t2 = ringkasan_laporan()
    tanpa, dengan = t1.iloc[0], t1.iloc[1]
    st.markdown(
        f"Dari 10 soal uji, dinilai oleh juri AI:\n\n"
        f"- AI dari ingatan: **{round(tanpa['Accuracy (judge)'] * 10)} dari 10** benar\n"
        f"- AI dengan catatan: **{round(dengan['Accuracy (judge)'] * 10)} dari 10** benar\n\n"
        f"Rata-rata panjang teks yang diproses AI naik dari **{angka(t2['Total (tanpa)'].mean())}** "
        f"menjadi **{angka(t2['Total (dengan)'].mean())}** unit per soal."
    )
    with st.popover("📖 Istilah di hasil", width="stretch"):
        st.markdown(ISTILAH["nilai"][1])
        st.markdown(ISTILAH["token"][1])

G = graf()

# ======================= langkah 1 =======================
judul_langkah(1, "Pilih pertanyaan")
if mode.startswith("10"):
    df = soal()
    pilihan = st.selectbox(
        "Pilih salah satu dari 10 soal uji",
        df.no.tolist(),
        index=3,
        format_func=lambda n: f"Soal {n} · {SOAL_AWAM[n][1]} · {SOAL_AWAM[n][0]}",
    )
    q = df[df.no == pilihan].iloc[0]
    pertanyaan, entitas, emas = q.pertanyaan, q.entitas, q.jawaban_emas
    terjemah, jenis, cara = SOAL_AWAM[pilihan]
else:
    st.caption("Tulis pertanyaan dalam bahasa Inggris tentang film. Yang bisa ditanyakan: sutradara, "
               "penulis, pemain, tahun rilis, genre, bahasa, rating, popularitas, atau topik film.")
    contoh = st.selectbox("Atau pakai contoh:", ["—"] + CONTOH_SENDIRI)
    pertanyaan = st.text_input("Pertanyaan", contoh if contoh != "—" else CONTOH_SENDIRI[0])
    entitas = st.text_input("Nama film/orang tempat pencarian dimulai", tebak_entitas(pertanyaan),
                            key=f"ent-{pertanyaan}",
                            help="Diisi otomatis dari nama yang dikenali di pertanyaan. "
                                 "Harus sama persis dengan nama di peta fakta.")
    emas, terjemah, jenis = "", "", "Pertanyaan sendiri"
    cara = "Tidak ada kunci jawaban, jadi benar/salah tidak bisa dinilai otomatis."
    if entitas and entitas not in G:
        st.warning(f"“{entitas}” tidak ada di peta fakta. Periksa ejaan dan huruf besar/kecil.")
    elif not entitas:
        st.warning("Tidak ada nama film/orang dari peta fakta yang dikenali di pertanyaan.")

st.markdown(
    f"""<div class="soal"><div class="kecil">{jenis}</div>
    <div class="q">{terjemah or pertanyaan}</div>
    <div class="asli">{'Teks asli yang dikirim ke AI: “' + pertanyaan + '”' if terjemah else ''}</div>
    <div>🔎 <b>Cara menjawabnya:</b> {cara}</div>
    <div style="margin-top:4px">📍 Pencarian dimulai dari: <b>{entitas or '—'}</b></div>
    <div style="margin-top:4px">🔑 Kunci jawaban: <b>{emas.replace('|', ', ') if emas else '—'}</b>
    <span class="kecil">&nbsp;(AI tidak melihat kunci ini)</span></div></div>""",
    unsafe_allow_html=True,
)
tombol_istilah("hop", "entitas", "kunci")
st.write("")
jalan = st.button("▶ Tanyakan ke AI dengan dua cara", type="primary", width="stretch",
                  disabled=not entitas or entitas not in G)

if jalan:
    relasi = pilih_relasi(pertanyaan, entitas)
    triple = ambil_subgraf(G, entitas, relasi, k)
    try:
        with st.spinner("Bertanya ke AI tanpa catatan ..."):
            r_tanpa = panggil_aman(pesan_generator(pertanyaan, None))
        with st.spinner("Bertanya ke AI dengan catatan fakta ..."):
            r_graf = panggil_aman(pesan_generator(pertanyaan, ke_teks(triple)))
    except RateLimitError:
        st.error("Layanan AI masih membatasi permintaan. Tunggu sekitar 1 menit, lalu klik tombol lagi.")
        st.stop()
    st.session_state.hasil = dict(pertanyaan=pertanyaan, entitas=entitas, emas=emas, k=k,
                                  relasi=relasi, triple=triple, r_tanpa=r_tanpa, r_graf=r_graf)

h = st.session_state.get("hasil")
if not (h and h["pertanyaan"] == pertanyaan and h["entitas"] == entitas):
    st.info("Klik tombol biru di atas untuk melihat langkah ② dan ③.")
    st.stop()

# ======================= langkah 2 =======================
judul_langkah(2, "Cari catatan fakta di peta film")
jenis_hub = ", ".join(f"<b>{RELASI[r][0]}</b>" for r in sorted(h["relasi"]))
st.markdown(
    f"Sistem punya “peta” berisi ribuan fakta film yang saling terhubung. Dari kata-kata di pertanyaan, "
    f"sistem menebak bahwa yang ditanyakan berkaitan dengan {jenis_hub}. Lalu sistem mulai dari "
    f"<b>{h['entitas']}</b> dan mengikuti sambungan di peta sampai {h['k']} langkah. "
    f"Hasilnya <b>{len(h['triple'])} fakta</b> yang dijadikan catatan untuk AI.",
    unsafe_allow_html=True,
)
if h["triple"]:
    st.graphviz_chart(gambar_graf(h["triple"][:MAKS_GAMBAR], h["entitas"], h["emas"]), width="stretch")
    ket = "Cara membaca: setiap kotak adalah film/orang/nilai, setiap panah adalah hubungan. 🟦 biru = titik mulai"
    if h["emas"]:
        ket += " · 🟩 hijau = kunci jawaban"
    if len(h["triple"]) > MAKS_GAMBAR:
        ket += f" · gambar hanya memuat {MAKS_GAMBAR} fakta pertama"
    st.caption(ket)
    with st.expander(f"Baca catatan lengkapnya ({len(h['triple'])} fakta) dalam kalimat biasa"):
        st.markdown("\n".join(f"{i}. {kalimat_fakta(*t)}" for i, t in enumerate(h["triple"], 1)))
        st.caption("AI menerima catatan ini dalam format ringkas “subjek | hubungan | objek”, "
                   "ditempel sebelum pertanyaan.")
else:
    st.warning("Tidak ada fakta yang ditemukan, jadi AI tidak mendapat catatan apa pun.")
tombol_istilah("kg", "triple", "relasi", "rag")

# ======================= langkah 3 =======================
judul_langkah(3, "Bandingkan jawaban AI")
st.markdown("AI yang sama diberi pertanyaan yang sama dua kali. Bedanya hanya ada atau tidaknya catatan fakta.")
kiri, kanan = st.columns(2)
with kiri:
    t1, b1, s1 = kartu_jawaban("Cara 1 · AI menjawab dari ingatan",
                               "AI hanya menerima pertanyaan. Ia harus mengingat sendiri jawabannya.",
                               ORANYE, h["r_tanpa"], h["emas"])
with kanan:
    t2, b2, s2 = kartu_jawaban("Cara 2 · AI diberi catatan fakta dulu",
                               f"AI menerima pertanyaan + {len(h['triple'])} fakta dari peta film.",
                               BIRU, h["r_graf"], h["emas"])
st.write("")
kol = st.columns(4)
with kol[0].popover("📖 Nama resmi kedua cara", width="stretch"):
    st.markdown(ISTILAH["rag"][1])
with kol[1].popover("📖 Bagaimana benar/salah dinilai", width="stretch"):
    st.markdown(ISTILAH["nilai"][1])
    if s1 and s2:
        st.markdown("**Nilai untuk soal ini:**")
        st.dataframe(pd.DataFrame({"Cara": ["Dari ingatan", "Dengan catatan"],
                                   "Hit@1": [s1[2], s2[2]], "EM": [s1[0], s2[0]], "F1": [s1[1], s2[1]]}),
                     hide_index=True)
with kol[2].popover("📖 Apa itu “unit teks”", width="stretch"):
    st.markdown(ISTILAH["token"][1])

if t1:
    lipat = angka(t2 / t1)
    biaya = (f"Tetapi karena catatannya ikut dikirim, teks yang diproses AI menjadi {lipat}× lebih panjang "
             f"({t2} unit dibanding {t1} unit), sehingga lebih mahal dan lebih lambat.")
    if b1 is None:
        kalimat = "Pertanyaan ini tidak punya kunci jawaban, jadi tidak dinilai benar/salah. " + biaya
    elif b2 and not b1:
        kalimat = ("✅ Dengan catatan fakta, AI menjawab <b>benar</b>. Dari ingatannya saja, AI menjawab "
                   "<b>salah</b>. " + biaya)
    elif b1 and b2:
        kalimat = "Untuk soal ini kedua cara sama-sama benar. " + biaya
    elif b1 and not b2:
        kalimat = "Untuk soal ini justru AI yang menjawab dari ingatan yang benar. " + biaya
    else:
        kalimat = "Untuk soal ini kedua cara sama-sama salah. " + biaya
    st.markdown(f'<div class="simpulan"><b>Kesimpulan:</b> {kalimat}</div>', unsafe_allow_html=True)
st.caption("Setiap klik langsung bertanya ke AI dan tidak mengubah hasil yang tersimpan di laporan.")
