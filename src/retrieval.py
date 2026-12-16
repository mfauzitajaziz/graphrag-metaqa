"""Retrieval berbasis graf: pilih relasi, ekspansi k-hop, pangkas, serialisasi."""
import re

# Kata kunci di pertanyaan -> relasi yang boleh ditelusuri
POLA_RELASI = {
    "directed_by": r"direct",
    "written_by": r"wr[io]t|screenplay|script",
    "starred_actors": r"\bact|star|cast|appear",
    "release_year": r"releas|\byears?\b|\bwhen\b",
    "has_genre": r"genre|(type|kind|sort)s? of (film|movie)",
    "in_language": r"language",
    "has_imdb_rating": r"rating|rated",
    "has_imdb_votes": r"votes|popular|famous",
    "has_tags": r"\btags?\b|describ|about|topic|words",
}

# Simpul nilai (genre, tahun, dst.) tidak diekspansi lagi karena terlalu umum
RELASI_DAUN = {
    "has_genre",
    "release_year",
    "in_language",
    "has_imdb_rating",
    "has_imdb_votes",
    "has_tags",
}

MAKS_TRIPLE = 150


def pilih_relasi(pertanyaan, entitas):
    # nama entitas dibuang agar judul film tidak ikut memicu kata kunci
    teks = pertanyaan.replace(entitas, " ")
    cocok = {r for r, pola in POLA_RELASI.items() if re.search(pola, teks, re.I)}
    return cocok or set(POLA_RELASI)


def ambil_subgraf(graf, entitas, relasi, k, maks_triple=MAKS_TRIPLE):
    """Ekspansi dua arah dari entitas awal. Triple terdekat diambil lebih dulu."""
    if entitas not in graf:
        return []
    dikunjungi = {entitas}
    depan = [entitas]
    triple = {}  # dict menjaga urutan sekaligus membuang duplikat
    for _ in range(k):
        berikut = []
        for simpul in depan:
            sisi = [(s, r, o, o) for s, o, r in graf.out_edges(simpul, keys=True)]
            sisi += [(s, r, o, s) for s, o, r in graf.in_edges(simpul, keys=True)]
            for s, r, o, tetangga in sisi:
                if r not in relasi:
                    continue
                if (s, r, o) not in triple:
                    triple[(s, r, o)] = None
                    if len(triple) >= maks_triple:
                        return list(triple)
                if tetangga not in dikunjungi:
                    dikunjungi.add(tetangga)
                    if not (tetangga == o and r in RELASI_DAUN):
                        berikut.append(tetangga)
        depan = berikut
    return list(triple)


def ke_teks(triple):
    return "\n".join(f"{s} | {r} | {o}" for s, r, o in triple)
