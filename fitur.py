"""Feature engineering Kasus 8: Studi Infertilitas (kasus08_infert.csv).

Semua fungsi di sini bersifat baris-demi-baris (tidak menghitung statistik dari
data), sehingga aman dipakai di dalam Pipeline dan tidak menyebabkan kebocoran
data. Statistik (median imputasi, mean/std scaling) dihitung oleh Pipeline
hanya dari data train.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "case"

# Kolom mentah yang dipakai sebagai input model (dan sebagai input aplikasi).
FITUR_MENTAH = ["education", "age", "parity", "induced", "spontaneous"]

# Kolom yang DIBUANG beserta alasannya (dipakai di audit dan laporan).
ALASAN_DIBUANG = {
    "stratum": "Nomor matched set (pasangan kasus-kontrol). Ini ID desain studi, "
    "bukan sifat pasien; tidak tersedia untuk pasien baru dan menyebabkan bocoran struktur.",
    "pooled.stratum": "Nomor stratum gabungan. Alasan sama dengan stratum: artefak "
    "desain matching, bukan ciri pasien.",
    "(kolom indeks baris)": "Nomor urut baris dari ekspor CSV; tidak punya makna.",
}

KOLOM_INDEKS = {"", "unnamed: 0", "x", "rownames", "row.names", "index", "id"}

URUTAN_PENDIDIKAN = {"0-5yrs": 0, "6-11yrs": 1, "12+yrs": 2, "0": 0, "1": 1, "2": 2}

FITUR_DASAR = ["pendidikan_ord", "age", "parity", "induced", "spontaneous"]
FITUR_TURUNAN = [
    "total_kehamilan",
    "total_kehilangan",
    "ada_keguguran_spontan",
    "ada_aborsi_induksi",
    "rasio_kehilangan",
]
# Varian himpunan fitur. "semua" dipakai model akhir; dua lainnya hanya untuk ablasi.
VARIAN = {
    "semua": FITUR_DASAR + FITUR_TURUNAN,
    "tanpa_turunan": FITUR_DASAR,
    "riwayat_saja": [
        "induced", "spontaneous", "total_kehilangan", "ada_keguguran_spontan", "ada_aborsi_induksi",
    ],  # tanpa variabel matching (education, age, parity)
    "riwayat_parity": [
        "induced", "spontaneous", "total_kehilangan", "ada_keguguran_spontan", "ada_aborsi_induksi", "parity",
    ],
    "matching_saja": ["pendidikan_ord", "age", "parity"],  # variabel yang dipakai untuk matching
}


def daftar_fitur(varian: str = "semua") -> list[str]:
    """Nama kolom keluaran tambah_fitur, urut sama dengan DataFrame keluarannya."""
    return list(VARIAN[varian])


def _kode_pendidikan(nilai):
    """Ubah label pendidikan (mis. '0-5yrs', '12+ yrs') menjadi ordinal 0/1/2."""
    if pd.isna(nilai):
        return np.nan
    kunci = re.sub(r"\s+", "", str(nilai).lower())
    return URUTAN_PENDIDIKAN.get(kunci, np.nan)


def tambah_fitur(X: pd.DataFrame, varian: str = "semua") -> pd.DataFrame:
    """Ubah input mentah (FITUR_MENTAH) menjadi fitur model.

    - pendidikan_ord: pendidikan ordinal (0-5 < 6-11 < 12+ tahun). Ordinal dipilih
      karena kategorinya berurutan, sehingga tidak perlu one-hot (hemat parameter
      pada data kecil).
    - total_kehamilan   = parity + induced + spontaneous
    - total_kehilangan  = induced + spontaneous
    - ada_keguguran_spontan / ada_aborsi_induksi: indikator 0/1
    - rasio_kehilangan  = total_kehilangan / total_kehamilan (0 jika total 0)
    `varian` memilih kolom keluaran (lihat VARIAN).
    """
    if varian not in VARIAN:
        raise ValueError(f"varian tidak dikenal: {varian}")
    X = pd.DataFrame(X).copy()
    k = pd.DataFrame(index=X.index)
    k["pendidikan_ord"] = X["education"].map(_kode_pendidikan).astype(float)
    for kol in ["age", "parity", "induced", "spontaneous"]:
        k[kol] = pd.to_numeric(X[kol], errors="coerce").astype(float)

    total = k["parity"] + k["induced"] + k["spontaneous"]
    hilang = k["induced"] + k["spontaneous"]
    k["total_kehamilan"] = total
    k["total_kehilangan"] = hilang
    k["ada_keguguran_spontan"] = (k["spontaneous"] > 0).astype(float)
    k["ada_aborsi_induksi"] = (k["induced"] > 0).astype(float)
    rasio = hilang / total.where(total > 0)  # NaN jika total 0 atau data hilang
    k["rasio_kehilangan"] = rasio.where(total != 0, 0.0)  # total 0 -> 0, NaN tetap NaN
    return k[VARIAN[varian]]


# --------------------------------------------------------------------------
# Memuat dan mengaudit data
# --------------------------------------------------------------------------
def muat_data(path: str | Path) -> pd.DataFrame:
    """Baca CSV mentah apa adanya (tanpa mengubah nilai)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {path}. Unduh kasus08_infert.csv dari repositori "
            "dosen dan letakkan di folder dataset/."
        )
    return pd.read_csv(path)


def buang_kolom_tidak_layak(df: pd.DataFrame) -> pd.DataFrame:
    """Buang kolom indeks baris dan kolom stratum. Tidak menghitung statistik apa pun."""
    buang = [
        c for c in df.columns
        if str(c).strip().lower() in KOLOM_INDEKS or "stratum" in str(c).lower()
    ]
    return df.drop(columns=buang)


def kolom_grup(df: pd.DataFrame):
    """Kunci kelompok untuk membagi data (BUKAN fitur): pooled.stratum, atau stratum."""
    for nama in ["pooled.stratum", "stratum"]:
        if nama in df.columns:
            return df[nama]
    return None


def audit_data(df: pd.DataFrame) -> dict:
    """Audit data mentah: duplikat, missing, nilai tidak wajar, tipe data."""
    mentah = df.copy()
    isi = buang_kolom_tidak_layak(mentah)
    hasil = {
        "jumlah_baris": int(len(mentah)),
        "kolom_asli": list(map(str, mentah.columns)),
        "kolom_dibuang": [c for c in mentah.columns if c not in isi.columns],
        "tipe_data": {c: str(t) for c, t in mentah.dtypes.items()},
        "missing_per_kolom": {c: int(v) for c, v in mentah.isna().sum().items()},
        "duplikat_baris_penuh": int(mentah.duplicated().sum()),
        "duplikat_pada_kolom_fitur": int(isi.duplicated().sum()),
        "distribusi_target": {str(k): int(v) for k, v in mentah[TARGET].value_counts().items()}
        if TARGET in mentah else {},
    }
    anomali = []
    if "age" in isi:
        usia = pd.to_numeric(isi["age"], errors="coerce")
        n = int(((usia < 15) | (usia > 50)).sum())
        anomali.append(f"age di luar 15-50 tahun: {n} baris")
    for kol in ["parity", "induced", "spontaneous"]:
        if kol in isi:
            n = int((pd.to_numeric(isi[kol], errors="coerce") < 0).sum())
            anomali.append(f"{kol} negatif: {n} baris")
    if "education" in isi:
        tak_dikenal = isi["education"].dropna().map(_kode_pendidikan).isna().sum()
        anomali.append(f"label education tak dikenal: {int(tak_dikenal)} baris")
    hasil["nilai_tidak_wajar"] = anomali
    if "stratum" in mentah.columns:
        g = mentah.groupby("stratum")
        hasil["matching_konstan"] = {
            "jumlah_set": int(g.ngroups),
            **{c: int((g[c].nunique() == 1).sum()) for c in ["education", "age", "parity"] if c in mentah},
        }
    hasil["ringkasan_numerik"] = (
        isi.select_dtypes("number").describe().round(2).to_dict() if len(isi) else {}
    )
    return hasil


# --------------------------------------------------------------------------
# Prediksi untuk aplikasi
# --------------------------------------------------------------------------
def prediksi(bundle: dict, masukan: dict) -> dict:
    """Prediksi satu orang dari input mentah (dict kolom FITUR_MENTAH)."""
    baris = pd.DataFrame([{k: masukan[k] for k in bundle["fitur_mentah"]}])
    proba = bundle["pipeline"].predict_proba(baris)[0]
    p_kasus = float(proba[list(bundle["pipeline"].classes_).index(1)])
    label = 1 if p_kasus >= bundle["threshold"] else 0
    return {
        "label": label,
        "nama_label": bundle["nama_kelas"][label],
        "proba_kasus": p_kasus,
        "proba_kontrol": 1.0 - p_kasus,
    }
