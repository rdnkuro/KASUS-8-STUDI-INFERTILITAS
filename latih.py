"""Pelatihan, evaluasi, dan penyimpanan model Kasus 8 (infert, target: case).

Jalankan:  python latih.py [--data dataset/kasus08_infert.csv] [--seed 42]

Urutan kerja (sesuai aturan soal):
1. Baca data, audit, buang duplikat penuh dan kolom tidak layak.
2. Bagi train/test (stratified) SEBELUM imputasi, scaling, atau fitur apa pun.
3. Pilih model dengan cross-validation di data train saja.
4. Evaluasi model terpilih di data test SATU kali.
5. Simpan pipeline + metadata ke models/ dan buat draf laporan.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedGroupKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from fitur import (
    ALASAN_DIBUANG,
    FITUR_MENTAH,
    TARGET,
    _kode_pendidikan,
    audit_data,
    buang_kolom_tidak_layak,
    VARIAN,
    daftar_fitur,
    kolom_grup,
    muat_data,
    tambah_fitur,
)

BASE = Path(__file__).resolve().parent
THRESHOLD = 0.5
NAMA_KELAS = {0: "Kontrol (bukan kasus infertilitas)", 1: "Kasus (infertilitas)"}


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
def bangun_pipeline(model, skala: bool) -> Pipeline:
    """Fitur -> imputasi median -> (scaling) -> model. Semua statistik dari data train."""
    langkah = [
        ("fitur", FunctionTransformer(tambah_fitur, kw_args={"varian": "semua"})),
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if skala:
        langkah.append(("scaler", StandardScaler()))
    langkah.append(("model", model))
    return Pipeline(langkah)


def kandidat(seed: int) -> dict:
    return {
        "Logistic Regression": (
            bangun_pipeline(LogisticRegression(max_iter=2000), skala=True),
            {"model__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "Random Forest": (
            bangun_pipeline(
                RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1),
                skala=False,
            ),
            {"model__max_depth": [2, 3, 5, None], "model__min_samples_leaf": [1, 3, 5, 10]},
        ),
    }


def buat_cv(X, y, grup, seed: int, n_splits: int = 5, n_repeats: int = 3):
    """CV berulang. Jika ada kelompok, baris sekelompok tidak pernah terpisah antar-lipatan."""
    if grup is None:
        return RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    lipatan = []
    for r in range(n_repeats):
        sk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        lipatan += list(sk.split(X, y, grup))
    return lipatan


# --------------------------------------------------------------------------
# Metrik
# --------------------------------------------------------------------------
def hitung_metrik(y_true, proba, threshold: float = THRESHOLD) -> dict:
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "prevalensi_kasus": float(y_true.mean()),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def ci_bootstrap_auc(y_true, proba, seed: int, n: int = 1000) -> list[float]:
    """Selang kepercayaan 95% AUC test (data test kecil, jadi estimasinya lebar)."""
    rng = np.random.default_rng(seed)
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    nilai = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        nilai.append(roc_auc_score(y_true[idx], proba[idx]))
    return [float(np.percentile(nilai, 2.5)), float(np.percentile(nilai, 97.5))]


def kepentingan_fitur(pipeline: Pipeline) -> list[dict]:
    model = pipeline.named_steps["model"]
    nama = daftar_fitur("semua")
    if hasattr(model, "coef_"):
        koef = model.coef_[0]
        daftar = [
            {"fitur": n, "nilai": float(k), "odds_ratio_per_1sd": float(np.exp(k))}
            for n, k in zip(nama, koef)
        ]
        return sorted(daftar, key=lambda d: abs(d["nilai"]), reverse=True)
    imp = model.feature_importances_
    daftar = [{"fitur": n, "nilai": float(v)} for n, v in zip(nama, imp)]
    return sorted(daftar, key=lambda d: d["nilai"], reverse=True)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


# --------------------------------------------------------------------------
# Laporan otomatis (angka diambil dari hasil nyata)
# --------------------------------------------------------------------------
def buat_laporan(h: dict) -> str:
    a, m, ab = h["audit"], h["metrik_test"], h["ablasi"]
    c, mk = m["confusion"], a.get("matching_konstan", {})
    top = [d["fitur"] for d in h["kepentingan"][:3]]
    d_turunan = ab["semua"] - ab["tanpa_turunan"]
    if abs(d_turunan) < 0.01:
        kal_turunan = "hampir tidak mengubah AUC (selisih < 0,01), jadi manfaat utamanya adalah interpretabilitas"
    elif d_turunan > 0:
        kal_turunan = "menaikkan AUC cross-validation"
    else:
        kal_turunan = "tidak menaikkan AUC cross-validation (justru menurun)"
    if ab["matching_saja"] < 0.55 and ab["riwayat_parity"] > ab["riwayat_saja"] + 0.01:
        kal_riwayat = (
            f"Tiga variabel matching sendirian hanya menghasilkan AUC {ab['matching_saja']:.3f} (hampir tebakan acak), "
            "sesuai desain studi. Namun parity berguna sebagai pembanding bagi riwayat: riwayat saja "
            f"{ab['riwayat_saja']:.3f} naik menjadi {ab['riwayat_parity']:.3f} setelah parity ditambahkan"
        )
    elif ab["matching_saja"] < 0.55:
        kal_riwayat = (
            f"Tiga variabel matching sendirian hanya menghasilkan AUC {ab['matching_saja']:.3f} (hampir tebakan acak) "
            "dan tidak menambah apa pun pada riwayat, sesuai desain studi"
        )
    else:
        kal_riwayat = f"Variabel matching sendirian menghasilkan AUC {ab['matching_saja']:.3f}"
    dup = a["duplikat_baris_penuh"]
    kal_dup = (
        f"Terdapat {dup} baris identik penuh. Baris ini **tidak dibuang**: dataset tidak punya ID individu, dan "
        "setiap matched set berisi beberapa kontrol dengan karakteristik sama, sehingga baris kembar adalah "
        "orang berbeda, bukan salah input. " if dup else ""
    )
    if mk:
        n = mk["jumlah_set"]
        if all(mk.get(k) == n for k in ["education", "age", "parity"]):
            cakup = f"pada seluruh {n} matched set"
        else:
            cakup = (f"pada {mk.get('education')}, {mk.get('age')}, dan {mk.get('parity')} dari {n} "
                     "matched set")
        kal_match = (
            f"Dalam data ini `education`, `age`, dan `parity` identik {cakup}, artinya kontrol dipilih agar "
            "sama dengan kasus pada ketiga variabel itu. Akibatnya ketiganya tidak bisa membedakan kasus dari "
            "kontrol sendirian; sinyal utama berasal dari riwayat aborsi/keguguran. "
        )
        ada = [f for f in top if f in ("age", "parity", "pendidikan_ord")]
        if ada:
            kal_match += (
                f"Catatan: {', '.join(ada)} muncul di daftar teratas meski sendirian tidak informatif; importance "
                "Random Forest cenderung membesarkan fitur numerik berkardinalitas tinggi seperti age, jadi "
                "urutan ini tidak boleh dibaca sebagai bukti pengaruh sebab-akibat. "
            )
    else:
        kal_match = ""
    baris_cv = "\n".join(
        f"| {r['model']} | {r['cv_auc_mean']:.3f} ± {r['cv_auc_std']:.3f} | {r['param_terbaik']} |"
        for r in h["perbandingan_cv"]
    )
    ci = m["ci95_auc"]
    dt = a["distribusi_target"]
    return f"""# Laporan Singkat UTS Kecerdasan Buatan: Kasus 8 (Studi Infertilitas)

Nama: ____________________  NIM: ____________________

## 1. Data dan audit
Dataset `kasus08_infert.csv` berisi {a['jumlah_baris']} baris dengan target `case` \
(1 = kasus, 0 = kontrol; {dt.get('0', 0)} kontrol dan {dt.get('1', 0)} kasus). Nilai kosong total = \
{sum(a['missing_per_kolom'].values())}; temuan nilai tidak wajar: {'; '.join(a['nilai_tidak_wajar'])}. {kal_dup}\
Data dibagi {h['ukuran']['train']} train / {h['ukuran']['test']} test **sebelum** imputasi, scaling, dan \
pembuatan fitur. Pembagian dan cross-validation memakai `StratifiedGroupKFold` dengan kelompok `pooled.stratum` \
(hanya untuk membagi data, bukan fitur) agar baris kembar dan satu matched set tidak terpisah antara train dan test. \
Semua statistik preprocessing dihitung dari train di dalam `Pipeline`.

## 2. Feature engineering
- **Dibuang:** `stratum` dan `pooled.stratum` (nomor matched set dari desain studi, bukan ciri pasien, tidak \
tersedia untuk pasien baru, dan memberi bocoran struktur pasangan kasus-kontrol).
- **Diubah:** `education` menjadi ordinal 0/1/2 karena kategorinya berurutan.
- **Dibuat:** `total_kehamilan` (parity + induced + spontaneous), `total_kehilangan` (induced + spontaneous), \
indikator `ada_keguguran_spontan` dan `ada_aborsi_induksi`, serta `rasio_kehilangan`; semuanya meringkas beban \
riwayat kehamilan.
- **Bukti manfaat (AUC CV, model dan hiperparameter sama):** semua fitur {ab['semua']:.3f}; tanpa fitur turunan \
{ab['tanpa_turunan']:.3f}; riwayat saja {ab['riwayat_saja']:.3f}; riwayat + parity {ab['riwayat_parity']:.3f}; \
matching saja {ab['matching_saja']:.3f}. Fitur turunan {kal_turunan}. {kal_riwayat}.

## 3. Perbandingan model (cross-validation 5-fold × 3 ulangan, hanya data train)
| Model | AUC CV (mean ± sd) | Hiperparameter terbaik |
|---|---|---|
{baris_cv}
| Baseline (kelas mayoritas) | {h['baseline_auc']:.3f} | tanpa parameter |

Model terpilih: **{h['model_terpilih']}**. Pemilihan memakai ROC-AUC karena kelas tidak seimbang \
(kasus {m['prevalensi_kasus']:.0%}) dan AUC tidak bergantung pada threshold. Skor AUC hasil tuning \
sedikit optimistis karena tuning dan skor memakai lipatan yang sama.

## 4. Hasil pada data test (dievaluasi satu kali, threshold {m['threshold']})
| Metrik | Nilai |
|---|---|
| ROC-AUC | {m['roc_auc']:.3f} (95% CI bootstrap {ci[0]:.3f} sampai {ci[1]:.3f}) |
| PR-AUC | {m['pr_auc']:.3f} |
| Accuracy | {m['accuracy']:.3f} |
| Balanced accuracy | {m['balanced_accuracy']:.3f} |
| Precision | {m['precision']:.3f} |
| Recall (sensitivitas) | {m['recall']:.3f} |
| Specificity | {m['specificity']:.3f} |
| F1 | {m['f1']:.3f} |

Confusion matrix: TN = {c['tn']}, FP = {c['fp']}, FN = {c['fn']}, TP = {c['tp']}.

**Makna metrik.** Accuracy saja menyesatkan karena menebak "kontrol" untuk semua orang sudah benar sekitar \
{1 - m['prevalensi_kasus']:.0%}. Recall menjawab "dari semua kasus nyata, berapa yang tertangkap"; precision \
menjawab "dari yang diprediksi kasus, berapa yang benar"; F1 menggabungkan keduanya; ROC-AUC mengukur \
kemampuan model mengurutkan kasus di atas kontrol. Pada threshold {m['threshold']}, recall {m['recall']:.0%} \
berarti sekitar {1 - m['recall']:.0%} kasus nyata tidak tertangkap; menurunkan threshold menaikkan recall, \
dengan konsekuensi precision turun.

## 5. Interpretasi dan keterbatasan
Fitur paling berpengaruh pada model terpilih: {', '.join(top)}. {kal_match}Data test hanya \
{h['ukuran']['test']} baris, sehingga selang AUC lebar dan hasilnya harus dibaca hati-hati. Karena proporsi kasus \
ditentukan oleh desain studi (bukan prevalensi populasi), probabilitas model **bukan** risiko infertilitas \
sebenarnya; aplikasi ini hanya untuk pembelajaran, bukan diagnosis.
"""


# --------------------------------------------------------------------------
# Program utama
# --------------------------------------------------------------------------
def main(path_data: Path, keluaran: Path, seed: int) -> dict:
    # 1. Baca + audit
    mentah = muat_data(path_data)
    audit = audit_data(mentah)
    audit["alasan_kolom_dibuang"] = ALASAN_DIBUANG
    print(f"Baris: {audit['jumlah_baris']} | duplikat penuh: {audit['duplikat_baris_penuh']} | "
          f"missing: {sum(audit['missing_per_kolom'].values())}")
    print("Kolom dibuang:", audit["kolom_dibuang"])
    print("Nilai tidak wajar:", audit["nilai_tidak_wajar"])

    # Baris identik TIDAK dibuang: dataset tanpa ID individu, dan tiap matched set berisi
    # beberapa kontrol bernilai sama (orang berbeda, bukan salah input).
    data = mentah.dropna(subset=[TARGET]).reset_index(drop=True)
    grup = kolom_grup(data)
    y = pd.to_numeric(data[TARGET], errors="raise").astype(int)
    X = buang_kolom_tidak_layak(data.drop(columns=[TARGET]))
    kurang = [k for k in FITUR_MENTAH if k not in X.columns]
    if kurang:
        raise ValueError(f"Kolom wajib tidak ada di dataset: {kurang}")
    X = X[FITUR_MENTAH]

    # 2. Split SEBELUM preprocessing apa pun. Dibagi per kelompok (pooled.stratum) agar baris
    #    kembar/sepasang tidak terpisah antara train dan test; kolom grup bukan fitur.
    if grup is not None:
        idx_tr, idx_te = next(
            StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, grup)
        )
    else:
        from sklearn.model_selection import train_test_split
        idx_tr, idx_te = train_test_split(np.arange(len(X)), test_size=0.2, stratify=y, random_state=seed)
    X_train, X_test = X.iloc[idx_tr], X.iloc[idx_te]
    y_train, y_test = y.iloc[idx_tr], y.iloc[idx_te]
    grup_train = grup.iloc[idx_tr] if grup is not None else None
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # 3. Pemilihan model: cross-validation di train saja
    cv = buat_cv(X_train, y_train, grup_train, seed)
    baseline = cross_val_score(
        bangun_pipeline(DummyClassifier(strategy="prior"), skala=False),
        X_train, y_train, cv=cv, scoring="roc_auc",
    ).mean()

    perbandingan, terbaik = [], {}
    for nama, (pipe, grid) in kandidat(seed).items():
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=-1, refit=True)
        gs.fit(X_train, y_train)
        i = gs.best_index_
        perbandingan.append({
            "model": nama,
            "cv_auc_mean": float(gs.cv_results_["mean_test_score"][i]),
            "cv_auc_std": float(gs.cv_results_["std_test_score"][i]),
            "param_terbaik": ", ".join(f"{k.split('__')[1]}={v}" for k, v in gs.best_params_.items()),
        })
        terbaik[nama] = gs.best_estimator_
        print(f"  {nama}: AUC CV = {perbandingan[-1]['cv_auc_mean']:.3f} "
              f"(± {perbandingan[-1]['cv_auc_std']:.3f}) {perbandingan[-1]['param_terbaik']}")
    print(f"  Baseline (kelas mayoritas): AUC CV = {baseline:.3f}")

    nama_terpilih = max(perbandingan, key=lambda r: r["cv_auc_mean"])["model"]
    pipeline = terbaik[nama_terpilih]

    # Ablasi himpunan fitur (model & hiperparameter sama, CV di train saja)
    ablasi = {}
    for varian in VARIAN:
        pipa = clone(pipeline).set_params(fitur__kw_args={"varian": varian})
        ablasi[varian] = float(cross_val_score(pipa, X_train, y_train, cv=cv, scoring="roc_auc").mean())
    print("Ablasi (AUC CV):", {k: round(v, 3) for k, v in ablasi.items()})

    # 4. Evaluasi test SATU kali
    proba_test = pipeline.predict_proba(X_test)[:, list(pipeline.classes_).index(1)]
    metrik = hitung_metrik(y_test, proba_test)
    metrik["ci95_auc"] = ci_bootstrap_auc(y_test, proba_test, seed)
    print(f"TEST ({nama_terpilih}): AUC={metrik['roc_auc']:.3f} "
          f"CI95={metrik['ci95_auc'][0]:.3f}-{metrik['ci95_auc'][1]:.3f} | "
          f"recall={metrik['recall']:.3f} precision={metrik['precision']:.3f} f1={metrik['f1']:.3f}")

    # 5. Simpan
    kode_pend = X_train["education"].dropna().map(_kode_pendidikan)
    urutan_pend = (
        X_train.loc[kode_pend.notna(), "education"]
        .groupby(kode_pend[kode_pend.notna()]).first().sort_index().tolist()
    )
    opsi = {"education": urutan_pend}
    for kol in ["age", "parity", "induced", "spontaneous"]:
        opsi[kol] = [int(X_train[kol].min()), int(X_train[kol].max())]

    hasil = {
        "audit": audit,
        "ukuran": {"train": int(len(X_train)), "test": int(len(X_test))},
        "perbandingan_cv": perbandingan,
        "baseline_auc": float(baseline),
        "model_terpilih": nama_terpilih,
        "ablasi": ablasi,
        "metrik_test": metrik,
        "kepentingan": kepentingan_fitur(pipeline),
    }
    bundle = {
        "pipeline": pipeline,
        "fitur_mentah": FITUR_MENTAH,
        "threshold": THRESHOLD,
        "nama_kelas": NAMA_KELAS,
        "opsi_input": opsi,
        "model_terpilih": nama_terpilih,
        "perbandingan_cv": perbandingan,
        "baseline_auc": float(baseline),
        "metrik_test": metrik,
        "kepentingan": hasil["kepentingan"],
        "ukuran": hasil["ukuran"],
        "versi": {"sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    }

    (keluaran / "models").mkdir(parents=True, exist_ok=True)
    (keluaran / "laporan").mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, keluaran / "models" / "infert_pipeline.joblib")
    (keluaran / "models" / "hasil.json").write_text(
        json.dumps(_jsonable(hasil), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (keluaran / "laporan" / "laporan_kasus08.md").write_text(buat_laporan(hasil), encoding="utf-8")
    print("Tersimpan: models/infert_pipeline.joblib, models/hasil.json, laporan/laporan_kasus08.md")
    return hasil


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", default="dataset/kasus08_infert.csv", help="path CSV (relatif ke folder ini)")
    ap.add_argument("--keluaran", default=".", help="folder keluaran models/ dan laporan/")
    ap.add_argument("--seed", type=int, default=42)
    arg = ap.parse_args()
    p_data = Path(arg.data)
    p_data = p_data if p_data.is_absolute() else BASE / p_data
    p_out = Path(arg.keluaran)
    p_out = p_out if p_out.is_absolute() else BASE / p_out
    main(p_data, p_out, arg.seed)
