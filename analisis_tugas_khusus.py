"""Bukti angka untuk dua tugas khusus Kasus 8 (hanya data TRAIN, test tidak disentuh).

Jalankan:  python analisis_tugas_khusus.py
 A. Bolehkah stratum / pooled.stratum menjadi fitur?
 B. Apa manfaat fitur turunan riwayat kehamilan?
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from fitur import FITUR_MENTAH, muat_data, tambah_fitur

SEED = 42
df = muat_data(Path(__file__).resolve().parent / "dataset" / "kasus08_infert.csv")
y = df["case"].astype(int)
X = df[FITUR_MENTAH + ["stratum", "pooled.stratum"]]
grup = df["pooled.stratum"]

# Split yang sama dengan latih.py; seluruh analisis memakai TRAIN saja.
idx_tr, _ = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, grup))
Xt, yt, gt = X.iloc[idx_tr], y.iloc[idx_tr], grup.iloc[idx_tr]


def cv_acak():
    return [s for k in range(3) for s in StratifiedKFold(5, shuffle=True, random_state=SEED + k).split(Xt, yt)]


def cv_kelompok():
    return [s for k in range(3) for s in StratifiedGroupKFold(5, shuffle=True, random_state=SEED + k).split(Xt, yt, gt)]


def rf():
    return RandomForestClassifier(n_estimators=300, max_depth=3, random_state=SEED, n_jobs=1)


def pipa_rf(ekstra):
    def f(Z, ekstra=ekstra):
        k = tambah_fitur(Z, "semua")
        return pd.concat([k, Z[ekstra]], axis=1) if ekstra else k
    return Pipeline([("f", FunctionTransformer(f)), ("i", SimpleImputer(strategy="median")), ("m", rf())])


def pipa_lr_onehot():
    def f(Z):
        k = tambah_fitur(Z, "semua")
        k["stratum"] = Z["stratum"].astype(str).values
        return k
    num = list(tambah_fitur(Xt.head(2), "semua").columns)
    ct = ColumnTransformer([
        ("oh", OneHotEncoder(handle_unknown="ignore"), ["stratum"]),
        ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
    ])
    return Pipeline([("f", FunctionTransformer(f)), ("ct", ct), ("m", LogisticRegression(C=0.1, max_iter=3000))])


print("=== A. stratum / pooled.stratum sebagai fitur (AUC CV di train, 5-fold x 3) ===")
print(f"{'model':34s}{'CV acak':>10s}{'CV per-kelompok':>18s}")
for nama, pipa in [
    ("RF tanpa stratum (model laporan)", pipa_rf([])),
    ("RF + stratum", pipa_rf(["stratum"])),
    ("RF + pooled.stratum", pipa_rf(["pooled.stratum"])),
    ("LR + one-hot stratum", pipa_lr_onehot()),
]:
    a = cross_val_score(pipa, Xt, yt, cv=cv_acak(), scoring="roc_auc").mean()
    b = cross_val_score(pipa, Xt, yt, cv=cv_kelompok(), scoring="roc_auc").mean()
    print(f"{nama:34s}{a:10.3f}{b:18.3f}")

ukuran = df.groupby("stratum").size()
print("\nUkuran matched set:", ukuran.value_counts().to_dict(),
      "| jumlah kasus per set:", df.groupby("stratum")["case"].sum().value_counts().to_dict())

# Bocoran struktur: tiap set berisi tepat 1 kasus, sehingga label anggota lain membongkar label baris ini.
auc_bocor = []
for k in range(3):
    skor = np.zeros(len(df))
    for trn, tst in StratifiedKFold(5, shuffle=True, random_state=SEED + k).split(df, df["case"]):
        d = df.iloc[trn].groupby("stratum")["case"].agg(["sum", "size"])
        for i in tst:
            s = df["stratum"].iloc[i]
            c, n = (d.loc[s, "sum"], d.loc[s, "size"]) if s in d.index else (0, 0)
            sisa = ukuran[s] - n
            skor[i] = (1 - c) / sisa if sisa > 0 else 0.0
    auc_bocor.append(roc_auc_score(df["case"], skor))
print(f"Aturan 'intip label anggota set yang sama', tanpa fitur klinis: AUC = {np.mean(auc_bocor):.3f} (CV acak)")

print("\n=== B. Manfaat fitur turunan (selisih AUC per lipatan, 15 lipatan kelompok yang sama) ===")
Xt = Xt[FITUR_MENTAH]
lipatan = cv_kelompok()


def auc_per_lipatan(varian):
    pipa = Pipeline([("f", FunctionTransformer(tambah_fitur, kw_args={"varian": varian})),
                     ("i", SimpleImputer(strategy="median")), ("m", rf())])
    return np.array([
        roc_auc_score(yt.iloc[t], pipa.fit(Xt.iloc[a], yt.iloc[a]).predict_proba(Xt.iloc[t])[:, 1])
        for a, t in lipatan
    ])


hasil = {v: auc_per_lipatan(v) for v in ["semua", "tanpa_turunan", "riwayat_saja", "riwayat_parity"]}
for v, arr in hasil.items():
    print(f"AUC {v:15s}: {arr.mean():.3f}")
for nama, a, b in [("semua - tanpa_turunan", "semua", "tanpa_turunan"),
                   ("semua - riwayat_saja", "semua", "riwayat_saja"),
                   ("riwayat_parity - riwayat_saja", "riwayat_parity", "riwayat_saja")]:
    d = hasil[a] - hasil[b]
    print(f"{nama:32s} selisih {d.mean():+.3f} | lipatan membaik {int((d > 0).sum())}/{len(d)}")
