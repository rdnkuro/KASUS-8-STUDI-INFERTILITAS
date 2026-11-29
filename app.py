"""Aplikasi Streamlit Kasus 8: prediksi kelompok kasus infertilitas (infert).

Jalankan:  streamlit run app.py
Model dibuat oleh `python latih.py` dan dibaca dari models/infert_pipeline.joblib.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))  # agar fitur.py (dipakai pipeline) bisa di-import

from fitur import prediksi  # noqa: E402

PATH_MODEL = BASE / "models" / "infert_pipeline.joblib"

st.set_page_config(page_title="Prediksi Kasus Infertilitas", page_icon="📊", layout="wide")


@st.cache_resource
def muat_bundle():
    return joblib.load(PATH_MODEL)


def label_hitungan(v: int) -> str:
    return "2 atau lebih" if v >= 2 else str(v)


st.title("Prediksi Kelompok Kasus Infertilitas")
st.caption(
    "Data studi case-control (dataset infert). Aplikasi ini untuk pembelajaran, bukan alat diagnosis."
)

if not PATH_MODEL.exists():
    st.error("Model belum ada. Jalankan `python latih.py` dulu untuk membuat models/infert_pipeline.joblib.")
    st.stop()

bundle = muat_bundle()
opsi = bundle["opsi_input"]
metrik = bundle["metrik_test"]

tab_prediksi, tab_metrik, tab_model = st.tabs(["Prediksi", "Metrik evaluasi", "Tentang model"])

# ---------------------------------------------------------------- Prediksi
with tab_prediksi:
    st.subheader("Masukkan data mentah")
    with st.form("form_prediksi"):
        k1, k2 = st.columns(2)
        with k1:
            education = st.selectbox("Pendidikan (education)", opsi["education"])
            lo, hi = opsi["age"]
            age = st.slider("Usia (tahun)", min_value=lo, max_value=hi, value=(lo + hi) // 2)
            lo, hi = opsi["parity"]
            parity = st.number_input("Paritas (jumlah kelahiran)", min_value=lo, max_value=hi, value=lo, step=1)
        with k2:
            lo, hi = opsi["induced"]
            induced = st.selectbox(
                "Aborsi terinduksi sebelumnya", list(range(lo, hi + 1)), format_func=label_hitungan
            )
            lo, hi = opsi["spontaneous"]
            spontaneous = st.selectbox(
                "Keguguran spontan sebelumnya", list(range(lo, hi + 1)), format_func=label_hitungan
            )
        kirim = st.form_submit_button("Prediksi")

    if kirim:
        hasil = prediksi(
            bundle,
            {
                "education": education,
                "age": age,
                "parity": parity,
                "induced": induced,
                "spontaneous": spontaneous,
            },
        )
        st.markdown(f"### Hasil: **{hasil['nama_label']}**")
        c1, c2 = st.columns(2)
        c1.metric("Probabilitas kasus", f"{hasil['proba_kasus']:.1%}")
        c2.metric("Probabilitas kontrol", f"{hasil['proba_kontrol']:.1%}")
        st.progress(min(max(hasil["proba_kasus"], 0.0), 1.0))
        st.bar_chart(
            pd.DataFrame(
                {"Probabilitas": [hasil["proba_kontrol"], hasil["proba_kasus"]]},
                index=["Kontrol", "Kasus"],
            )
        )
        st.caption(
            f"Label ditentukan dari threshold {bundle['threshold']:.2f}. Proporsi kasus pada data ditentukan "
            "oleh desain studi, sehingga angka ini bukan risiko infertilitas yang sebenarnya."
        )

# ----------------------------------------------------------------- Metrik
with tab_metrik:
    st.subheader(f"Hasil pada data test: {bundle['model_terpilih']}")
    st.caption(
        f"Data test {bundle['ukuran']['test']} baris, dievaluasi satu kali. "
        f"95% CI bootstrap ROC-AUC: {metrik['ci95_auc'][0]:.3f} sampai {metrik['ci95_auc'][1]:.3f}."
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ROC-AUC", f"{metrik['roc_auc']:.3f}")
    m2.metric("Recall", f"{metrik['recall']:.3f}")
    m3.metric("Precision", f"{metrik['precision']:.3f}")
    m4.metric("F1", f"{metrik['f1']:.3f}")

    tabel = pd.DataFrame(
        {
            "Metrik": ["Accuracy", "Balanced accuracy", "Precision", "Recall (sensitivitas)",
                       "Specificity", "F1", "ROC-AUC", "PR-AUC"],
            "Nilai": [metrik["accuracy"], metrik["balanced_accuracy"], metrik["precision"], metrik["recall"],
                      metrik["specificity"], metrik["f1"], metrik["roc_auc"], metrik["pr_auc"]],
        }
    )
    tabel["Nilai"] = tabel["Nilai"].map(lambda v: f"{v:.3f}")
    st.table(tabel)

    cm = metrik["confusion"]
    st.markdown("**Confusion matrix** (baris = nilai sebenarnya, kolom = prediksi)")
    st.table(
        pd.DataFrame(
            [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
            index=["Sebenarnya Kontrol", "Sebenarnya Kasus"],
            columns=["Prediksi Kontrol", "Prediksi Kasus"],
        )
    )

# ------------------------------------------------------------------ Model
with tab_model:
    st.subheader("Perbandingan model (cross-validation di data train)")
    cv = pd.DataFrame(bundle["perbandingan_cv"]).rename(
        columns={"model": "Model", "cv_auc_mean": "AUC CV (mean)", "cv_auc_std": "AUC CV (sd)",
                 "param_terbaik": "Hiperparameter"}
    )
    cv[["AUC CV (mean)", "AUC CV (sd)"]] = cv[["AUC CV (mean)", "AUC CV (sd)"]].round(3)
    st.table(cv)
    st.caption(f"Baseline kelas mayoritas: AUC CV = {bundle['baseline_auc']:.3f}.")

    st.subheader("Fitur paling berpengaruh")
    imp = pd.DataFrame(bundle["kepentingan"])[["fitur", "nilai"]].set_index("fitur")
    st.bar_chart(imp)
    st.caption("Logistic Regression: koefisien terstandarisasi. Random Forest: feature importance.")
    st.caption(f"Versi library saat training: {bundle['versi']}")
