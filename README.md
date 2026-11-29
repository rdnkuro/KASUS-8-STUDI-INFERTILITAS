# Klasifikasi Studi Infertilitas (infert): Pipeline ML, Streamlit, dan Colab

Proyek klasifikasi biner pada dataset studi kasus-kontrol infertilitas (`infert`, 248 baris): menentukan apakah seorang wanita termasuk **kelompok kasus** berdasarkan pendidikan, usia, dan riwayat kehamilannya. Dikerjakan untuk UTS mata kuliah Intelegensi Buatan (Kasus 8).

Fokus proyek bukan sekadar mengejar skor, tetapi **menangani data case-control berpasangan dengan benar**: tidak memakai ID matched set sebagai fitur, membagi data per kelompok agar tidak bocor, dan membuktikan setiap keputusan feature engineering dengan angka.

## Ringkasan hasil

Evaluasi pada data test (51 baris, dievaluasi satu kali), model terpilih **Random Forest**:

| Metrik | Nilai | Metrik | Nilai |
|---|---|---|---|
| ROC-AUC | 0,788 (95% CI 0,627 sampai 0,915) | Precision | 0,692 |
| PR-AUC | 0,728 | Recall | 0,529 |
| Accuracy | 0,765 | Specificity | 0,882 |
| Balanced accuracy | 0,706 | F1 | 0,600 |

Baseline kelas mayoritas hanya mencapai AUC 0,50. Data test kecil, jadi selang kepercayaannya lebar dan hasil perlu dibaca hati-hati.

## Temuan utama

- **`stratum` dan `pooled.stratum` tidak dijadikan fitur.** Keduanya ID matched set, bukan ciri pasien, tidak tersedia untuk pasien baru, dan berisi tepat 1 kasus per set. Aturan "intip label anggota set yang sama" mencapai AUC 0,970 pada CV acak tanpa fitur klinis apa pun, sehingga potensi bocornya nyata. Keduanya hanya dipakai sebagai kunci kelompok saat membagi data dan cross-validation (`StratifiedGroupKFold`).
- **Variabel matching tidak informatif sendirian.** `education`, `age`, dan `parity` identik di seluruh 83 matched set; ketiganya saja menghasilkan AUC 0,503 (setara tebakan acak).
- **Fitur turunan dari riwayat kehamilan membantu.** `total_kehamilan`, `total_kehilangan`, indikator keguguran/aborsi, dan `rasio_kehilangan` menaikkan AUC CV dari 0,759 menjadi 0,789 (membaik di 13 dari 15 lipatan), karena yang membedakan kasus adalah kehilangan kehamilan relatif terhadap paritas.
- **31 baris identik tidak dibuang.** Dataset tidak punya ID individu, dan baris kembar adalah kontrol berbeda dalam satu matched set.

## Struktur proyek

```
.
├── dataset/kasus08_infert.csv        # data mentah
├── fitur.py                          # audit data + feature engineering
├── latih.py                          # latih, CV, evaluasi test, simpan model, buat draf laporan
├── app.py                            # aplikasi Streamlit
├── analisis_tugas_khusus.py          # bukti angka: stratum & fitur turunan
├── notebook/kasus08_infert_colab.ipynb
├── models/                           # infert_pipeline.joblib, hasil.json (dibuat latih.py)
├── laporan/                          # draf laporan otomatis
└── requirements.txt
```

## Cara menjalankan

Diuji dengan Python 3.13, scikit-learn 1.9.1, pandas 3.0.5.

```bash
pip install -r requirements.txt

python latih.py                   # melatih model, menyimpan models/ dan laporan/
python analisis_tugas_khusus.py   # (opsional) mereproduksi angka stratum & fitur turunan
streamlit run app.py              # membuka aplikasi
```

Atau jalankan seluruhnya di Google Colab lewat `notebook/kasus08_infert_colab.ipynb` (Runtime, Run all).

## Metodologi singkat

1. **Audit data:** duplikat, nilai kosong, nilai tidak wajar, dan tipe data.
2. **Split sebelum preprocessing:** train/test dibagi lebih dulu (`StratifiedGroupKFold`, kelompok `pooled.stratum`); imputasi median dan standardisasi dihitung dari data train di dalam `Pipeline`.
3. **Pemilihan model:** Logistic Regression vs Random Forest dengan cross-validation 5-fold × 3 ulangan di data train (metrik ROC-AUC, tuning dengan `GridSearchCV`).
4. **Evaluasi:** data test dipakai satu kali pada model terpilih.
5. **Deploy:** pipeline lengkap dan metadata disimpan dengan `joblib`; aplikasi Streamlit menerima input mentah dan menampilkan prediksi, probabilitas, dan metrik.

| Model | AUC CV (mean ± sd) |
|---|---|
| Logistic Regression (C=0,1) | 0,781 ± 0,081 |
| Random Forest (max_depth=3, min_samples_leaf=1) | 0,789 ± 0,079 |
| Baseline kelas mayoritas | 0,500 |

## Keterbatasan

- Data test hanya 51 baris, sehingga estimasi performa tidak stabil.
- Proporsi kasus ditentukan oleh desain studi, bukan prevalensi populasi. Probabilitas yang ditampilkan aplikasi **bukan** risiko infertilitas yang sebenarnya.
- Proyek ini untuk keperluan pembelajaran, **bukan alat diagnosis medis**.
