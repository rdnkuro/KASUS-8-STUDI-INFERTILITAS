# Laporan Singkat UTS Kecerdasan Buatan: Kasus 8 (Studi Infertilitas)

Nama: ____________________  NIM: ____________________

## 1. Data dan audit
Dataset `kasus08_infert.csv` berisi 248 baris dengan target `case` (1 = kasus, 0 = kontrol; 165 kontrol dan 83 kasus). Nilai kosong total = 0; temuan nilai tidak wajar: age di luar 15-50 tahun: 0 baris; parity negatif: 0 baris; induced negatif: 0 baris; spontaneous negatif: 0 baris; label education tak dikenal: 0 baris. Terdapat 31 baris identik penuh. Baris ini **tidak dibuang**: dataset tidak punya ID individu, dan setiap matched set berisi beberapa kontrol dengan karakteristik sama, sehingga baris kembar adalah orang berbeda, bukan salah input. Data dibagi 197 train / 51 test **sebelum** imputasi, scaling, dan pembuatan fitur. Pembagian dan cross-validation memakai `StratifiedGroupKFold` dengan kelompok `pooled.stratum` (hanya untuk membagi data, bukan fitur) agar baris kembar dan satu matched set tidak terpisah antara train dan test. Semua statistik preprocessing dihitung dari train di dalam `Pipeline`.

## 2. Feature engineering
- **Dibuang:** `stratum` dan `pooled.stratum` (nomor matched set dari desain studi, bukan ciri pasien, tidak tersedia untuk pasien baru, dan memberi bocoran struktur pasangan kasus-kontrol).
- **Diubah:** `education` menjadi ordinal 0/1/2 karena kategorinya berurutan.
- **Dibuat:** `total_kehamilan` (parity + induced + spontaneous), `total_kehilangan` (induced + spontaneous), indikator `ada_keguguran_spontan` dan `ada_aborsi_induksi`, serta `rasio_kehilangan`; semuanya meringkas beban riwayat kehamilan.
- **Bukti manfaat (AUC CV, model dan hiperparameter sama):** semua fitur 0.789; tanpa fitur turunan 0.759; riwayat saja 0.724; riwayat + parity 0.753; matching saja 0.503. Fitur turunan menaikkan AUC cross-validation. Tiga variabel matching sendirian hanya menghasilkan AUC 0.503 (hampir tebakan acak), sesuai desain studi. Namun parity berguna sebagai pembanding bagi riwayat: riwayat saja 0.724 naik menjadi 0.753 setelah parity ditambahkan.

## 3. Perbandingan model (cross-validation 5-fold × 3 ulangan, hanya data train)
| Model | AUC CV (mean ± sd) | Hiperparameter terbaik |
|---|---|---|
| Logistic Regression | 0.781 ± 0.081 | C=0.1 |
| Random Forest | 0.789 ± 0.079 | max_depth=3, min_samples_leaf=1 |
| Baseline (kelas mayoritas) | 0.500 | tanpa parameter |

Model terpilih: **Random Forest**. Pemilihan memakai ROC-AUC karena kelas tidak seimbang (kasus 33%) dan AUC tidak bergantung pada threshold. Skor AUC hasil tuning sedikit optimistis karena tuning dan skor memakai lipatan yang sama.

## 4. Hasil pada data test (dievaluasi satu kali, threshold 0.5)
| Metrik | Nilai |
|---|---|
| ROC-AUC | 0.788 (95% CI bootstrap 0.627 sampai 0.915) |
| PR-AUC | 0.728 |
| Accuracy | 0.765 |
| Balanced accuracy | 0.706 |
| Precision | 0.692 |
| Recall (sensitivitas) | 0.529 |
| Specificity | 0.882 |
| F1 | 0.600 |

Confusion matrix: TN = 30, FP = 4, FN = 8, TP = 9.

**Makna metrik.** Accuracy saja menyesatkan karena menebak "kontrol" untuk semua orang sudah benar sekitar 67%. Recall menjawab "dari semua kasus nyata, berapa yang tertangkap"; precision menjawab "dari yang diprediksi kasus, berapa yang benar"; F1 menggabungkan keduanya; ROC-AUC mengukur kemampuan model mengurutkan kasus di atas kontrol. Pada threshold 0.5, recall 53% berarti sekitar 47% kasus nyata tidak tertangkap; menurunkan threshold menaikkan recall, dengan konsekuensi precision turun.

## 5. Interpretasi dan keterbatasan
Fitur paling berpengaruh pada model terpilih: rasio_kehilangan, spontaneous, age. Dalam data ini `education`, `age`, dan `parity` identik pada seluruh 83 matched set, artinya kontrol dipilih agar sama dengan kasus pada ketiga variabel itu. Akibatnya ketiganya tidak bisa membedakan kasus dari kontrol sendirian; sinyal utama berasal dari riwayat aborsi/keguguran. Catatan: age muncul di daftar teratas meski sendirian tidak informatif; importance Random Forest cenderung membesarkan fitur numerik berkardinalitas tinggi seperti age, jadi urutan ini tidak boleh dibaca sebagai bukti pengaruh sebab-akibat. Data test hanya 51 baris, sehingga selang AUC lebar dan hasilnya harus dibaca hati-hati. Karena proporsi kasus ditentukan oleh desain studi (bukan prevalensi populasi), probabilitas model **bukan** risiko infertilitas sebenarnya; aplikasi ini hanya untuk pembelajaran, bukan diagnosis.
