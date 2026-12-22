# Perbandingan parameter pohon

Folder ini menguji kembali parameter Random Forest, Extra Trees, XGBoost, dan LightGBM pada data, fitur, dan pembagian partisipan yang sama dengan model akhir. Hanya parameter pohonnya yang diubah.

> **Status: analisis sensitivitas setelah model akhir ditetapkan.** Hasilnya tidak dipakai untuk memilih atau mengganti model.

## Asal parameter model akhir

Parameter model akhir berasal dari urutan pengembangan, bukan dari eksperimen di folder ini.

| Tahap pengembangan | Pohon | Kedalaman | Alasan yang tercatat |
|---|---|---|---|
| Batch 10, putaran awal | RF/ET 300, XGBoost/LightGBM 200 | RF/ET 3–8, XGBoost 2–4, LightGBM 4–15 daun | Rentang ditetapkan sebelum dijalankan |
| Batch 10, model akhir | RF/ET 300. XGBoost/LightGBM 300 (tahap pertama) dan 200 (tahap kedua) | RF/ET 2–5, XGBoost 1–2, LightGBM 2–4 daun | SHAP menunjukkan ketergantungan pada posisi kepala tiap partisipan |

Alasan khusus memilih angka 300 dan 200 tidak tercatat.

## Landasan

- **Random Forest:** tambahan pohon tidak menyebabkan *overfitting*. Jumlahnya cukup sampai kesalahan stabil (James et al., 2023, hlm. 344–345 dan 347).
- **Boosting (XGBoost, LightGBM):** pohon yang terlalu banyak dapat menyebabkan *overfitting* (James et al., 2023, hlm. 349).
- **Pohon dangkal pada data HRV:** Random Forest terpilih pada Bahameish et al. (2024, hlm. 10) memakai kedalaman 2.

## Hasil sistem lengkap

*Nested* LOPO pada 17 partisipan dan 156 unit. IK 95% dihitung dari selisih macro-F1 terhadap model akhir (2.000 *bootstrap* per partisipan).

| Susunan | ROC-AUC tahap 1 | ROC-AUC tahap 2 | Macro-F1 | Tepat | *Overload* | IK 95% selisih |
|---|---:|---:|---:|---:|---:|---|
| **Model akhir** | 0,894 | 0,729 | **0,639** | 113 | 8 | acuan |
| RF dan ET 50 | 0,883 | 0,720 | 0,602 | 107 | 7 | −0,073 s.d. −0,006 |
| RF dan ET 100 | 0,873 | 0,726 | 0,624 | 111 | 7 | −0,058 s.d. 0,020 |
| RF dan ET 200 | 0,894 | 0,728 | 0,630 | 113 | 7 | −0,043 s.d. 0,012 |
| RF dan ET 400 | 0,897 | 0,725 | 0,645 | 114 | 8 | 0,000 s.d. 0,020 |
| RF dan ET 500 | 0,888 | 0,726 | 0,658 | 116 | 8 | −0,005 s.d. 0,043 |
| Semua model 50 | 0,850 | 0,590 | 0,551 | 100 | 5 | −0,155 s.d. −0,025 |
| Semua model 100 | 0,859 | 0,705 | 0,603 | 109 | 6 | −0,087 s.d. 0,012 |
| Semua model 200 | 0,882 | 0,728 | 0,640 | 113 | 8 | −0,038 s.d. 0,031 |
| Semua model 300 | 0,894 | 0,738 | 0,648 | 113 | 9 | −0,020 s.d. 0,043 |
| Semua model 400 | 0,870 | 0,736 | 0,620 | 110 | 8 | −0,070 s.d. 0,020 |
| Semua model 500 | 0,900 | 0,736 | 0,633 | 109 | 10 | −0,069 s.d. 0,052 |
| Pohon dalam (RF/ET 8 atau tanpa batas, XGBoost 4 atau 6, LightGBM 15 atau 31 daun) | 0,918 | 0,645 | 0,577 | 99 | 9 | −0,152 s.d. 0,013 |

Yang dapat disimpulkan:

- Hanya susunan 50 pohon yang terbukti lebih rendah daripada model akhir. Susunan lainnya tidak terbukti berbeda.
- Angka 300 berada pada rentang yang stabil, tetapi tidak terbukti sebagai yang terbaik.
- Pada tahap pertama, ROC-AUC XGBoost dan LightGBM turun 0,042–0,077 jika pohonnya ditambah dari 300 menjadi 2.000. Random Forest dan Extra Trees tetap stabil.
- Pohon yang lebih dalam membantu pengenalan jeda, tetapi menurunkan ROC-AUC penilaian kesulitan.

![ROC-AUC menurut jumlah pohon](hasil/grafik_jumlah_pohon.png)

## Isi folder

| Berkas | Isi |
|---|---|
| `konfigurasi.py` | Semua parameter yang dibandingkan, termasuk parameter tiap batch |
| `eksperimen.py` | Pelatihan, evaluasi, dan penyusunan laporan. Memakai ulang fungsi di `../pipeline.py` |
| `hasil/sistem_lengkap.csv` | Hasil tiga kelas untuk setiap susunan |
| `hasil/jumlah_pohon.csv` | ROC-AUC tiap model untuk 10 sampai 2.000 pohon |
| `hasil/variasi_parameter.csv` | Kedalaman, contoh per daun, fitur per pemisahan, *learning rate*, dan sampel per pohon |
| `hasil/parameter_tiap_batch.csv` | Parameter dari batch 1–10 yang diuji pada data yang sama |

Pada `parameter_tiap_batch.csv`, batch yang memakai pencarian diwakili oleh nilai awal pencariannya. CatBoost dan HistGradientBoosting tidak diuji ulang karena tidak dipakai di model akhir. Batch 8 dan 9 memakai model linear.

## Menjalankan

Dataset partisipan tidak disertakan. Pustaka yang dipakai sama dengan `../requirements.txt`.

```powershell
python eksperimen.py lopo --dataset FOLDER_DATASET --n-jobs 8
python eksperimen.py sistem --dataset FOLDER_DATASET --n-jobs 8
python eksperimen.py hutan --dataset FOLDER_DATASET --n-jobs 8
python eksperimen.py dalam --dataset FOLDER_DATASET --n-jobs 8
python eksperimen.py laporan
```

Skor per partisipan disimpan di `../outputs/`, yang tidak ikut diunggah. Dengan 8 proses pada laptop 16 GB, keempat eksperimen memerlukan sekitar dua jam.

## Pemeriksaan

- Skor 16 konfigurasi model akhir sama persis dengan `pipeline.py` (selisih 0).
- Susunan model akhir menghasilkan 156 dari 156 keputusan yang sama dengan hasil resmi.
