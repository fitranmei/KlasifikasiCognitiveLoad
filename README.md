# Klasifikasi Multilevel Cognitive Load pada Programmer

Kode sumber skripsi **Klasifikasi *Multilevel Cognitive Load* pada *Programmer* Menggunakan *Decision Tree Ensemble* dan SHAP *Interpretability* Berbasis Fitur Mata dan *Heart Rate Variability* (HRV)**.

Penulis: Fitran Husein, Teknik Informatika, Universitas Sriwijaya

## Alur sistem

1. Partisipan mengerjakan soal Java di **CodeArrange** dan memberi skor kesulitan 1–10.
2. **Eye tracker** (*webcam*) dan **HRV** (sensor PPG HW9 melalui BLE) merekam selama pengerjaan.
3. **Fusi** menyatukan kedua sensor dan catatan soal pada garis waktu yang sama, lalu membentuk *window* 15 detik dengan pergeseran 5 detik.
4. **Model** mengklasifikasi dalam dua tahap. Tahap 1 mengenali jeda (*Zero Load*). Tahap 2 membedakan *Overload* (skor 7–10) dan *Non-Overload* (skor 1–6).
5. **Dasbor** menampilkan hasil uji dan penjelasan TreeSHAP.

## Struktur folder

| Lokasi | Isi |
|---|---|
| [codearrange-web/](codearrange-web/) | Aplikasi web penyusunan kode Java, bank soal, dan pencatat peristiwa |
| [eye_tracking_prototype/](eye_tracking_prototype/) | Perekaman fitur mata dan orientasi kepala dengan MediaPipe |
| [hrv_monitor_prototype/](hrv_monitor_prototype/) | Perekaman interval RR, praproses, RMSSD, dan SDNN |
| [run_multimodal.py](run_multimodal.py) | Menjalankan kedua perekam secara bersamaan |
| [fuse_and_analyze.py](fuse_and_analyze.py) | Fusi satu sesi, dipanggil otomatis setelah perekaman |
| [analysis_sessions/dataset_fusion/](analysis_sessions/dataset_fusion/) | Pembentukan dataset fusi seluruh partisipan |
| [model/pipeline.py](model/pipeline.py) | Pelatihan, evaluasi *nested* LOPO, dan TreeSHAP |
| [model/common.py](model/common.py) | Pemuatan data, pembakuan, pemilihan ambang, dan metrik |
| [model/hasil/](model/hasil/) | Metrik, matriks kebingungan, dan grafik model akhir |
| [model/app/](model/app/) | Dasbor Streamlit |

Di dalam `dataset_fusion`, `build_dataset_v2.py` membentuk data fase sesi dan `build_dataset_v4.py` membentuk data episode berskor. Model memakai keduanya.

## Cara menjalankan

Perlu Node.js 18+ untuk CodeArrange. Perekam sensor memakai Python 3.10+, dasbor Python 3.10, sedangkan fusi dataset dan model diuji pada Python 3.14. Gunakan lingkungan Python terpisah untuk tiap bagian. Semua perintah dijalankan dari folder utama repositori.

### Dasbor

Bagian ini dapat langsung dicoba tanpa sensor. Ikuti [panduan dasbor](model/app/README.md).

### CodeArrange

```powershell
node codearrange-web/server.js "P01" "easy-1" --review
```

Buka http://localhost:3000.

### Perekaman mata dan HRV

```powershell
pip install -r eye_tracking_prototype/requirements.txt -r hrv_monitor_prototype/requirements.txt
python run_multimodal.py --participant P01 --task coding_task
```

Tanpa sensor HW9 dan kamera, perekaman HRV dapat dicoba dengan simulator:

```powershell
python run_multimodal.py --skip-eye --mock-hrv --target-baseline 15 --duration 10
```

### Fusi dataset dan model

```powershell
pip install -r model/requirements.txt
python -m analysis_sessions.dataset_fusion.build_dataset_v2 --admission-policy feature_aware_quality_v1 --phase-policy session_phase_context_v3
python -m analysis_sessions.dataset_fusion.build_dataset_v4 --rating-logs FOLDER_LOG_SKOR
python model/pipeline.py
```

Langkah ini memerlukan rekaman partisipan yang tidak disertakan.

## Hasil model akhir

Evaluasi *nested* LOPO pada 17 partisipan dan 156 unit (126 episode pengerjaan dan 30 segmen jeda).

| Ukuran | Nilai |
|---|---:|
| *Macro-F1* tiga kelas | 0,639 |
| Akurasi tiga kelas | 0,724 |
| *Recall* Zero Load | 0,833 |
| *Recall* Non-Overload | 0,777 |
| *Recall* Overload | 0,348 |

Rincian tersedia di [metrics.json](model/hasil/metrics.json).

## Data partisipan

Rekaman mentah, dataset fusi, dan identitas partisipan tidak disertakan. Dasbor memakai kode samaran P01–P17 dengan waktu relatif. Nama partisipan pada konfigurasi dan kode fusi telah dihapus. Pemetaan rekaman ulang dibaca dari `analysis_sessions/participant_aliases.json`, yang hanya disimpan secara lokal.

## Kontribusi

CodeArrange, perekam sensor, dan fusi data dikembangkan bersama tim penelitian Adaptive IDE Universitas Sriwijaya: Fitran Husein, M. Suheil Ichma Putra, M. Rabyndra Janitra Binello, Monica Amrina Rosyada, dan Muhammad Alif Berri Rossi.
