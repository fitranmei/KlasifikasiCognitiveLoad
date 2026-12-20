# Klasifikasi Multilevel Cognitive Load pada Programmer

**Klasifikasi *Multilevel Cognitive Load* pada *Programmer* Menggunakan *Decision Tree Ensemble* dan SHAP *Interpretability* Berbasis Fitur Mata dan *Heart Rate Variability* (HRV)**.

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

Perlu Node.js 18+ untuk CodeArrange. Perekam sensor memakai Python 3.10+, dasbor Python 3.10, sedangkan fusi dataset dan model diuji pada Python 3.14. Gunakan lingkungan Python terpisah untuk tiap bagian. Semua perintah dijalankan dari folder utama repositori, kecuali pada bagian simulasi model yang berpindah ke `model/app`.

### Simulasi model

Simulasi menampilkan cara model akhir mengambil keputusan pada 156 kejadian dari 17 partisipan uji. Skor model sudah tersimpan di `model/app/app_data`, jadi sensor, data mentah, dan pelatihan ulang tidak diperlukan.

**1. Siapkan Python 3.10.** Unduh dari [python.org](https://www.python.org/downloads/) bila belum ada, lalu periksa:

```powershell
py -3.10 --version
```

**2. Unduh kode dan buka folder dasbor:**

```powershell
git clone https://github.com/fitranmei/KlasifikasiCognitiveLoad.git
```

```powershell
cd KlasifikasiCognitiveLoad/model/app
```

Tanpa Git, pilih **Code > Download ZIP** di halaman GitHub, ekstrak, lalu buka folder `model/app` di terminal.

**3. Pasang pustaka.** Cukup dilakukan sekali dan memerlukan internet:

```powershell
py -3.10 -m venv .venv
```

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**4. Jalankan simulasi:**

```powershell
.\Jalankan_Dasbor.cmd
```

Berkas ini juga dapat diklik dua kali dari File Explorer. Peluncur memeriksa paket data dahulu, lalu menyalakan dasbor.

**5. Buka http://127.0.0.1:8508** di peramban. Biarkan terminal tetap terbuka selama simulasi dipakai. Tekan Ctrl+C di terminal untuk berhenti.

**6. Coba satu kejadian:**

1. Buka tab **Simulasi**, lalu pilih contoh **Overload**.
2. Tekan **Berikutnya** untuk mengikuti keputusan model dari potongan rekaman, pengenalan jeda, penentuan beban, hingga perbandingan dengan kenyataan.
3. Buka tab **Penjelasan model** untuk melihat fitur yang paling berpengaruh menurut TreeSHAP.
4. Buka tab **Hasil keseluruhan** untuk melihat matriks kebingungan seluruh kejadian.

Jika muncul pesan bahwa porta 8508 sudah dipakai, jalankan dengan porta lain dari folder `model/app`, lalu buka http://127.0.0.1:8510:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py --server.port 8510
```

Di Linux atau macOS, buat lingkungan dengan `python3.10 -m venv .venv`, lalu ganti `.venv\Scripts\python.exe` menjadi `.venv/bin/python`. Jalankan `app.py` langsung seperti perintah di atas. Contoh kejadian lain tersedia di [panduan dasbor](model/app/README.md).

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
