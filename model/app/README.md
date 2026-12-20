# Sistem Simulasi Klasifikasi Beban Kognitif

Dasbor Streamlit untuk menelusuri hasil uji antarpartisipan. Seluruh tab membaca satu [paket data berkode samaran](app_data/manifest.json), sehingga sensor dan pelatihan ulang tidak diperlukan.

## Menjalankan di Windows

Siapkan lingkungan Python 3.10 sekali saja dari folder ini.

```cmd
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Setelah itu klik dua kali `Jalankan_Dasbor.cmd`, lalu buka http://127.0.0.1:8508. Tekan Ctrl+C di terminal untuk berhenti.

## Urutan demonstrasi

1. Buka **Simulasi** dan pilih **Overload**. Pilihan partisipan, kejadian, dan penyaring berada di bagian atas tab ini. Skor dan ambang selalu ditampilkan di bawah kartu. Pada P01 · E09, 9 dari 57 potongan ditandai jeda. Tekan **Berikutnya** tiga kali. Skor 48 potongan yang diteruskan mencapai 0,710 dengan ambang 0,600. Skor episode lengkap 0,750 digunakan untuk evaluasi tahap kedua secara terpisah.
2. Pilih **Dikira jeda**. Pada P06 · E02 tepat separuh potongan ditandai jeda. Tahap kedua dilewati. Buka kartu terakhir untuk melihat perbedaannya dengan catatan sesi. Pilih **Terlewat** untuk contoh P06 · E13 dengan skor 0,473 di bawah ambang 0,600.
3. Periksa **Hasil keseluruhan**. Baris menunjukkan acuan dan kolom menunjukkan prediksi. Pilih baris *Non-Overload* dan kolom *Overload* untuk menelusuri 15 kesalahan tersebut.
4. **Penjelasan model** menjelaskan kejadian yang dipilih pada tab Simulasi. Pada tab ini, pilih potongan tahap pertama. Orientasi kepala membantu mengenali jeda, sehingga dapat memengaruhi potongan yang diteruskan. Tahap kedua hanya memakai mata dan HRV. Kontribusi TreeSHAP tahap kedua merangkum episode lengkap sebelum penyaringan dan kalibrasi. Besarnya kontribusi menjelaskan perilaku model dan tidak membuktikan sebab beban kognitif.
5. **Detail teknis** memisahkan evaluasi 1.759 potongan tahap pertama, 126 episode lengkap tahap kedua, serta 156 keputusan tiga kelas.

P adalah kode partisipan, J adalah segmen jeda, dan E adalah episode pengerjaan. *Zero Load* merujuk pada fase tanpa tugas aktif dalam catatan CodeArrange. Satu potongan berlangsung 15 detik dengan pergeseran 5 detik. Garis grafik terputus saat terdapat celah waktu. Nilai 1–6 dan 7–10 berasal dari penilaian kesulitan peserta. Ambang model berasal dari validasi bagian dalam. Dasbor menerapkan aturan keputusan pada skor tersimpan. Sensor langsung dan pelatihan ulang tidak diperlukan.

## Pemeriksaan dan keterulangan

```cmd
.venv\Scripts\python.exe -B verify_data.py
.venv\Scripts\python.exe -B -m pytest tests -q -p no:cacheprovider
```

Pemeriksaan pertama mencocokkan nilai SHA-256, pemetaan, keputusan, dan metrik paket data. Skrip pembentuk paket tidak disertakan karena membaca data dengan identitas asli partisipan.
