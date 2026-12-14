# Prediksi Risiko Penyakit Jantung (Streamlit)

Aplikasi web interaktif berbasis **Streamlit** dalam Bahasa Indonesia untuk memprediksi risiko penyakit jantung menggunakan model terlatih `heart_disease_soft_voting_oversampling.joblib` (**Soft Voting + Random Oversampling** dengan model dasar XGBoost, Extra Trees, dan Random Forest).

> **Disclaimer:** Aplikasi ini hanya alat bantu edukasi dan skrining awal, **BUKAN** pengganti diagnosis dokter. Hasil prediksi tidak boleh dijadikan dasar keputusan medis. Selalu konsultasikan kondisi kesehatan Anda ke dokter atau tenaga medis profesional.

## Struktur File

- `app.py` — Aplikasi utama Streamlit.
- `heart_disease_soft_voting_oversampling.joblib` — Model terlatih beserta metadata (`threshold`, `feature_names`, `class_labels`).
- `requirements.txt` — Daftar library Python dengan versi yang di-pin agar kompatibel dengan model.
- `README.md` — Panduan menjalankan dan deployment.

## Cara Menjalankan Secara Lokal

1. Pastikan Python (disarankan Python 3.11–3.13) sudah terpasang.
2. Buat dan aktifkan virtual environment (opsional, namun disarankan):

   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. Instal dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Jalankan aplikasi Streamlit:

   ```bash
   streamlit run app.py
   ```

5. Buka URL lokal yang muncul di terminal (biasanya `http://localhost:8501`).

## Cara Deploy ke Streamlit Community Cloud

1. Unggah proyek ini (`app.py`, `requirements.txt`, `heart_disease_soft_voting_oversampling.joblib`, dan `README.md`) ke repository **GitHub**.
2. Buka [share.streamlit.io](https://share.streamlit.io/) lalu masuk menggunakan akun GitHub Anda.
3. Klik **Create app** / **New app**.
4. Pilih repository GitHub, branch (misalnya `main`), dan isi **Main file path** dengan `app.py`.
5. Klik **Deploy** dan tunggu proses instalasi dependencies dari `requirements.txt` selesai.
