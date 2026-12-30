# RePulse — Hotel Booking Risk Prediction

Aplikasi Machine Learning berbasis Python (**Streamlit** + **scikit-learn**) untuk memprediksi risiko pembatalan reservasi hotel (*Risk Score*), mengestimasi potensi pendapatan yang terancam hilang (*Revenue at Risk*), dan memberikan rekomendasi tindakan pencegahan bagi *Hotel Revenue Manager*.

---

## Panduan Konteks untuk AI Coding Assistant (Claude Code)
Sebelum menulis atau mengubah kode apa pun, **baca `PRD.md` secara menyeluruh** dan patuhi aturan ketat berikut:
1. **Dataset Lokal (Diberikan User/Chat):** File dataset Kaggle (`hotel_bookings.csv`) sudah diunduh dan akan diberikan/dilampirkan langsung oleh user. **JANGAN** mengunduh lewat Kaggle API; cari file CSV hotel di direktori proyek atau path yang diberikan user, lalu letakkan/baca dari `data/hotel_bookings.csv`.
2. **Batasan Algoritma:** **HANYA** gunakan **Logistic Regression**, **Naive Bayes (`GaussianNB`)**, dan **SVM (`CalibratedClassifierCV(LinearSVC(...))`)**. **DILARANG** memakai Random Forest, Decision Tree, XGBoost, atau Deep Learning.
3. **Anti-Leakage:** Wajib membuang `reservation_status` dan `reservation_status_date` sebelum pemodelan.
4. **Satu Pipeline Terintegrasi:** Bungkus `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) dan model pemenang dalam 1 `sklearn.pipeline.Pipeline`, lalu simpan ke `models/best_model.joblib`.
5. **Output Otomatis untuk PPT & Dokumentasi:** Eksekusi `src/train.py` harus otomatis membuat seluruh file di folder `outputs/` (`metrics_summary.json`, `execution_log.txt`, dan 3 grafik `.png`) serta `data/sample_bookings.csv` untuk tombol demo di Streamlit.

---

## Struktur Direktori Proyek
```text
repulse/
├── PRD.md                       # Spesifikasi lengkap produk, fitur, & rubrik tugas
├── README.md                    # Panduan proyek & instruksi eksekusi
├── requirements.txt             # Dependensi Python ringan untuk Streamlit Cloud
├── .gitignore                   # Mengabaikan data/hotel_bookings.csv & .venv
├── data/
│   ├── hotel_bookings.csv       # Dataset lokal Kaggle (TIDAK di-push ke GitHub)
│   └── sample_bookings.csv      # 50 baris sampel test set (auto-generated untuk demo)
├── src/
│   ├── common.py                # Fitur & logika bisnis yang dipakai train.py dan app.py
│   └── train.py                 # Cleaning, preprocessing, training 3 model, evaluasi & export
├── models/
│   └── best_model.joblib        # Pipeline + model pemenang (< 5 MB)
├── outputs/
│   ├── execution_log.txt        # Log terminal lengkap untuk dokumentasi UAS
│   ├── metrics_summary.json     # Angka metrik final 3 model untuk PPT
│   ├── confusion_matrices.png   # Visualisasi Confusion Matrix 3 model
│   ├── model_comparison.png     # Grafik perbandingan Accuracy/Precision/Recall/F1
│   └── top_risk_factors.png     # Grafik Top 10 faktor pemicu pembatalan
└── app.py                       # Aplikasi web interaktif Streamlit (3 tab)
```

---

## Cara Menjalankan di Lokal

### 1. Instalasi Dependensi
Butuh **Python 3.12 atau 3.13**.
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Jalankan Training & Evaluasi 3 Model
Pastikan file Kaggle berada di `data/hotel_bookings.csv`, lalu jalankan:
```bash
python src/train.py
```
Skrip ini akan:
- Membersihkan data, membuang fitur *leakage*, melakukan *feature engineering* & *scaling*, serta *stratified split* 80:20.
- Melatih dan membandingkan **Logistic Regression**, **Gaussian Naive Bayes**, dan **Calibrated Linear SVM**.
- Memilih model terbaik berdasarkan **F1-Score**, menyimpannya ke `models/best_model.joblib`, dan mengekspor seluruh log & grafik ke `outputs/`.

### 3. Jalankan Aplikasi Web Streamlit
```bash
streamlit run app.py
```

---

## Panduan Deploy ke Streamlit Community Cloud
1. Pastikan `data/hotel_bookings.csv` sudah terdaftar di `.gitignore`.
2. Pastikan file `models/best_model.joblib`, `data/sample_bookings.csv`, seluruh isi `outputs/`, `app.py`, dan `requirements.txt` sudah di-*commit* dan di-*push* ke repositori GitHub publik.
3. Buka [share.streamlit.io](https://share.streamlit.io), klik **New app**, pilih repo GitHub ini, set main file path ke `app.py`, pilih **Python 3.13** di *Advanced settings*, lalu klik **Deploy**.

---

## Handoff untuk Presentasi & Dokumentasi UAS
Setelah `python src/train.py` selesai dijalankan, kirim file berikut ke rekan tim pembuat PPT:
- `outputs/metrics_summary.json` (angka final tabel evaluasi & total *Revenue at Risk*)
- `outputs/confusion_matrices.png`, `outputs/model_comparison.png`, dan `outputs/top_risk_factors.png`
- URL publik Streamlit Cloud setelah *deploy* berhasil
- Simpan `outputs/execution_log.txt`, `src/train.py`, dan `app.py` untuk dilampirkan di dokumen laporan UAS.
