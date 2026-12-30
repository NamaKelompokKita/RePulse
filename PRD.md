# Product Requirements Document (PRD) — RePulse

## 1. Ringkasan Produk & Konteks Tugas
- **Nama Produk:** RePulse — Hotel Booking Risk Prediction
- **Tujuan:** Aplikasi AI berbasis *Supervised Machine Learning* (Python) untuk memprediksi probabilitas pembatalan reservasi hotel (*Risk Score*), menghitung estimasi pendapatan yang terancam hilang (*Revenue at Risk*), dan memberikan rekomendasi tindakan pencegahan otomatis bagi manajemen hotel.
- **Target Pengguna:** Hotel dan *Hotel Revenue Manager* (pasar B2B *hospitality*).
- **Pembagian Tim (2 Orang):**
  - **Anggota 1 (ML, App & Deploy — menggunakan Claude Code):** Implementasi *pipeline* data, pelatihan & evaluasi 3 model, pembuatan aplikasi Streamlit, dan *deploy* ke Streamlit Community Cloud.
  - **Anggota 2 (PPT & Dokumentasi):** Penyusunan dek presentasi 5 menit (besok) dan dokumen laporan final (deadline UAS) menggunakan angka & grafik dari folder `outputs/`.

---

## 2. Problem Context & Urgency (Rubrik 1)
- **Masalah:** Tingkat pembatalan reservasi hotel sangat tinggi, terutama dari kanal *Online Travel Agency* (OTA) dengan rata-rata pembatalan ~21,8% (bahkan hingga 31%–42% di beberapa OTA besar), lebih dari dua kali lipat dibanding *direct booking* (~10,6%).
- **Urgensi:** Pembatalan mendadak mengakibatkan kamar kosong tak terjual (*spoilage*), memaksa hotel melakukan diskon *last-minute* yang merusak *Average Daily Rate* (ADR) dan *Revenue per Available Room* (RevPAR).
- **Solusi:** Mendeteksi reservasi berisiko tinggi sejak awal agar *revenue manager* bisa melakukan intervensi terukur (konfirmasi pra-kedatangan, pengetatan deposit, atau *controlled overbooking*) dengan memprioritaskan reservasi yang memiliki *Revenue at Risk* terbesar.

---

## 3. Data & Pre-processing Contract (Rubrik 2)
- **Sumber Data (Sekunder — Lokal dari Chat/Folder):** File dataset Kaggle (*Hotel Booking Demand Dataset*, Antonio et al., 2019) sudah diunduh dan dikirimkan ke developer/AI via chat atau ditaruh di folder proyek.
  - **Instruksi untuk AI/Developer:** JANGAN mengunduh ulang via Kaggle API. Baca langsung file CSV lokal yang diberikan (deteksi otomatis file `hotel_bookings.csv` atau file `.csv` dataset hotel di root/chat/folder `data/`, lalu pastikan tersimpan di `data/hotel_bookings.csv`).
- **Target Variabel:** `is_canceled` (`0` = Tidak Batal, `1` = Batal).
- **Aturan Wajib Anti-*Data Leakage*:**
  - **WAJIB BUANG** kolom `reservation_status` dan `reservation_status_date` sebelum pemodelan karena mengandung informasi masa depan setelah kejadian.
- **Pembersihan Data (*Cleaning*):**
  - Isi *missing values*: `children` → `0`, `country` → `'Unknown'`, `agent` → `0`, `company` → `0`.
  - Hapus baris tidak valid: `adr < 0`, total tamu (`adults + children + babies`) `== 0`, atau `total_nights == 0`.
- **Feature Engineering:**
  - `total_nights = stays_in_weekend_nights + stays_in_week_nights`
  - `estimated_revenue = adr * total_nights`
  - `room_mismatch = (reserved_room_type != assigned_room_type).astype(int)`
  - `has_agent = (agent > 0).astype(int)` (menggantikan ID mentah `agent` agar tidak membuat ratusan kolom *one-hot*).
- **Seleksi Fitur Bersih (Agar Model Cepat, Tidak Overfit, & Sinkron dengan Form Demo Streamlit):**
  - **Numerik (10 fitur):** `lead_time`, `adr`, `total_nights`, `adults`, `children`, `previous_cancellations`, `previous_bookings_not_canceled`, `booking_changes`, `days_in_waiting_list`, `total_of_special_requests`.
  - **Biner (3 fitur):** `is_repeated_guest`, `room_mismatch`, `has_agent`.
  - **Kategorikal (5 fitur):** `hotel`, `meal`, `market_segment`, `deposit_type`, `customer_type`.
  - *(Catatan: Kolom ber-kardinalitas tinggi seperti `country` atau `arrival_date_year` tidak dipakai di form prediksi agar model ringan, stabil untuk `GaussianNB`, dan mudah didemokan).*
- **Pre-processing Pipeline (`sklearn.compose.ColumnTransformer`):**
  - Fitur numerik: `StandardScaler()` (WAJIB untuk Logistic Regression dan SVM).
  - Fitur kategorikal: `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` (matriks *dense* aman karena fitur kategorikal sudah dikurasi dan langsung kompatibel dengan `GaussianNB`).
- **Pembagian Data (*Data Split*):**
  - *Stratified Train/Test Split* **80:20** (`test_size=0.2, stratify=y, random_state=42`).

---

## 4. Method & Hard Constraints Algoritma (Rubrik 3)
- **BATASAN KERAS (WAJIB DIPATUHI):**
  - **DILARANG** menggunakan Random Forest, Decision Tree, XGBoost, LightGBM, CatBoost, atau Deep Learning/Neural Network (belum dipelajari di mata kuliah).
- **Wajib Latih & Bandingkan 3 Algoritma Supervised Classification:**
  1. **Logistic Regression:** `LogisticRegression(max_iter=1000, random_state=42)`
  2. **Naive Bayes:** `GaussianNB()`
  3. **SVM (Support Vector Machine):** `CalibratedClassifierCV(LinearSVC(random_state=42, dual='auto'), cv=3)`
     - *Catatan teknis kritis:* WAJIB pakai `LinearSVC` + `CalibratedClassifierCV` agar pelatihan pada ~95.000 baris selesai dalam <15 detik dan mendukung `predict_proba()`. **JANGAN** pakai `SVC(kernel='rbf', probability=True)` karena akan *hang* terlalu lama.
- **Aturan Pemilihan Model Pemenang (untuk Deploy):**
  - Pilih **1 model terbaik** secara otomatis berdasarkan **F1-Score tertinggi** pada *test set* (jika seri, pilih **ROC-AUC** tertinggi).
  - Simpan keseluruhan `sklearn.pipeline.Pipeline` (termasuk `ColumnTransformer` + model pemenang) ke `models/best_model.joblib`. Pastikan ukuran file < 5 MB.

---

## 5. Logika Bisnis & Ambang Risiko (Kontrak Bersama Code & PPT)
Rumus dan kategori berikut WAJIB identik di aplikasi Streamlit maupun di slide PPT:
- **Risk Score (%):** `P(Cancel) × 100` (diambil dari `model.predict_proba(X)[:, 1]`).
- **Expected Revenue at Risk:**
  $$\text{Revenue at Risk} = P(\text{Cancel}) \times \text{ADR} \times \text{Total Nights}$$
- **Risk Tiers & Rekomendasi Aksi Otomatis:**
  - **Low Risk (`0% – 39.9%`):** Pemantauan standar; kirim pengingat *check-in* otomatis H-3.
  - **Medium Risk (`40% – 69.9%`):** Kirim pesan konfirmasi pra-kedatangan dan tawarkan insentif komitmen (mis. *early check-in* / *welcome drink*).
  - **High Risk (`70% – 100%`):** Wajib verifikasi deposit/jaminan kartu atau masukkan ke kuota *controlled overbooking*.

---

## 6. Evaluasi & Output Dokumentasi Wajib (Rubrik 4 & Aturan UAS)
Skrip `src/train.py` WAJIB menghasilkan dan menyimpan aset berikut ke folder `outputs/` agar langsung bisa dipakai di PPT besok dan dokumentasi UAS:
1. `outputs/metrics_summary.json`: Berisi `Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`, dan nilai Confusion Matrix (`TN, FP, FN, TP`) untuk ketiga model, nama model pemenang, serta agregasi `total_revenue_at_risk` pada *test set*.
2. `outputs/execution_log.txt`: Log eksekusi lengkap dari terminal (jumlah baris sebelum/sesudah *cleaning*, proporsi kelas, *classification report* ketiga model, kesimpulan evaluasi *"Is it good enough?"*, dan 5 contoh hasil prediksi *Risk Score* & *Revenue at Risk*).
3. `outputs/confusion_matrices.png`: Gambar Confusion Matrix 3 model berdampingan (resolusi tajam, siap tempel di PPT).
4. `outputs/model_comparison.png`: Grafik batang perbandingan Accuracy, Precision, Recall, dan F1-Score ketiga model.
5. `outputs/top_risk_factors.png`: Grafik Top 10 koefisien fitur paling berpengaruh dari Logistic Regression / Linear SVM.
6. `data/sample_bookings.csv`: 50 baris sampel bersih yang diekspor otomatis dari *test set* (tanpa kolom target `is_canceled`) untuk tombol demo 1-klik di aplikasi Streamlit.

---

## 7. Spesifikasi Aplikasi Web Streamlit (`app.py`) & Deploy (Rubrik 5)
Aplikasi menggunakan framework **Streamlit** + **scikit-learn** (tanpa perlu *starter template* eksternal), ringan, bersih, dan memiliki **3 Tab Utama**:
- **Tab 1 — Single Booking Risk Predictor:**
  - Form input untuk fitur utama reservasi (dengan nilai *default* realistis).
  - Output langsung: **Risk Score (%)**, badge kategori (**Low / Medium / High**), **Estimasi Revenue at Risk ($)**, dan kotak **Rekomendasi Aksi Pencegahan**.
- **Tab 2 — Batch Risk Audit (CSV):**
  - Menyediakan tombol **"Load Sample Data (50 Bookings)"** agar demo besok bisa 1 klik tanpa ribet cari file, plus fitur *Upload CSV*.
  - Menampilkan 3 KPI utama (*Total Bookings*, *High-Risk Bookings*, *Total Revenue at Risk*) dan tabel reservasi yang diurutkan dari *Revenue at Risk* tertinggi beserta rekomendasi aksinya.
- **Tab 3 — Model Evaluation & Insights:**
  - Menampilkan tabel perbandingan metrik dari `outputs/metrics_summary.json`, jawaban singkat *"Is it good enough?"*, serta menampilkan langsung 3 grafik PNG (`confusion_matrices.png`, `model_comparison.png`, `top_risk_factors.png`).
- **Target Deploy:** **Streamlit Community Cloud** (`share.streamlit.io`).
  - Pastikan `data/hotel_bookings.csv` masuk ke `.gitignore` (jangan di-*push* ke GitHub). Yang di-*push* hanya kode, `models/best_model.joblib`, `data/sample_bookings.csv`, `outputs/*`, dan `requirements.txt`.

---

## 8. Definition of Done (Checklist Verifikasi Sebelum Selesai)
- [ ] `python src/train.py` berjalan mulus tanpa error menggunakan file CSV lokal (< 60 detik).
- [ ] Tidak ada *data leakage* (`reservation_status` & `reservation_status_date` sudah dibuang).
- [ ] Hanya menggunakan **Logistic Regression, Naive Bayes, dan Linear SVM** (0 Random Forest / XGBoost).
- [ ] Seluruh file di `outputs/` dan `models/best_model.joblib` (< 5 MB) serta `data/sample_bookings.csv` berhasil dibuat.
- [ ] `streamlit run app.py` berjalan lancar di lokal pada ketiga tab tanpa *exception*.
- [ ] File `metrics_summary.json` dan gambar di `outputs/` dikirim ke Anggota 2 untuk dimasukkan ke PPT presentasi.
