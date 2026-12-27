# Klasifikasi Tingkat Kognitif Soal (Taksonomi Bloom & Tingkat Kesulitan)

Dashboard interaktif berbasis Streamlit untuk mengklasifikasikan pertanyaan berbahasa Inggris secara otomatis ke dalam dua target:
1. **Level Kognitif (`bloom_level`)**: 6 tingkatan berdasarkan Taksonomi Bloom Revisi (`L1`–`L6`).
2. **Tingkat Kesulitan (`difficulty`)**: 3 kelas (`Easy`, `Medium`, `Hard`).

---

## 1. Project Description

### Latar Belakang
Penilaian kualitas soal secara manual berdasarkan Taksonomi Bloom dan tingkat kesulitan membutuhkan waktu dan rentan terhadap subjektivitas antar-penilai. Dengan pendekatan *Natural Language Processing (NLP)*, sistem dapat membantu mengklasifikasikan soal secara otomatis sekaligus memberikan penjelasan mengenai kata mana yang paling memengaruhi keputusan model melalui **Explainable AI (LIME)**.

### Tujuan Pengembangan
- Membangun dan membandingkan performa tiga arsitektur model NLP (**RNN**, **LSTM**, dan **DistilBERT**) untuk tugas klasifikasi *multitask* (`bloom_level` dan `difficulty`).
- Menerapkan *template-based split* untuk mencegah *data leakage* saat evaluasi model.
- Mengevaluasi pengaruh penanganan ketidakseimbangan kelas (*class weighting* dan *oversampling/augmentasi*), penambahan fitur metadata (`subject`, `topic`, `question_type`), serta *hyperparameter tuning* melalui skenario eksperimen **E1–E5**.
- Menyediakan aplikasi web interaktif dengan visualisasi metrik, *confusion matrix*, *input* data dinamis (manual dengan dropdown metadata maupun sampel data uji), dan interpretabilitas model menggunakan **LIME**.

---

## 2. Installation Steps

### Prasyarat
- Python 3.9+
- Git

### Langkah Instalasi & Menjalankan di Lokal
1. **Clone repositori**
   ```bash
   git clone https://github.com/berlianarose/bloom-taxonomy-classification.git
   cd bloom-taxonomy-classification
   ```

2. **Buat dan aktifkan virtual environment**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .venv\Scripts\activate
     ```
   - **Linux / macOS:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependensi**
   ```bash
   pip install -r requirements.txt
   ```

4. **Jalankan aplikasi Streamlit**
   ```bash
   streamlit run app.py
   ```
   Setelah dijalankan, buka browser di `http://localhost:8501`.

### Penyimpanan Model
Bobot model berukuran besar tidak disimpan di repositori GitHub. Model DistilBERT (`bloom` dan `difficulty`) disimpan di Hugging Face Hub:
- **Hugging Face Repo:** [`roseanne04/bloom-distilbert`](https://huggingface.co/roseanne04/bloom-distilbert)

Aplikasi akan otomatis memuat model dari folder lokal (`runs/` atau `best_models/`) jika tersedia, dan akan mengunduh dari Hugging Face Hub sebagai *fallback* untuk DistilBERT.

---

## 3. Model Description

Proyek ini membandingkan tiga arsitektur model secara berurutan pada dua target (`bloom_level` dan `difficulty`):

1. **RNN (Bidirectional Recurrent Neural Network)**
   Model *recurrent* dasar dengan *embedding layer*, *bidirectional* RNN, dan *mean + max pooling* sebelum lapisan klasifikasi. Berfungsi sebagai *baseline* arsitektur sekuensial.
2. **LSTM (Bidirectional Long Short-Term Memory)**
   Pengembangan dari RNN dengan mekanisme *gating* untuk menangkap ketergantungan konteks jarak jauh dalam kalimat pertanyaan dengan lebih baik.
3. **DistilBERT (`distilbert-base-uncased`)**
   Model berbasis *Transformer* hasil distilasi dari BERT yang di-*fine-tune* untuk klasifikasi teks. Model ini memiliki pemahaman konteks semantik paling kuat dibandingkan RNN dan LSTM.

### Skenario Eksperimen (E1–E5)

| Kode | Nama Eksperimen | Deskripsi |
| :--- | :--- | :--- |
| **E1** | Baseline | Teks pertanyaan saja tanpa metadata dan tanpa penanganan *imbalance* tambahan. |
| **E2** | Class Weighting | Menambahkan pembobotan kelas (*class weight*) pada fungsi *loss* untuk menangani ketidakseimbangan label. |
| **E3** | Oversampling / Augmentasi | Menyeimbangkan distribusi kelas pada data latih sebelum pelatihan model. |
| **E4** | Metadata Input | Menambahkan fitur metadata (`subject`, `topic`, `question_type`) bersama teks pertanyaan. |
| **E5** | Final (Metadata + Tuning) | Kombinasi metadata dan penyesuaian *hyperparameter* terbaik (dipilih berdasarkan Validation Macro F1). |

### Analisis Performa & Keterbatasan Dataset
- **Target `bloom_level` (L1–L6):** Satu pola kalimat (*template*) dalam dataset dapat memiliki 2–3 label `bloom_level` yang berbeda. Hal ini menyebabkan akurasi prediksi Bloom memiliki batas atas teoritis dari teks semata (*template ceiling* ~0.403), sehingga performa antar-model lebih menantang untuk ditingkatkan.
- **Target `difficulty` (Easy, Medium, Hard):** Label tingkat kesulitan sangat konsisten per *template* (`1.000`), sehingga skor evaluasi yang tinggi mencerminkan struktur pola kalimat pada dataset.

---

## 4. Results and Analysis

Seluruh hasil perbandingan metrik evaluasi (**Accuracy**, **Precision Macro**, **Recall Macro**, dan **F1 Macro**) untuk eksperimen **E1–E5** pada ketiga model (**RNN**, **LSTM**, dan **DistilBERT**) tersimpan di file `comparison/all_results.csv` dan ditampilkan secara interaktif di dalam dashboard:

- **Tab `Perbandingan Model`:** Menyajikan tabel metrik lengkap dan grafik batang perbandingan (`st.bar_chart`) untuk `Bloom Level` dan `Difficulty`.
- **Tab `Detail Evaluasi`:** Menyajikan *Confusion Matrix* dengan pewarnaan *heatmap*, *Classification Report*, serta sampel prediksi data uji.
- **Tab `Demo Interaktif`:** Menyajikan prediksi dari ketiga model sekaligus beserta tingkat *confidence* dan penjelasan **XAI (LIME)** yang menyoroti kata pendukung (hijau) dan kata pelemah (merah) prediksi utama.

*(Untuk memperbarui ringkasan angka pada tabel README, salin baris hasil akhir dari `comparison/all_results.csv` ke bagian ini.)*

---

## 5. Live Demo Link

Aplikasi web yang telah di-deploy dapat diakses melalui tautan berikut:

**[Buka Aplikasi Streamlit — Klasifikasi Taksonomi Bloom](https://bloom-taxonomy-classification-qznxx6u775vaxgd5fvsksx.streamlit.app/)**

---

## Struktur Repositori

```text
bloom-taxonomy-classification/
├── analysis/            # Hasil analisis pendukung
├── comparison/          # Tabel ringkasan metrik evaluasi (all_results.csv)
├── data/                # Dataset split untuk statistik & sampel demo
├── app.py               # Kode utama dashboard Streamlit (termasuk XAI LIME)
├── global_config.json   # Konfigurasi global eksperimen
├── requirements.txt     # Daftar dependensi Python
├── .gitignore
└── README.md
```