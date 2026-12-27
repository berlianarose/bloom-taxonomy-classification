# Klasifikasi Tingkat Kognitif Soal (Taksonomi Bloom & Tingkat Kesulitan)

Aplikasi dashboard interaktif berbasis Streamlit untuk mengklasifikasikan pertanyaan berbahasa Inggris secara otomatis ke dalam dua target:
1. **Level Kognitif (`bloom_level`)**: 6 tingkatan Taksonomi Bloom Revisi (`L1`–`L6`).
2. **Tingkat Kesulitan (`difficulty`)**: 3 kelas (`Easy`, `Medium`, `Hard`).

Proyek ini membandingkan tiga arsitektur model secara berurutan: **RNN**, **LSTM**, dan **DistilBERT** menggunakan pembagian data berbasis *template* (*template-based split*) untuk mencegah *data leakage*.

## Kategori Taksonomi Bloom

| Kode | Tingkatan | Deskripsi |
| :--- | :--- | :--- |
| L1 | Remember (Mengingat) | Mengingat kembali fakta, istilah, konsep dasar, atau jawaban. |
| L2 | Understand (Memahami) | Menjelaskan ide atau konsep dengan kalimat sendiri, merangkum, atau menafsirkan. |
| L3 | Apply (Menerapkan) | Menggunakan informasi atau konsep dalam situasi atau masalah baru. |
| L4 | Analyze (Menganalisis) | Memecah informasi menjadi bagian-bagian untuk melihat hubungan atau struktur. |
| L5 | Evaluate (Mengevaluasi) | Memberikan penilaian atau keputusan berdasarkan kriteria dan bukti tertentu. |
| L6 | Create (Mencipta) | Menghasilkan ide, produk, rancangan, atau sudut pandang baru. |

## Skenario Eksperimen (E1–E5)

- **E1 — Baseline**: Teks pertanyaan saja tanpa metadata dan tanpa penanganan *imbalance* tambahan.
- **E2 — Class Weighting**: Menambahkan pembobotan kelas (*class weight*) pada fungsi *loss* untuk menangani ketidakseimbangan label.
- **E3 — Oversampling / Augmentasi**: Menyeimbangkan distribusi kelas pada data latih sebelum pelatihan model.
- **E4 — Metadata Input**: Menambahkan fitur metadata (`subject`, `topic`, `question_type`) bersama teks pertanyaan.
- **E5 — Final (Metadata + Tuning)**: Kombinasi metadata dan penyesuaian *hyperparameter* terbaik (dipilih berdasarkan Validation Macro F1).

## Catatan Keterbatasan Dataset

- **Bloom Level**: Satu pola kalimat (*template*) dalam dataset dapat memiliki 2–3 label `bloom_level` yang berbeda, sehingga terdapat batas atas teoritis akurasi dari teks semata (*template ceiling* ~0.403).
- **Difficulty**: Label tingkat kesulitan sangat konsisten per *template* (`1.000`), sehingga pengujian difokuskan pada kemampuan generalisasi model terhadap *template* baru.

## Penyimpanan Model

Bobot model berukuran besar tidak disimpan di repositori GitHub. Model DistilBERT (`bloom` dan `difficulty`) disimpan di Hugging Face Hub:
- **Repo Hugging Face**: `roseanne04/bloom-distilbert`

Aplikasi Streamlit akan otomatis memuat model dari folder lokal (`runs/` atau `best_models/`) jika tersedia, dan akan mengunduh dari Hugging Face Hub sebagai *fallback* untuk DistilBERT.

## Cara Menjalankan di Lokal

1. **Clone repositori**
   ```bash
   git clone https://github.com/berlianarose/bloom-taxonomy-classification.git
   cd bloom-taxonomy-classification
   ```

2. **Aktifkan virtual environment & install dependensi**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Jalankan dashboard Streamlit**
   ```bash
   streamlit run app.py
   ```

## Struktur Repositori

```text
bloom-taxonomy-classification/
├── comparison/          # Tabel ringkasan metrik evaluasi (all_results.csv)
├── data/                # Dataset split untuk pratinjau & sampel demo
├── app.py             # Kode utama dashboard Streamlit
├── requirements.txt     # Daftar dependensi Python
├── .gitignore
└── README.md
```