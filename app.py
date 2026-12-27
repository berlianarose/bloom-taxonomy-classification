"""Dashboard Streamlit: Klasifikasi Tingkat Kognitif Soal (Multi-Task Learning).
Letakkan file ini sejajar dengan folder data_split, gambar, laporan, dan model.
"""
import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
LAPORAN = BASE / "laporan"
MODEL_DIR = BASE / "model"

MODELS = ["RNN", "LSTM", "DistilBERT"]
TASKS = {
    "bloom_level": ["L1", "L2", "L3", "L4", "L5", "L6"],
    "difficulty": ["Easy", "Medium", "Hard"],
}
BLOOM_INFO = [
    ("L1", "Remember (Mengingat)", "Mengingat kembali fakta, istilah, konsep dasar, atau jawaban tanpa harus memahaminya.", "Define, list, recall, state, identify"),
    ("L2", "Understand (Memahami)", "Menjelaskan ide atau konsep dengan kalimat sendiri, merangkum, atau menafsirkan.", "Explain, summarize, classify, describe"),
    ("L3", "Apply (Menerapkan)", "Menggunakan informasi atau konsep dalam situasi atau masalah baru.", "Apply, demonstrate, solve, use, illustrate"),
    ("L4", "Analyze (Menganalisis)", "Memecah informasi menjadi bagian-bagian untuk melihat hubungan atau struktur.", "Analyze, compare, contrast, differentiate"),
    ("L5", "Evaluate (Mengevaluasi)", "Memberikan penilaian atau keputusan berdasarkan kriteria dan bukti tertentu.", "Evaluate, judge, justify, critique, assess"),
    ("L6", "Create (Mencipta)", "Menghasilkan ide, produk, rancangan, atau sudut pandang baru dari berbagai elemen.", "Design, create, construct, formulate, develop"),
]
BLOOM_NAMES = {kode: nama for kode, nama, _, _ in BLOOM_INFO}

st.set_page_config(
    page_title="Klasifikasi Taksonomi Bloom",
    layout="wide",
)

# ---------------- Styling Minimalis & Profesional ----------------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.9rem 1.1rem;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.8rem;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.6rem;
        font-weight: 700;
        color: #0f172a;
    }
    .subtitle {
        color: #64748b;
        font-size: 0.98rem;
        margin-bottom: 1.25rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def baca_csv(path, **kwargs):
    return pd.read_csv(path, **kwargs)


@st.cache_data
def baca_ringkasan():
    return json.loads((BASE / "ringkasan_eksperimen.json").read_text(encoding="utf-8"))


@st.cache_data
def baca_data_test():
    for nama in MODELS:
        path = LAPORAN / f"{nama}_prediksi_test.csv"
        if path.exists():
            df = pd.read_csv(path)
            kolom = [k for k in ["question", "bloom_level", "difficulty"] if k in df.columns]
            return df[kolom].drop_duplicates(subset=["question"]).reset_index(drop=True)
    return pd.DataFrame()


# ---------------- Model (arsitektur sesuai notebook proyek) ----------------
@st.cache_resource
def muat_model(nama):
    import torch
    import torch.nn as nn

    cfg = baca_ringkasan()["config"]
    n_bloom, n_diff = len(TASKS["bloom_level"]), len(TASKS["difficulty"])
    shared_dim, dropout = cfg["shared_dim"], cfg["dropout"]

    if nama == "DistilBERT":
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR / "distilbert_tokenizer")
        bert_cfg = AutoConfig.from_pretrained(MODEL_DIR / "distilbert_config")

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = AutoModel.from_config(bert_cfg)
                self.shared = nn.Sequential(
                    nn.Dropout(dropout),
                    nn.Linear(bert_cfg.dim, shared_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
                self.bloom_head = nn.Linear(shared_dim, n_bloom)
                self.diff_head = nn.Linear(shared_dim, n_diff)

            def forward(self, input_ids, attention_mask):
                out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
                h = self.shared(out.last_hidden_state[:, 0])
                return self.bloom_head(h), self.diff_head(h)

        def siapkan(teks):
            max_len = cfg["distilbert"]["max_length"]
            enc = tokenizer(teks, truncation=True, max_length=max_len, return_tensors="pt")
            return {k: enc[k] for k in ("input_ids", "attention_mask")}
    else:
        vocab = json.loads((MODEL_DIR / "vocab.json").read_text(encoding="utf-8"))
        cell = nn.RNN if nama == "RNN" else nn.LSTM

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(len(vocab), cfg["embed_dim"], padding_idx=0)
                self.encoder = cell(
                    cfg["embed_dim"], cfg["hidden_dim"], batch_first=True, bidirectional=True
                )
                self.shared = nn.Sequential(
                    nn.Dropout(dropout),
                    nn.Linear(cfg["hidden_dim"] * 2, shared_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
                self.bloom_head = nn.Linear(shared_dim, n_bloom)
                self.diff_head = nn.Linear(shared_dim, n_diff)

            def forward(self, input_ids):
                out, _ = self.encoder(self.embedding(input_ids))
                h = self.shared(out.mean(1))
                return self.bloom_head(h), self.diff_head(h)

        def siapkan(teks):
            token = re.findall(r"[a-z0-9]+|[^\sa-z0-9]", teks.lower())
            return {"input_ids": torch.tensor([[vocab.get(t, 1) for t in token] or [1]])}

    model = Net()

    if nama == "DistilBERT":
        from huggingface_hub import hf_hub_download

        bobot_path = hf_hub_download(
            repo_id="roseanne04/bloom-distilbert",
            filename="DistilBERT.pt"
        )
    else:
        bobot_path = MODEL_DIR / f"{nama}.pt"

    bobot = torch.load(bobot_path, map_location="cpu", weights_only=True)
    model.load_state_dict(bobot)
    model.eval()
    return model, siapkan


def prediksi(nama, teks):
    import torch

    model, siapkan = muat_model(nama)
    with torch.no_grad():
        keluaran = model(**siapkan(teks))
    return {
        task: pd.Series(torch.softmax(logit, 1)[0].tolist(), index=TASKS[task])
        for task, logit in zip(TASKS, keluaran)
    }


def urutkan_model(df, col="model"):
    """Memastikan urutan selalu RNN -> LSTM -> DistilBERT."""
    df = df[df[col].isin(MODELS)].copy()
    df[col] = pd.Categorical(df[col], categories=MODELS, ordered=True)
    return df.sort_values(col)


# ---------------- Header & Navigasi Tab ----------------
st.title("Klasifikasi Tingkat Kognitif Soal")
st.markdown(
    '<div class="subtitle">Multi-Task Learning untuk memprediksi level Taksonomi Bloom '
    '(L1–L6) dan tingkat kesulitan soal (Easy, Medium, Hard) menggunakan RNN, LSTM, dan DistilBERT.</div>',
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs([
    "Beranda & Dataset",
    "Perbandingan Model",
    "Detail Evaluasi",
    "Demo Interaktif",
])

# ---------------- Tab 1: Beranda & Dataset ----------------
with tab1:
    st.subheader("Tentang Proyek")
    st.markdown(
        """
        Proyek ini menerapkan pendekatan **Multi-Task Learning (MTL)** pada bidang *Natural Language Processing (NLP)*
        untuk mengklasifikasikan pertanyaan berbahasa Inggris secara otomatis ke dalam dua target sekaligus dalam satu model:
        1. **Level Kognitif (`bloom_level`)**: 6 tingkat berdasarkan Taksonomi Bloom Revisi (L1 sampai L6).
        2. **Tingkat Kesulitan (`difficulty`)**: 3 tingkat kesulitan soal (*Easy*, *Medium*, dan *Hard*).

        Ketiga arsitektur yang dibandingkan secara berurutan adalah **RNN**, **LSTM**, dan **DistilBERT**
        menggunakan pembagian data (*train*, *validation*, dan *test*) yang sama agar evaluasi bersifat adil.
        """
    )

    st.subheader("Kategori Taksonomi Bloom")
    df_bloom_info = pd.DataFrame(
        BLOOM_INFO,
        columns=["Kode", "Tingkatan", "Deskripsi", "Contoh Kata Kerja"],
    )
    st.dataframe(df_bloom_info, hide_index=True, use_container_width=True)

    st.markdown("---")
    st.subheader("Ringkasan Dataset")
    data = baca_ringkasan()["data"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Soal", f"{data['total']:,}")
    c2.metric("Data Train", f"{data['train']:,}")
    c3.metric("Data Validation", f"{data['val']:,}")
    c4.metric("Data Test", f"{data['test']:,}")

    st.warning(
        "**Catatan keterbatasan dataset:** Satu pola kalimat dalam dataset dapat memiliki 2–3 label "
        "`bloom_level` yang berbeda sehingga akurasi Bloom tertahan di sekitar 40%. Sebaliknya, "
        "label `difficulty` sangat terikat pada pola kalimat sehingga skor mendekati 100% mencerminkan struktur data."
    )

    cross = baca_csv(LAPORAN / "crosstab_bloom_difficulty.csv", index_col=0)
    left, right = st.columns(2)
    with left:
        st.write("Distribusi tingkat kognitif (`bloom_level`)")
        st.bar_chart(cross.sum(axis=1), x_label="Bloom Level", y_label="Jumlah Soal", color="#1e3a8a")
    with right:
        st.write("Distribusi tingkat kesulitan (`difficulty`)")
        st.bar_chart(
            cross.sum(axis=0).reindex(TASKS["difficulty"]),
            x_label="Difficulty",
            y_label="Jumlah Soal",
            sort=False,
            color="#334155",
        )

    st.write("Matriks `bloom_level` vs `difficulty`")
    st.dataframe(cross, use_container_width=True)

# ---------------- Tab 2: Perbandingan Model ----------------
with tab2:
    st.subheader("Perbandingan Model pada Data Test")
    st.caption("Urutan model: RNN, LSTM, dan DistilBERT. Seluruh metrik evaluasi ditampilkan langsung.")

    comp_path = LAPORAN / "perbandingan_model.csv"
    if comp_path.exists():
        df = baca_csv(comp_path)
        metrik_cols = [c for c in ["accuracy", "precision_macro", "recall_macro", "f1_macro"] if c in df.columns]

        for task in TASKS:
            judul_task = "Bloom Level (L1–L6)" if task == "bloom_level" else "Difficulty (Easy, Medium, Hard)"
            st.markdown(f"### Target: {judul_task}")

            bagian = urutkan_model(df[df["target"] == task]).set_index("model")
            tampil = bagian[metrik_cols]

            col_tbl, col_cht = st.columns([1.15, 1])
            with col_tbl:
                st.caption("Tabel Metrik Lengkap")
                st.dataframe(
                    tampil.style.format("{:.4f}", na_rep="-"),
                    use_container_width=True,
                )
            with col_cht:
                st.caption("Perbandingan Seluruh Metrik")
                st.bar_chart(tampil, sort=False)

            st.markdown("---")
    else:
        st.info("File laporan/perbandingan_model.csv belum tersedia.")

# ---------------- Tab 3: Detail Evaluasi ----------------
with tab3:
    st.subheader("Detail Evaluasi per Model")
    st.caption("Menampilkan kurva pelatihan, confusion matrix, dan laporan klasifikasi secara berurutan: RNN, LSTM, dan DistilBERT.")

    for nama_detail in MODELS:
        st.markdown(f"## Model: {nama_detail}")

        hist_path = LAPORAN / f"{nama_detail}_history.csv"
        if hist_path.exists():
            st.caption("Riwayat Training")
            riwayat = baca_csv(hist_path).set_index("epoch")
            kiri, kanan = st.columns(2)
            with kiri:
                st.write("Loss (Train vs Validation)")
                st.line_chart(riwayat[["train_loss", "val_loss"]])
            with kanan:
                st.write("Validation Macro F1")
                st.line_chart(riwayat[["val_f1_bloom", "val_f1_difficulty"]])

        st.caption("Confusion Matrix (baris = label asli, kolom = prediksi)")
        for kolom, task in zip(st.columns(2), TASKS):
            cm_path = LAPORAN / f"{nama_detail}_{task}_cm.csv"
            if cm_path.exists():
                with kolom:
                    st.markdown(f"**{task}**")
                    cm = baca_csv(cm_path, index_col=0)
                    persen = cm.div(cm.sum(axis=1).clip(lower=1), axis=0)
                    warna = lambda v: (
                        f"background-color: rgba(30, 58, 138, {v * 0.85:.2f}); "
                        f"color: {'white' if v > 0.55 else '#0f172a'}"
                    )
                    st.dataframe(
                        cm.style.apply(lambda _: persen.map(warna), axis=None),
                        use_container_width=True,
                    )
                    rpt_path = LAPORAN / f"{nama_detail}_{task}_report.txt"
                    if rpt_path.exists():
                        with st.expander(f"Classification Report — {nama_detail} ({task})"):
                            st.code(rpt_path.read_text(encoding="utf-8"))

        pred_path = LAPORAN / f"{nama_detail}_prediksi_test.csv"
        if pred_path.exists():
            with st.expander(f"Sampel Prediksi Data Test — {nama_detail}"):
                pred = baca_csv(pred_path)
                st.caption(f"Menampilkan {min(len(pred), 100):,} dari {len(pred):,} baris")
                st.dataframe(pred.head(100), hide_index=True, use_container_width=True)

        st.markdown("---")

# ---------------- Tab 4: Demo Interaktif ----------------
with tab4:
    st.subheader("Klasifikasi Soal: Termasuk Bloom Level Mana dan Bagaimana Tingkat Kesulitannya?")
    st.caption(
        "Masukkan pertanyaan berbahasa Inggris atau pilih sampel dari data pengujian untuk melihat "
        "hasil prediksi dari RNN, LSTM, dan DistilBERT secara bersamaan."
    )

    tab_manual, tab_sampel = st.tabs(["Input Teks Manual", "Sampel Data Testing"])

    question = ""
    label_asli = None

    with tab_manual:
        teks_manual = st.text_area(
            "Tulis pertanyaan (Bahasa Inggris)",
            placeholder="Contoh: What evidence would be required to evaluate chemical bonding?",
            value="What is a common example of behavioral psychology?",
            height=110,
            key="input_manual",
        )
        tombol_manual = st.button("Analisis dengan Semua Model", type="primary", key="btn_manual")

    with tab_sampel:
        df_test = baca_data_test()
        tombol_sampel = False
        if df_test.empty:
            st.error("File data testing (laporan/*_prediksi_test.csv) tidak ditemukan.")
        else:
            col_s1, col_s2 = st.columns([3, 1])
            with col_s1:
                filter_kata = st.text_input("Cari kata kunci pada data testing (opsional)", "")
            df_filtered = (
                df_test[df_test["question"].str.contains(filter_kata, case=False, regex=False)]
                if filter_kata
                else df_test
            )
            with col_s2:
                st.write("")
                st.write("")
                if st.button("Acak Sampel", use_container_width=True) and len(df_filtered) > 0:
                    st.session_state["idx_test"] = int(df_filtered.sample(1).index[0])

            if df_filtered.empty:
                st.warning("Tidak ada soal yang cocok dengan kata kunci tersebut.")
            else:
                daftar_idx = df_filtered.index.tolist()
                default_pos = (
                    daftar_idx.index(st.session_state["idx_test"])
                    if st.session_state.get("idx_test") in daftar_idx
                    else 0
                )
                idx_pilih = st.selectbox(
                    f"Pilih Soal Pengujian ({len(daftar_idx):,} tersedia)",
                    daftar_idx,
                    index=default_pos,
                    format_func=lambda i: (
                        df_test.loc[i, "question"][:110]
                        + ("..." if len(df_test.loc[i, "question"]) > 110 else "")
                    ),
                )
                baris = df_test.loc[idx_pilih]
                teks_sampel = baris["question"]
                label_asli_sampel = {
                    "bloom_level": baris.get("bloom_level"),
                    "difficulty": baris.get("difficulty"),
                }
                st.markdown(f"**Soal terpilih:**\n> {teks_sampel}")
                st.caption(
                    f"Label asli — Bloom Level: **{label_asli_sampel['bloom_level']}** | "
                    f"Difficulty: **{label_asli_sampel['difficulty']}**"
                )
                tombol_sampel = st.button("Analisis dengan Semua Model", type="primary", key="btn_sampel")

    # Tentukan teks yang diprediksi
    jalankan = False
    if tombol_manual:
        question = teks_manual
        label_asli = None
        jalankan = True
    elif tombol_sampel and not df_test.empty and not df_filtered.empty:
        question = teks_sampel
        label_asli = label_asli_sampel
        jalankan = True

    if jalankan:
        if not question.strip():
            st.error("Teks soal masih kosong.")
        else:
            available = [m for m in MODELS if (MODEL_DIR / f"{m}.pt").exists()]
            if not available:
                st.error("File model (.pt) tidak ditemukan di folder model/.")
            else:
                teks_bersih = " ".join(question.split())
                outputs = {}
                with st.spinner("Menjalankan inferensi pada RNN, LSTM, dan DistilBERT..."):
                    for name in available:
                        try:
                            outputs[name] = prediksi(name, teks_bersih)
                        except Exception as e:
                            st.error(f"Gagal memuat {name}: {e}")

                if outputs:
                    st.markdown("---")
                    st.subheader("Ringkasan Hasil Prediksi")
                    baris_ringkasan = []
                    for name in available:
                        if name not in outputs:
                            continue
                        p_b = outputs[name]["bloom_level"]
                        p_d = outputs[name]["difficulty"]
                        row = {
                            "Model": name,
                            "Bloom Level": f"{p_b.idxmax()} ({BLOOM_NAMES[p_b.idxmax()]})",
                            "Confidence Bloom": f"{p_b.max():.2%}",
                            "Difficulty": p_d.idxmax(),
                            "Confidence Difficulty": f"{p_d.max():.2%}",
                        }
                        if label_asli and label_asli.get("bloom_level"):
                            row["Status Bloom"] = (
                                "Sesuai" if p_b.idxmax() == label_asli["bloom_level"]
                                else f"Asli: {label_asli['bloom_level']}"
                            )
                        if label_asli and label_asli.get("difficulty"):
                            row["Status Difficulty"] = (
                                "Sesuai" if p_d.idxmax() == label_asli["difficulty"]
                                else f"Asli: {label_asli['difficulty']}"
                            )
                        baris_ringkasan.append(row)

                    st.dataframe(pd.DataFrame(baris_ringkasan), hide_index=True, use_container_width=True)

                    st.markdown("#### Detail Probabilitas per Model")
                    for name in available:
                        if name not in outputs:
                            continue
                        st.markdown(f"**{name}**")
                        col_b, col_d = st.columns(2)
                        with col_b:
                            p_bloom = outputs[name]["bloom_level"]
                            idx_b = p_bloom.idxmax()
                            st.progress(float(p_bloom[idx_b]), text=f"Bloom: {idx_b} ({p_bloom[idx_b]:.2%})")
                            st.dataframe(
                                pd.DataFrame({
                                    "Level": TASKS["bloom_level"],
                                    "Nama": [BLOOM_NAMES[x] for x in TASKS["bloom_level"]],
                                    "Probabilitas": [float(p_bloom[x]) for x in TASKS["bloom_level"]],
                                })
                                .sort_values("Probabilitas", ascending=False)
                                .style.format({"Probabilitas": "{:.4f}"}),
                                hide_index=True,
                                use_container_width=True,
                            )
                        with col_d:
                            p_diff = outputs[name]["difficulty"]
                            idx_d = p_diff.idxmax()
                            st.progress(float(p_diff[idx_d]), text=f"Difficulty: {idx_d} ({p_diff[idx_d]:.2%})")
                            st.dataframe(
                                pd.DataFrame({
                                    "Difficulty": TASKS["difficulty"],
                                    "Probabilitas": [float(p_diff[x]) for x in TASKS["difficulty"]],
                                })
                                .sort_values("Probabilitas", ascending=False)
                                .style.format({"Probabilitas": "{:.4f}"}),
                                hide_index=True,
                                use_container_width=True,
                            )
                        st.markdown("---")