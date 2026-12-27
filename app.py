import json
import re
from pathlib import Path
from lime.lime_text import LimeTextExplainer

import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from huggingface_hub import snapshot_download

BASE = Path(__file__).resolve().parent
BEST_MODELS = BASE / "best_models"
COMPARISON = BASE / "comparison"
DATA_DIR = BASE / "data"
RUNS_DIR = BASE / "runs"

# Repo Hugging Face tempat model DistilBERT (atau semua model) disimpan
HF_REPO_ID = "roseanne04/bloom-distilbert"

MODELS = [
    ("rnn", "RNN"),
    ("lstm", "LSTM"),
    ("distilbert", "DistilBERT"),
]
MODEL_NAMES = [label for _, label in MODELS]
TASKS = {
    "bloom": ["L1", "L2", "L3", "L4", "L5", "L6"],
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

EXPERIMENT_INFO = [
    ("E1", "Baseline", "Teks pertanyaan saja tanpa metadata dan tanpa penanganan imbalance tambahan."),
    ("E2", "Class Weighting", "Menambahkan pembobotan kelas (class weight) pada fungsi loss untuk menangani ketidakseimbangan label."),
    ("E3", "Oversampling / Augmentasi", "Menyeimbangkan distribusi kelas pada data latih sebelum pelatihan model."),
    ("E4", "Metadata Input", "Menambahkan fitur metadata (subject, topic, question_type) bersama teks pertanyaan."),
    ("E5", "Final (Metadata + Tuning)", "Kombinasi metadata dan penyesuaian hyperparameter terbaik (dipilih berdasarkan Validation Macro F1)."),
]

# Nilai unik default dari questions.csv (langsung tampil meski CSV tidak ada / cache lama)
DEFAULT_METADATA = {
    "subject": [
        "Accounting",
        "Artificial Intelligence",
        "Biology",
        "Chemistry",
        "Computer Science",
        "Economics",
        "Geography",
        "History",
        "Mathematics",
        "Physics",
        "Psychology",
    ],
    "topic": [
        "European history",
        "Indian history",
        "Indian independence",
        "Python programming",
        "SQL",
        "agriculture",
        "algorithms",
        "ancient civilizations",
        "artificial intelligence",
        "atomic structure",
        "auditing",
        "balance sheet",
        "behavioral psychology",
        "biotechnology",
        "calculus",
        "cash flow",
        "cell biology",
        "chemical bonding",
        "chemical equilibrium",
        "chemical reactions",
        "climate",
        "cognitive psychology",
        "colonialism",
        "computer networks",
        "computer vision",
        "cost accounting",
        "cybersecurity",
        "data structures",
        "database management",
        "deep learning",
        "demand and supply",
        "depreciation",
        "developmental psychology",
        "differential equations",
        "discrete mathematics",
        "ecology",
        "economic growth",
        "electrochemistry",
        "electromagnetism",
        "emotion",
        "energy",
        "environmental geography",
        "evolution",
        "expert systems",
        "financial accounting",
        "financial statements",
        "fiscal policy",
        "fluid mechanics",
        "generative AI",
        "genetics",
        "geometry",
        "gravitation",
        "human behavior",
        "human physiology",
        "immunology",
        "industrial revolution",
        "inflation",
        "inorganic chemistry",
        "international trade",
        "journal entries",
        "learning theories",
        "ledger",
        "linear algebra",
        "machine learning",
        "macroeconomics",
        "market structures",
        "matrices",
        "mechanics",
        "medieval history",
        "memory",
        "microbiology",
        "microeconomics",
        "modern history",
        "molecular biology",
        "monetary policy",
        "motion",
        "motivation",
        "mountains",
        "natural language processing",
        "natural resources",
        "neural networks",
        "number theory",
        "oceanography",
        "operating systems",
        "optics",
        "organic chemistry",
        "periodic table",
        "personality",
        "physical chemistry",
        "physical geography",
        "plant biology",
        "political history",
        "population geography",
        "probability",
        "quantum physics",
        "reinforcement learning",
        "rivers",
        "robotics",
        "social psychology",
        "software engineering",
        "solutions",
        "statistics",
        "thermodynamics",
        "trial balance",
        "trigonometry",
        "unemployment",
        "urbanization",
        "waves",
        "web development",
        "world wars",
    ],
    "question_type": [
        "Analytical",
        "Application",
        "Case Study",
        "Comparison",
        "Conceptual",
        "Definition",
        "Design",
        "Evaluation",
        "Recall",
    ],
}

TOKEN_RE = re.compile(r"\[sep\]|\w+|[^\w\s]")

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


# ---------------- Helper Model ----------------
def encode_text(text: str, stoi: dict, max_len: int = 128):
    ids = [stoi.get(t, 1) for t in TOKEN_RE.findall(str(text).lower())][:max_len]
    return ids or [1]


def build_input_text(
    question: str,
    use_extras: bool = False,
    subject: str = "",
    topic: str = "",
    question_type: str = "",
) -> str:
    q = str(question).strip()
    if not use_extras:
        return q
    subj = str(subject).strip() or "unknown"
    top = str(topic).strip() or "unknown"
    qtype = str(question_type).strip() or "unknown"
    return f"subject: {subj} ; topic: {top} ; question type: {qtype} [SEP] {q}"


class RecurrentClassifier(nn.Module):
    def __init__(self, kind: str, vocab_size: int, n_classes: int, embed_dim: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        rnn_cls = nn.RNN if kind == "rnn" else nn.LSTM
        self.encoder = rnn_cls(
            embed_dim, hidden, layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden * 4, n_classes)

    def forward(self, input_ids, attention_mask):
        lengths = attention_mask.sum(1).cpu()
        x = self.dropout(self.embedding(input_ids))
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = pad_packed_sequence(self.encoder(packed)[0], batch_first=True, total_length=input_ids.size(1))
        mask = attention_mask.unsqueeze(-1).bool()
        mean = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        mx = out.masked_fill(~mask, -1e4).max(1).values
        return self.head(self.dropout(torch.cat([mean, mx], dim=1)))


def _load_cfg(folder: Path) -> dict:
    for p in [folder / "config.json", folder.parent / "config.json"]:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return {}


def _cari_folder_model_lokal(task: str, model_key: str):
    """Mencari model di runs/<task>/<model_key>/E5 atau best_models/<task>."""
    kandidat = [
        RUNS_DIR / task / model_key / "E5",
        BEST_MODELS / task / model_key,
        BEST_MODELS / task,
    ]
    for folder in kandidat:
        if not folder.exists():
            continue
        cfg = _load_cfg(folder)
        cfg_model = str(cfg.get("model", "")).lower()
        if cfg_model == model_key or folder.name.lower() == model_key:
            return folder
        weight_dir = folder / "model" if (folder / "model").is_dir() else folder
        if model_key == "distilbert" and (
            (weight_dir / "model.safetensors").exists() or (weight_dir / "pytorch_model.bin").exists()
        ):
            return folder
        if model_key in ("rnn", "lstm") and (weight_dir / "model.pt").exists() and cfg_model == model_key:
            return folder
    return None


@st.cache_resource
def muat_model(task: str, model_key: str):
    local_dir = _cari_folder_model_lokal(task, model_key)

    # ---- Jika DistilBERT ----
    if model_key == "distilbert":
        weight_dir = None
        cfg = {}
        if local_dir is not None:
            cfg = _load_cfg(local_dir)
            cand = local_dir / "model" if (local_dir / "model").is_dir() else local_dir
            if (cand / "model.safetensors").exists() or (cand / "pytorch_model.bin").exists():
                weight_dir = cand

        # Fallback: unduh dari Hugging Face Hub
        if weight_dir is None:
            try:
                downloaded = snapshot_download(
                    repo_id=HF_REPO_ID,
                    allow_patterns=[f"{task}/*", f"{task}/distilbert/*"],
                )
                dl_root = Path(downloaded)
                for cand in [
                    dl_root / task / "distilbert" / "model",
                    dl_root / task / "distilbert",
                    dl_root / task / "model",
                    dl_root / task,
                ]:
                    if (cand / "config.json").exists():
                        weight_dir = cand
                        cfg = _load_cfg(cand.parent) or _load_cfg(cand)
                        break
            except Exception:
                return None

        if weight_dir is None:
            return None

        tokenizer = AutoTokenizer.from_pretrained(str(weight_dir))
        model = AutoModelForSequenceClassification.from_pretrained(str(weight_dir))
        model.eval()
        labels = cfg.get("labels", [])
        if not labels and hasattr(model.config, "id2label"):
            labels = [model.config.id2label[i] for i in sorted(model.config.id2label.keys())]

        return {
            "type": "transformer",
            "model": model,
            "tokenizer": tokenizer,
            "labels": labels or TASKS[task],
            "use_extras": bool(cfg.get("use_extras", False)),
            "max_len": int(cfg.get("max_len", 128)),
        }

    # ---- Jika RNN / LSTM ----
    if local_dir is None:
        return None
    cfg = _load_cfg(local_dir)
    weight_dir = local_dir / "model" if (local_dir / "model").is_dir() else local_dir
    pt_path = weight_dir / "model.pt"
    vocab_path = weight_dir / "vocab.json"
    if not vocab_path.exists():
        vocab_path = local_dir / "vocab.json"
    if not pt_path.exists() or not vocab_path.exists():
        return None

    stoi = json.loads(vocab_path.read_text(encoding="utf-8"))
    labels = cfg.get("labels", TASKS[task])
    model = RecurrentClassifier(
        kind=cfg.get("model", model_key),
        vocab_size=len(stoi),
        n_classes=len(labels),
        embed_dim=int(cfg.get("embed_dim", 128)),
        hidden=int(cfg.get("hidden", 128)),
        layers=int(cfg.get("layers", 1)),
        dropout=float(cfg.get("dropout", 0.3)),
    )
    model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
    model.eval()

    return {
        "type": "recurrent",
        "model": model,
        "stoi": stoi,
        "labels": labels,
        "use_extras": bool(cfg.get("use_extras", False)),
        "max_len": int(cfg.get("max_len", 128)),
    }


def prediksi(bundle: dict, question: str, subject: str = "", topic: str = "", question_type: str = ""):
    text = build_input_text(question, bundle["use_extras"], subject, topic, question_type)
    with torch.no_grad():
        if bundle["type"] == "recurrent":
            ids = encode_text(text, bundle["stoi"], bundle["max_len"])
            input_ids = torch.tensor([ids], dtype=torch.long)
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)
            logits = bundle["model"](input_ids, attention_mask)
        else:
            enc = bundle["tokenizer"](
                text, return_tensors="pt", truncation=True, padding=True, max_length=bundle["max_len"]
            )
            logits = bundle["model"](**enc).logits
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    return pd.Series(probs, index=bundle["labels"])


def jalankan_lime(bundle: dict, question: str, subject: str = "", topic: str = "", question_type: str = "", num_samples: int = 100):
    """Menjalankan LIME Text Explainer untuk label prediksi tertinggi (top_labels=1)."""
    explainer = LimeTextExplainer(class_names=bundle["labels"])

    def predict_proba_batch(texts):
        hasil = []
        for t in texts:
            probs = prediksi(bundle, t, subject, topic, question_type)
            hasil.append(probs.values)
        return pd.DataFrame(hasil).to_numpy()

    exp = explainer.explain_instance(
        text_instance=question,
        classifier_fn=predict_proba_batch,
        num_features=6,
        num_samples=num_samples,
        top_labels=1,
    )
    top_label_idx = exp.top_labels[0]
    top_label_name = bundle["labels"][top_label_idx]
    bobot_kata = exp.as_list(label=top_label_idx)
    return top_label_name, bobot_kata


def render_highlight_kalimat(question: str, bobot_kata: list) -> str:
    """Membuat tampilan kalimat dengan highlight warna hijau (mendukung) / merah (melemahkan)."""
    peta_bobot = {kata.lower(): skor for kata, skor in bobot_kata}
    hasil_html = []
    for token in question.split():
        kunci = re.sub(r"[^\w]", "", token).lower()
        skor = peta_bobot.get(kunci, 0.0)
        if skor > 0.005:
            hasil_html.append(
                f'<span style="background-color:#dcfce7; color:#166534; padding:2px 6px; '
                f'border-radius:4px; font-weight:600;">{token}</span>'
            )
        elif skor < -0.005:
            hasil_html.append(
                f'<span style="background-color:#fee2e2; color:#991b1b; padding:2px 6px; '
                f'border-radius:4px; font-weight:600;">{token}</span>'
            )
        else:
            hasil_html.append(token)
    return (
        '<div style="line-height:1.9; font-size:0.98rem; padding:0.75rem 1rem; '
        'border:1px solid #e2e8f0; border-radius:8px; background:#f8fafc; margin-bottom:0.6rem;">'
        f'{" ".join(hasil_html)}</div>'
    )


@st.cache_data
def baca_csv(path, **kwargs):
    return pd.read_csv(path, **kwargs)


@st.cache_data
def baca_global_config():
    p = BASE / "global_config.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


@st.cache_data
def baca_data_test():
    if DATA_DIR.exists():
        for name in ["test.csv", "test_clean.csv", "test_split.csv"]:
            p = DATA_DIR / name
            if p.exists():
                return pd.read_csv(p).reset_index(drop=True)
        csvs = sorted(DATA_DIR.glob("*test*.csv"))
        if csvs:
            return pd.read_csv(csvs[0]).reset_index(drop=True)
    return pd.DataFrame()


@st.cache_data
def baca_opsi_metadata():
    """Mengambil nilai unik subject, topic, dan question_type dari dataset CSV."""
    kandidat_file = [
        BASE / "questions.csv",
        DATA_DIR / "questions.csv",
        DATA_DIR / "train.csv",
        DATA_DIR / "val.csv",
        DATA_DIR / "test.csv",
    ]
    opsi = {k: set(v) for k, v in DEFAULT_METADATA.items()}

    for p in kandidat_file:
        if not p.exists():
            continue
        try:
            df_tmp = pd.read_csv(p, usecols=lambda c: c in opsi)
            for col in opsi:
                if col in df_tmp.columns:
                    nilai = (
                        df_tmp[col]
                        .dropna()
                        .astype(str)
                        .str.strip()
                    )
                    opsi[col].update(v for v in nilai.unique() if v)
        except Exception:
            continue

    return {k: sorted(v) for k, v in opsi.items()}


def urutkan_model(df, col="model"):
    order_map = {k: lbl for k, lbl in MODELS}
    df = df.copy()
    df[col] = df[col].astype(str).str.lower().map(lambda x: order_map.get(x, x))
    df = df[df[col].isin(MODEL_NAMES)]
    df[col] = pd.Categorical(df[col], categories=MODEL_NAMES, ordered=True)
    return df.sort_values(col)


def siapkan_kolom_eksperimen(df: pd.DataFrame, model_col: str) -> pd.DataFrame:
    """Memastikan kolom eksperimen (E1–E5) tersedia dan rapi untuk ditampilkan."""
    df = df.copy()
    cols_lower = {c.lower(): c for c in df.columns}
    exp_col = None
    for kandidat in ["experiment", "exp", "scenario", "run", "eksperimen", "variant"]:
        if kandidat in cols_lower:
            exp_col = cols_lower[kandidat]
            break

    if exp_col is not None:
        df["Eksperimen"] = df[exp_col].astype(str)
    else:
        # Fallback: beri label E1..En berurutan per model sesuai urutan baris di CSV
        df["Eksperimen"] = df.groupby(model_col, observed=True).cumcount().add(1).map(lambda n: f"E{n}")

    return df


# ---------------- Header & Navigasi Tab ----------------
st.title("Klasifikasi Tingkat Kognitif Soal")
st.markdown(
    '<div class="subtitle">Klasifikasi level Taksonomi Bloom '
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
        Proyek ini menerapkan pendekatan *Natural Language Processing (NLP)*
        untuk mengklasifikasikan pertanyaan berbahasa Inggris secara otomatis ke dalam dua target:
        1. **Level Kognitif (`bloom_level`)**: 6 tingkat berdasarkan Taksonomi Bloom Revisi (L1 sampai L6).
        2. **Tingkat Kesulitan (`difficulty`)**: 3 tingkat kesulitan soal (*Easy*, *Medium*, dan *Hard*).

        Ketiga arsitektur yang dibandingkan secara berurutan adalah **RNN**, **LSTM**, dan **DistilBERT**
        menggunakan pembagian data (*train*, *validation*, dan *test*) berbasis *template* agar evaluasi bebas dari *data leakage*.
        """
    )

    st.subheader("Skenario Eksperimen (E1–E5)")
    df_exp_info = pd.DataFrame(
        EXPERIMENT_INFO,
        columns=["Kode", "Nama Eksperimen", "Deskripsi"],
    )
    st.dataframe(df_exp_info, hide_index=True, use_container_width=True)

    st.subheader("Kategori Taksonomi Bloom")
    df_bloom_info = pd.DataFrame(
        BLOOM_INFO,
        columns=["Kode", "Tingkatan", "Deskripsi", "Contoh Kata Kerja"],
    )
    st.dataframe(df_bloom_info, hide_index=True, use_container_width=True)

    st.markdown("---")
    st.subheader("Ringkasan Dataset")
    df_test_info = baca_data_test()

    # Sesuaikan dengan nama file di folder data/
    train_path = DATA_DIR / "bloom_train.csv"
    val_path = DATA_DIR / "bloom_val.csv"
    test_path = DATA_DIR / "bloom_test.csv"

    total_train = len(pd.read_csv(train_path)) if train_path.exists() else 0
    total_val = len(pd.read_csv(val_path)) if val_path.exists() else 0
    total_test = len(pd.read_csv(test_path)) if test_path.exists() else len(df_test_info)
    total_all = total_train + total_val + total_test

    if total_all > 0:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Soal", f"{total_all:,}")
        c2.metric("Data Train", f"{total_train:,}")
        c3.metric("Data Validation", f"{total_val:,}")
        c4.metric("Data Test", f"{total_test:,}")

    st.warning(
        "**Catatan metodologi & dataset:** Pembagian data menggunakan *template-based split* "
        "(sekitar 70% Train, 15% Validation, 15% Test) agar pola kalimat pada data uji tidak muncul di data latih. "
        "Selisih tipis jumlah baris antara Validation (`11,087`) dan Test (`11,061`) terjadi karena pengelompokan per template. "
        "Pada target `bloom_level`, satu pola kalimat dapat memiliki 2–3 label berbeda sehingga klasifikasi lebih menantang, "
        "sedangkan `difficulty` sangat terikat pada struktur kalimat sehingga skor tinggi mencerminkan pola dataset."
    )

    if not df_test_info.empty and {"bloom_level", "difficulty"}.issubset(df_test_info.columns):
        cross = pd.crosstab(df_test_info["bloom_level"], df_test_info["difficulty"])
        left, right = st.columns(2)
        with left:
            st.write("Distribusi tingkat kognitif (`bloom_level`)")
            st.bar_chart(cross.sum(axis=1), x_label="Bloom Level", y_label="Jumlah Soal", color="#1e3a8a")
        with right:
            st.write("Distribusi tingkat kesulitan (`difficulty`)")
            st.bar_chart(
                cross.sum(axis=0).reindex([c for c in TASKS["difficulty"] if c in cross.columns]),
                x_label="Difficulty",
                y_label="Jumlah Soal",
                sort=False,
                color="#334155",
            )
        st.write("Matriks `bloom_level` vs `difficulty`")
        st.dataframe(cross, use_container_width=True)

# ---------------- Tab 2: Perbandingan Model ----------------
with tab2:
    st.subheader("Perbandingan Model pada Data Test (E1–E5)")
    st.caption("Urutan model: RNN, LSTM, dan DistilBERT. Setiap baris mencantumkan kode eksperimen (E1–E5).")

    comp_path = COMPARISON / "all_results.csv"
    if comp_path.exists():
        df = baca_csv(comp_path)
        cols_lower = {c.lower(): c for c in df.columns}
        task_col = cols_lower.get("task")
        model_col = cols_lower.get("model")
        metrik_cols = [
            c for c in df.columns
            if c.lower() in {"accuracy", "precision_macro", "recall_macro", "f1_macro", "macro_f1", "test_accuracy", "test_f1_macro"}
        ]

        if task_col and model_col and metrik_cols:
            for task in TASKS:
                judul_task = "Bloom Level (L1–L6)" if task == "bloom" else "Difficulty (Easy, Medium, Hard)"
                st.markdown(f"### Target: {judul_task}")

                bagian = df[df[task_col].astype(str).str.lower() == task]
                if bagian.empty:
                    st.info(f"Belum ada data untuk task {task}.")
                    continue

                bagian = urutkan_model(bagian, col=model_col)
                bagian = siapkan_kolom_eksperimen(bagian, model_col=model_col)
                bagian = bagian.sort_values([model_col, "Eksperimen"], kind="stable")

                tampil_tbl = bagian[[model_col, "Eksperimen"] + metrik_cols].rename(
                    columns={model_col: "Model"}
                )
                format_map = {m: "{:.4f}" for m in metrik_cols}

                col_tbl, col_cht = st.columns([1.25, 1])
                with col_tbl:
                    st.caption("Tabel Metrik Lengkap (baris disorot = F1 Macro tertinggi)")
                    sort_col_name = (
                        cols_lower.get("f1_macro")
                        or cols_lower.get("macro_f1")
                        or cols_lower.get("test_f1_macro")
                        or metrik_cols[-1]
                    )
                    max_val = tampil_tbl[sort_col_name].max()
                    kandidat_max = tampil_tbl[tampil_tbl[sort_col_name] == max_val]

                    # Jika ada nilai seri, prioritaskan E5; selain itu ambil baris pertama
                    kandidat_e5 = kandidat_max[kandidat_max["Eksperimen"].astype(str) == "E5"]
                    best_idx = kandidat_e5.index[0] if not kandidat_e5.empty else kandidat_max.index[0]

                    def highlight_terbaik(row):
                        if row.name == best_idx:
                            return ["background-color: #e0f2fe; color: #0c4a6e; font-weight: 600"] * len(row)
                        return [""] * len(row)

                    st.dataframe(
                        tampil_tbl.style.apply(highlight_terbaik, axis=1).format(format_map, na_rep="-"),
                        use_container_width=True,
                        hide_index=True,
                    )
                with col_cht:
                    st.caption("Grafik Perbandingan (Model - Eksperimen)")
                    chart_df = bagian.copy()
                    chart_df["Label"] = chart_df[model_col].astype(str) + " - " + chart_df["Eksperimen"].astype(str)
                    chart_df = chart_df.set_index("Label")[metrik_cols]
                    st.bar_chart(chart_df, sort=False)

                st.markdown("---")
        else:
            st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("File comparison/all_results.csv belum tersedia.")

# ---------------- Tab 3: Detail Evaluasi ----------------
with tab3:
    st.subheader("Detail Evaluasi per Model")
    st.caption("Menampilkan confusion matrix dan laporan klasifikasi secara berurutan: RNN, LSTM, dan DistilBERT.")

    for key, nama_detail in MODELS:
        st.markdown(f"## Model: {nama_detail}")

        st.caption("Confusion Matrix (baris = label asli, kolom = prediksi)")
        for kolom, task in zip(st.columns(2), TASKS):
            folder = _cari_folder_model_lokal(task, key)
            cm_path = folder / "confusion_matrix_test.csv" if folder else None
            if cm_path and cm_path.exists():
                with kolom:
                    st.markdown(f"**{task}**")
                    cm = baca_csv(cm_path, index_col=0)
                    persen = cm.div(cm.sum(axis=1).clip(lower=1), axis=0)
                    warna = lambda v: (
                        f"background-color: rgba(30, 58, 138, {v * 0.85:.2f}); "
                        f"color: {'white' if v > 0.55 else '#0f172a'}"
                    )
                    st.dataframe(cm.style.apply(lambda _: persen.map(warna), axis=None), use_container_width=True)
                    rpt_path = folder / "classification_report_test.csv"
                    if rpt_path.exists():
                        with st.expander(f"Classification Report — {nama_detail} ({task})"):
                            st.dataframe(baca_csv(rpt_path, index_col=0), use_container_width=True)

        pred_path = (folder / "test_predictions.csv") if folder else None
        if pred_path and pred_path.exists():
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

    question, subject, topic, question_type, label_asli = "", "", "", "", None
    opsi_meta = baca_opsi_metadata()

    with tab_manual:
        teks_manual = st.text_area(
            "Tulis pertanyaan (Bahasa Inggris)",
            placeholder="Contoh: What evidence would be required to evaluate chemical bonding?",
            value="What is a common example of behavioral psychology?",
            height=110,
            key="input_manual",
        )
        m1, m2, m3 = st.columns(3)
        subj_manual = m1.selectbox(
            "Subject (opsional)",
            options=[""] + opsi_meta["subject"],
            format_func=lambda x: "(Tidak dipilih)" if x == "" else x,
            key="subj_manual",
        )
        topic_manual = m2.selectbox(
            "Topic (opsional)",
            options=[""] + opsi_meta["topic"],
            format_func=lambda x: "(Tidak dipilih)" if x == "" else x,
            key="topic_manual",
        )
        qtype_manual = m3.selectbox(
            "Question Type (opsional)",
            options=[""] + opsi_meta["question_type"],
            format_func=lambda x: "(Tidak dipilih)" if x == "" else x,
            key="qtype_manual",
        )
        tombol_manual = st.button("Analisis dengan Semua Model", type="primary", key="btn_manual")

    with tab_sampel:
        df_test = baca_data_test()
        tombol_sampel = False
        if df_test.empty:
            st.error("File data testing tidak ditemukan di folder data/.")
        else:
            q_col = "question" if "question" in df_test.columns else df_test.columns[0]
            col_s1, col_s2 = st.columns([3, 1])
            with col_s1:
                filter_kata = st.text_input("Cari kata kunci pada data testing (opsional)", "")
            df_filtered = (
                df_test[df_test[q_col].astype(str).str.contains(filter_kata, case=False, regex=False)]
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
                        str(df_test.loc[i, q_col])[:110]
                        + ("..." if len(str(df_test.loc[i, q_col])) > 110 else "")
                    ),
                )
                baris = df_test.loc[idx_pilih]
                teks_sampel = str(baris[q_col])
                subj_sampel = str(baris.get("subject", ""))
                topic_sampel = str(baris.get("topic", ""))
                qtype_sampel = str(baris.get("question_type", ""))
                label_asli_sampel = {
                    "bloom": baris.get("bloom_level"),
                    "difficulty": baris.get("difficulty"),
                }
                st.markdown(f"**Soal terpilih:**\n> {teks_sampel}")
                st.caption(
                    f"Label asli — Bloom Level: **{label_asli_sampel['bloom']}** | "
                    f"Difficulty: **{label_asli_sampel['difficulty']}**"
                )
                tombol_sampel = st.button("Analisis dengan Semua Model", type="primary", key="btn_sampel")

    jalankan = False
    if tombol_manual:
        question, subject, topic, question_type, label_asli, jalankan = (
            teks_manual, subj_manual, topic_manual, qtype_manual, None, True
        )
    elif tombol_sampel and not df_test.empty and not df_filtered.empty:
        question, subject, topic, question_type, label_asli, jalankan = (
            teks_sampel, subj_sampel, topic_sampel, qtype_sampel, label_asli_sampel, True
        )

    if jalankan:
        if not question.strip():
            st.error("Teks soal masih kosong.")
        else:
            outputs = {}
            with st.spinner("Menjalankan inferensi pada RNN, LSTM, dan DistilBERT..."):
                for key, name in MODELS:
                    outputs[name] = {}
                    for task in TASKS:
                        bundle = muat_model(task, key)
                        if bundle is None:
                            continue
                        try:
                            outputs[name][task] = prediksi(bundle, question, subject, topic, question_type)
                        except Exception as e:
                            st.error(f"Gagal memprediksi {name} ({task}): {e}")

            if not any(outputs.values()):
                st.error("Model belum ditemukan. Pastikan folder runs/ atau best_models/ tersedia, atau repo Hugging Face sudah terisi.")
            else:
                st.markdown("---")
                st.subheader("Ringkasan Hasil Prediksi")
                baris_ringkasan = []
                for _, name in MODELS:
                    if not outputs.get(name):
                        continue
                    row = {"Model": name}
                    if "bloom" in outputs[name]:
                        p_b = outputs[name]["bloom"]
                        row["Bloom Level"] = f"{p_b.idxmax()} ({BLOOM_NAMES.get(p_b.idxmax(), p_b.idxmax())})"
                        row["Confidence Bloom"] = f"{p_b.max():.2%}"
                        if label_asli and label_asli.get("bloom"):
                            row["Status Bloom"] = (
                                "Sesuai" if p_b.idxmax() == label_asli["bloom"]
                                else f"Asli: {label_asli['bloom']}"
                            )
                    if "difficulty" in outputs[name]:
                        p_d = outputs[name]["difficulty"]
                        row["Difficulty"] = p_d.idxmax()
                        row["Confidence Difficulty"] = f"{p_d.max():.2%}"
                        if label_asli and label_asli.get("difficulty"):
                            row["Status Difficulty"] = (
                                "Sesuai" if p_d.idxmax() == label_asli["difficulty"]
                                else f"Asli: {label_asli['difficulty']}"
                            )
                    baris_ringkasan.append(row)

                if baris_ringkasan:
                    st.dataframe(pd.DataFrame(baris_ringkasan), hide_index=True, use_container_width=True)

                st.markdown("#### Detail Probabilitas per Model")
                for _, name in MODELS:
                    if not outputs.get(name):
                        continue
                    st.markdown(f"**{name}**")
                    col_b, col_d = st.columns(2)
                    if "bloom" in outputs[name]:
                        p_bloom = outputs[name]["bloom"]
                        idx_b = p_bloom.idxmax()
                        with col_b:
                            st.progress(float(p_bloom[idx_b]), text=f"Bloom: {idx_b} ({p_bloom[idx_b]:.2%})")
                            st.dataframe(
                                pd.DataFrame({
                                    "Level": list(p_bloom.index),
                                    "Nama": [BLOOM_NAMES.get(x, x) for x in p_bloom.index],
                                    "Probabilitas": [float(v) for v in p_bloom.values],
                                })
                                .sort_values("Probabilitas", ascending=False)
                                .style.format({"Probabilitas": "{:.4f}"}),
                                hide_index=True,
                                use_container_width=True,
                            )
                    if "difficulty" in outputs[name]:
                        p_diff = outputs[name]["difficulty"]
                        idx_d = p_diff.idxmax()
                        with col_d:
                            st.progress(float(p_diff[idx_d]), text=f"Difficulty: {idx_d} ({p_diff[idx_d]:.2%})")
                            st.dataframe(
                                pd.DataFrame({
                                    "Difficulty": list(p_diff.index),
                                    "Probabilitas": [float(v) for v in p_diff.values],
                                })
                                .sort_values("Probabilitas", ascending=False)
                                .style.format({"Probabilitas": "{:.4f}"}),
                                hide_index=True,
                                use_container_width=True,
                            )
                    st.markdown("---")

                # ---------------- Penjelasan Model (XAI - LIME) untuk Ketiga Model ----------------
                st.markdown("#### Penjelasan Model (XAI - LIME)")
                st.caption(
                    "Hijau berarti kata tersebut mendukung hasil prediksi utama model. "
                    "Merah berarti kata tersebut menarik prediksi menjauh dari hasil utama. "
                    "Ditampilkan berurutan untuk RNN, LSTM, dan DistilBERT."
                )

                for key, name in MODELS:
                    if not outputs.get(name):
                        continue
                    st.markdown(f"**Model: {name}**")
                    col_x1, col_x2 = st.columns(2)
                    for col_x, task_x, judul_x in [
                        (col_x1, "bloom", "Bloom Level"),
                        (col_x2, "difficulty", "Difficulty"),
                    ]:
                        if task_x in outputs[name]:
                            with col_x:
                                with st.spinner(f"Menghitung penjelasan LIME untuk {name} ({judul_x})..."):
                                    bundle_x = muat_model(task_x, key)
                                    label_utama, bobot_kata = jalankan_lime(
                                        bundle_x, question, subject, topic, question_type
                                    )
                                    st.markdown(f"*{judul_x} — Prediksi Utama:* **{label_utama}**")
                                    st.markdown(
                                        render_highlight_kalimat(question, bobot_kata),
                                        unsafe_allow_html=True,
                                    )
                                    df_lime = pd.DataFrame(
                                        [
                                            {
                                                "Kata": kata,
                                                "Pengaruh": "Mendukung" if skor > 0.005 else ("Melemahkan" if skor < -0.005 else "Netral"),
                                                "Skor": skor,
                                            }
                                            for kata, skor in bobot_kata
                                        ]
                                    )
                                    st.dataframe(
                                        df_lime.style.format({"Skor": "{:+.4f}"}),
                                        hide_index=True,
                                        use_container_width=True,
                                    )
                    st.markdown("---")