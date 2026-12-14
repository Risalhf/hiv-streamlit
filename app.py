"""Aplikasi Streamlit: prediksi potensi risiko HIV (evaluasi 4 skenario)."""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)

st.set_page_config(page_title="Prediksi Risiko HIV", page_icon="🩺", layout="wide")


# ----------------------------------------------------------------------------
# Tema visual: Modern Healthcare (navy, teal, soft blue)
# Hanya mengubah tampilan; alur prediksi dan pemrosesan data tetap sama.
# ----------------------------------------------------------------------------
st.markdown("""
<style>
:root {
    --navy: #15324B;
    --navy-2: #214B63;
    --teal: #167D8D;
    --teal-dark: #125F70;
    --mint: #54B8A9;
    --ink: #243746;
    --muted: #647987;
    --line: #D8E6ED;
    --surface: #FFFFFF;
    --canvas: #F4F8FB;
    --soft-blue: #EAF3F8;
}

/* Latar dan lebar area utama */
[data-testid="stAppViewContainer"] {
    background: var(--canvas);
    color: var(--ink);
}
[data-testid="stHeader"] {
    background: rgba(244, 248, 251, 0.88);
}
.main .block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1480px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #E8F2F8 0%, #F5F9FC 100%);
    border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.6rem;
}
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: var(--navy) !important;
    font-weight: 750;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #526B7A;
}

/* Judul halaman dan hierarki teks */
h1 {
    color: var(--navy) !important;
    font-weight: 800 !important;
    letter-spacing: -0.035em;
    padding-bottom: 0.55rem;
}
h1::after {
    content: "";
    display: block;
    width: 76px;
    height: 5px;
    margin-top: 0.65rem;
    border-radius: 99px;
    background: linear-gradient(90deg, var(--teal), var(--mint));
}
h2, h3, h4 {
    color: var(--navy-2) !important;
    font-weight: 720 !important;
}
p, label, [data-testid="stCaptionContainer"] {
    color: var(--ink);
}
[data-testid="stCaptionContainer"] {
    color: var(--muted);
}

/* Tab navigasi */
button[data-baseweb="tab"] {
    color: #587080;
    font-weight: 650;
    border-radius: 9px 9px 0 0;
}
button[data-baseweb="tab"]:hover {
    color: var(--teal) !important;
    background: #EAF3F8;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--teal) !important;
    border-bottom-color: var(--teal) !important;
}

/* Kartu kelompok input */
[data-testid="stExpander"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 13px;
    box-shadow: 0 2px 10px rgba(21, 50, 75, 0.035);
    overflow: hidden;
}
[data-testid="stExpander"] summary {
    color: var(--navy-2);
    font-weight: 700;
    background: #F8FBFD;
}
[data-testid="stExpander"] summary:hover {
    color: var(--teal);
}

/* Input, dropdown, dan area unggah */
[data-baseweb="select"] > div,
[data-testid="stNumberInput"] > div,
[data-testid="stTextInput"] > div,
[data-testid="stFileUploader"] section {
    border-radius: 9px;
}
[data-baseweb="select"] > div:focus-within,
[data-testid="stNumberInput"] > div:focus-within,
[data-testid="stTextInput"] > div:focus-within {
    border-color: var(--teal) !important;
    box-shadow: 0 0 0 1px var(--teal);
}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background: var(--teal);
}

/* Tombol utama dan tombol unduh */
.stButton > button,
[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(135deg, var(--teal), #2196A3);
    color: #FFFFFF !important;
    border: 1px solid var(--teal);
    border-radius: 10px;
    font-weight: 700;
    transition: all 0.18s ease;
}
.stButton > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    background: var(--teal-dark);
    border-color: var(--teal-dark);
    color: #FFFFFF !important;
    box-shadow: 0 4px 12px rgba(22, 125, 141, 0.18);
}
[data-testid="stDownloadButton"] > button {
    background: #EAF3F8;
    color: var(--navy) !important;
    border: 1px solid #C9DDE7;
    border-radius: 10px;
    font-weight: 650;
}
[data-testid="stDownloadButton"] > button:hover {
    background: #DCECF3;
    border-color: var(--teal);
}

/* Kartu metrik */
[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-left: 4px solid var(--teal);
    border-radius: 12px;
    padding: 15px 17px;
    box-shadow: 0 3px 12px rgba(21, 50, 75, 0.045);
}
[data-testid="stMetricLabel"] {
    color: var(--muted);
    font-weight: 650;
}
[data-testid="stMetricValue"] {
    color: var(--navy);
    font-weight: 800;
}

/* Pesan informasi dan tabel */
[data-testid="stAlert"] {
    border-radius: 11px;
}
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    border: 1px solid var(--line);
    border-radius: 10px;
    overflow: hidden;
}
[data-testid="stProgress"] > div > div > div {
    background: linear-gradient(90deg, var(--teal), var(--mint));
}

/* Garis pemisah */
hr {
    border-color: var(--line);
}

/* Tampilan layar kecil */
@media (max-width: 768px) {
    .main .block-container {
        padding-top: 1.2rem;
        padding-left: 1rem;
        padding-right: 1rem;
    }
    h1 {
        font-size: 2rem !important;
    }
}
</style>
<style>
/* Arah visual yang lebih tegas: navy sidebar, hero gradient, dan section beraksen */
[data-testid="stSidebar"] {
    background: linear-gradient(165deg, #123047 0%, #174D60 58%, #167D8D 100%) !important;
    border-right: 0 !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: #F4FBFD !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #D2E7EC !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: #FFFFFF !important;
    border: 1px solid #B8D5DE !important;
}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background: #69D0C0 !important;
}
[data-testid="stSidebar"] [data-testid="stAlert"] {
    background: rgba(255,255,255,.12) !important;
    border: 1px solid rgba(255,255,255,.24) !important;
}
[data-testid="stSidebar"] [data-testid="stAlert"] p {
    color: #FFFFFF !important;
}

/* Header utama berupa panel gradasi, bukan judul polos */
.hero-banner {
    background: linear-gradient(118deg, #123047 0%, #176477 58%, #27A69A 100%);
    border-radius: 22px;
    padding: 30px 34px 27px;
    margin: 0 0 25px 0;
    color: #FFFFFF;
    box-shadow: 0 12px 28px rgba(18, 48, 71, .16);
    position: relative;
    overflow: hidden;
}
.hero-banner:after {
    content: "";
    position: absolute;
    width: 220px;
    height: 220px;
    right: -55px;
    top: -95px;
    border-radius: 50%;
    background: rgba(255,255,255,.10);
    box-shadow: 0 0 0 28px rgba(255,255,255,.055), 0 0 0 58px rgba(255,255,255,.035);
}
.hero-banner h1 {
    color: #FFFFFF !important;
    font-size: 2.35rem !important;
    margin: 0 0 9px 0 !important;
    padding: 0 !important;
    letter-spacing: -.035em;
    position: relative;
    z-index: 1;
}
.hero-banner h1:after { display: none !important; }
.hero-banner p {
    color: #E2F4F3 !important;
    margin: 0 !important;
    font-size: 1rem;
    position: relative;
    z-index: 1;
}
.hero-chip {
    display: inline-block;
    color: #E8FFFA;
    background: rgba(255,255,255,.16);
    border: 1px solid rgba(255,255,255,.25);
    border-radius: 999px;
    padding: 5px 11px;
    font-size: .76rem;
    font-weight: 700;
    letter-spacing: .04em;
    margin-bottom: 13px;
    position: relative;
    z-index: 1;
}

/* Judul kelompok input menjadi strip berwarna */
[data-testid="stExpander"] {
    border: 1px solid #C9DDE5 !important;
    border-radius: 15px !important;
    box-shadow: 0 5px 16px rgba(18,48,71,.055) !important;
    margin-bottom: 13px;
}
[data-testid="stExpander"] details summary {
    background: linear-gradient(90deg, #DDF1F0 0%, #EFF7FA 100%) !important;
    border-left: 5px solid #168A91 !important;
    padding: 13px 16px !important;
    color: #123D52 !important;
    font-weight: 750 !important;
}
[data-testid="stExpander"] details summary:hover {
    background: linear-gradient(90deg, #CDEAE7 0%, #E8F3F7 100%) !important;
}

/* Tab dibuat seperti navigasi kapsul */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid #D6E5EB;
}
.stTabs button[data-baseweb="tab"] {
    background: #E8F1F5;
    border: 1px solid #D5E4EA;
    border-radius: 10px 10px 0 0;
    padding: 10px 16px;
}
.stTabs button[data-baseweb="tab"][aria-selected="true"] {
    background: #D8EFEC !important;
    color: #126B73 !important;
    border: 1px solid #B8DDD7 !important;
    border-bottom: 3px solid #168A91 !important;
}

/* Tombol aksi lebih menonjol */
[data-testid="stFormSubmitButton"] > button {
    min-height: 3rem;
    font-size: 1rem;
    letter-spacing: .01em;
    box-shadow: 0 5px 14px rgba(22,125,141,.20);
}

/* Kartu info dan metrik lebih berwarna */
[data-testid="stAlert"] {
    border-radius: 13px !important;
}
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #FFFFFF 0%, #EAF5F7 100%) !important;
    border: 1px solid #CFE3E8 !important;
    border-top: 4px solid #168A91 !important;
}
</style>
""", unsafe_allow_html=True)


BASE = Path(__file__).parent
FOLDER_MODEL = BASE / "models"
FILE_METRIK = BASE / "data" / "metrik_utama.csv"
ALGORITMA = ["LightGBM", "CatBoost", "XGBoost"]

# ----------------------------------------------------------------------------
# Deskripsi skenario
# ----------------------------------------------------------------------------
SKENARIO = {
    "s3": {"kode": "S3", "judul": "Skenario 3: balancing di pipeline + tuning (direkomendasikan)",
           "ket": "Data dibagi dulu, balancing hanya pada data latih di setiap fold, hiperparameter "
                  "di-tuning dengan GridSearchCV. Alur paling bersih dari kebocoran data."},
    "s2": {"kode": "S2", "judul": "Skenario 2: SMOTE di dalam pipeline",
           "ket": "Data dibagi dulu, SMOTE dijalankan di dalam pipeline sehingga hanya menyentuh data "
                  "latih di setiap fold. Memakai parameter Tabel 3-5 artikel tanpa tuning."},
    "s1": {"kode": "S1", "judul": "Skenario 1: split lalu SMOTE",
           "ket": "Data dibagi dulu, SMOTE diterapkan pada seluruh data latih, baru CV dan modeling. "
                  "Model akhirnya wajar, tetapi skor CV-nya cenderung menggelembung."},
    "artikel": {"kode": "Artikel", "judul": "Skenario Artikel: SMOTE sebelum split + tuning",
                "ket": "Meniru alur artikel: SMOTE pada seluruh data sebelum split. Alur ini membocorkan "
                       "data sintetis ke data uji sehingga skornya menggelembung. Hanya untuk pembanding."},
}

# ----------------------------------------------------------------------------
# Deskripsi fitur (Tabel 1 artikel)
# ----------------------------------------------------------------------------
YA_TIDAK = {0: "Tidak", 1: "Ya"}
PILIHAN = {
    "gender": {0: "Perempuan", 1: "Laki-laki"},
    "race": {0: "Kulit putih", 1: "Non-kulit putih"},
    "hemo": YA_TIDAK, "homo": YA_TIDAK, "drugs": YA_TIDAK,
    "oprior": YA_TIDAK, "z30": YA_TIDAK, "offtrt": YA_TIDAK,
    "symptom": {0: "Asimptomatik", 1: "Bergejala"},
    "str2": {0: "Naif (belum pernah)", 1: "Berpengalaman"},
    "treat": {0: "Hanya ZDV", 1: "Kombinasi / lainnya"},
    "trt": {0: "ZDV saja", 1: "ZDV + ddI", 2: "ZDV + Zal", 3: "ddI saja"},
    "strat": {1: "Belum pernah terapi antiretroviral",
              2: ">1 tetapi <=52 minggu terapi sebelumnya", 3: ">52 minggu terapi sebelumnya"},
}
LABEL = {
    "gender": "Jenis kelamin", "race": "Ras", "hemo": "Hemofilia",
    "homo": "Aktivitas homoseksual", "drugs": "Riwayat penggunaan obat terlarang",
    "oprior": "Terapi antiretroviral non-ZDV sebelumnya", "z30": "ZDV dalam 30 hari sebelum studi",
    "offtrt": "Terapi dihentikan sebelum 96 minggu", "symptom": "Indikator simptomatik",
    "str2": "Riwayat antiretroviral", "treat": "Indikator pengobatan",
    "trt": "Regimen pengobatan", "strat": "Stratifikasi riwayat antiretroviral",
}
# fitur numerik: (label, bantuan, bilangan_bulat, batas_atas)
NUMERIK = {
    "age": ("Usia (tahun)", "Usia pada awal penelitian.", True, 120),
    "wtkg": ("Berat badan (kg)", "Berat badan pada awal penelitian.", False, 300),
    "karnof": ("Skor Karnofsky (0-100)", "Skala status fungsional pasien.", True, 100),
    "preanti": ("Hari terapi antiretroviral sebelumnya", "Jumlah hari terapi antiretroviral sebelum studi.", True, None),
    "cd40": ("CD4 awal", "Jumlah sel CD4 pada awal penelitian.", True, None),
    "cd420": ("CD4 pada minggu ke-20", "Jumlah sel CD4 pada 20 +/- 5 minggu.", True, None),
    "cd80": ("CD8 awal", "Jumlah sel CD8 pada awal penelitian.", True, None),
    "cd820": ("CD8 pada minggu ke-20", "Jumlah sel CD8 pada 20 +/- 5 minggu.", True, None),
    "time": ("Waktu pengamatan (hari)", "Lama pengamatan dalam hari.", True, None),
}
GRUP = {
    "Demografi": ["age", "wtkg", "gender", "race"],
    "Faktor risiko": ["homo", "drugs", "hemo"],
    "Kondisi klinis": ["karnof", "symptom", "cd40", "cd420", "cd80", "cd820"],
    "Riwayat dan terapi": ["trt", "treat", "oprior", "z30", "preanti", "str2", "strat", "offtrt", "time"],
}


# ----------------------------------------------------------------------------
# Pemuatan data dan model
# ----------------------------------------------------------------------------
@st.cache_data
def muat_meta():
    with open(FOLDER_MODEL / "meta.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def muat_model(kunci, algo):
    # XGBoost memakai format native JSON agar tidak bergantung pada
    # serialisasi joblib lintas sistem operasi (Colab/Linux ke Windows).
    if algo == "XGBoost":
        file_json = FOLDER_MODEL / f"{kunci}_xgboost.json"
        if not file_json.exists():
            raise FileNotFoundError(
                f"Model {file_json.name} belum ada. Ekspor model XGBoost "
                "dari Google Colab ke format JSON, lalu letakkan di folder models/."
            )
        from xgboost import XGBClassifier
        model = XGBClassifier()
        model.load_model(str(file_json))
        return model

    file_model = FOLDER_MODEL / f"{kunci}_{algo.lower()}.joblib"
    if not file_model.exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {file_model.name}")
    return joblib.load(file_model)


@st.cache_data
def muat_metrik():
    return pd.read_csv(FILE_METRIK) if FILE_METRIK.exists() else None


if not (FOLDER_MODEL / "meta.json").exists():
    st.error("Folder `models/` atau `meta.json` tidak ditemukan. Jalankan sel 'Simpan Model untuk "
             "Aplikasi Streamlit' di notebook, lalu salin folder `models/` dan `data/` ke samping `app.py`.")
    st.stop()

meta = muat_meta()
FITUR = meta["fitur"]
RENTANG = meta["rentang"]
def file_model_tersedia(kunci, algo):
    ekstensi = "json" if algo == "XGBoost" else "joblib"
    return (FOLDER_MODEL / f"{kunci}_{algo.lower()}.{ekstensi}").exists()


TERSEDIA = [k for k in SKENARIO
            if all(file_model_tersedia(k, a) for a in ALGORITMA)]
if not TERSEDIA:
    st.error(
        "Belum ada skenario dengan tiga model lengkap. CatBoost dan LightGBM "
        "menggunakan file .joblib, sedangkan XGBoost sekarang membutuhkan file "
        ".json. Jalankan sel ekspor XGBoost di Google Colab, lalu salin empat "
        "file JSON ke folder models/."
    )
    st.stop()


# ----------------------------------------------------------------------------
# Fungsi bantu
# ----------------------------------------------------------------------------
def proba(model, X):
    return model.predict_proba(X)[:, 1]


def kontribusi(model, X):
    """Kontribusi tiap fitur (skala log-odds) untuk satu baris. None bila tidak tersedia."""
    try:
        nama = type(model).__name__
        if nama == "LGBMClassifier":
            c = model.predict(X, pred_contrib=True)
        elif nama == "XGBClassifier":
            import xgboost as xgb
            c = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
        elif nama == "CatBoostClassifier":
            from catboost import Pool
            c = model.get_feature_importance(Pool(X), type="ShapValues")
        else:
            return None
        return np.asarray(c)[0, :-1]
    except Exception:
        return None


def pentingnya_fitur(model):
    if hasattr(model, "feature_importances_"):
        v = np.asarray(model.feature_importances_, dtype=float)
    else:
        v = np.asarray(model.get_feature_importance(), dtype=float)
    if v.sum() > 0:
        v = v / v.sum()
    return pd.Series(v, index=FITUR).sort_values()


def luar_rentang(nilai):
    hasil = []
    for f, v in nilai.items():
        r = RENTANG[f]
        if v < r["min"] or v > r["max"]:
            hasil.append(f"{f} = {v:g} (data latih: {r['min']:g} sampai {r['max']:g})")
    return hasil


def input_fitur(f):
    r = RENTANG[f]
    if f in PILIHAN or r.get("nilai_unik"):
        opsi = PILIHAN.get(f) or {int(v): str(int(v)) for v in r["nilai_unik"]}
        kunci_opsi = list(opsi)
        default = min(kunci_opsi, key=lambda k: abs(k - r["median"]))
        return float(st.selectbox(LABEL.get(f, f), kunci_opsi, index=kunci_opsi.index(default),
                                  format_func=lambda k: opsi[k], key=f"in_{f}"))
    label, bantuan, bulat, maks = NUMERIK.get(f, (f, None, False, None))
    if bulat:
        nilai = int(round(r["median"]))
        if maks is not None:
            nilai = min(nilai, maks)
        return float(st.number_input(label, min_value=0, max_value=maks, value=nilai, step=1,
                                     help=bantuan, key=f"in_{f}"))
    nilai = float(r["median"])
    if maks is not None:
        nilai = min(nilai, float(maks))
    return float(st.number_input(label, min_value=0.0, max_value=float(maks) if maks else None,
                                 value=nilai, step=0.1, format="%.1f", help=bantuan, key=f"in_{f}"))


def grup_fitur():
    sisa = [f for f in FITUR if not any(f in d for d in GRUP.values())]
    hasil = {g: [f for f in d if f in FITUR] for g, d in GRUP.items()}
    if sisa:
        hasil["Lainnya"] = sisa
    return {g: d for g, d in hasil.items() if d}


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("<div style='display:inline-block;padding:6px 11px;border-radius:999px;background:rgba(255,255,255,.15);border:1px solid rgba(255,255,255,.25);color:#E8FFFA;font-size:12px;font-weight:700;letter-spacing:.06em;margin-bottom:8px'>🩺 HIV RESEARCH DASHBOARD</div>", unsafe_allow_html=True)
    st.header("Pengaturan model")
    kunci = st.selectbox("Skenario pelatihan", TERSEDIA, format_func=lambda k: SKENARIO[k]["judul"])
    algo = st.selectbox("Algoritma", ALGORITMA)
    ambang = st.slider("Ambang keputusan", 0.05, 0.95, 0.50, 0.05,
                       help="Pasien diprediksi 'Terinfeksi' jika probabilitas >= ambang. "
                            "Ambang lebih rendah menangkap lebih banyak kasus positif tetapi menambah alarm palsu.")
    info = meta["model"].get(kunci, {})
    st.caption(SKENARIO[kunci]["ket"])
    if info.get("metode"):
        st.caption(f"Metode balancing: **{info['metode']}**")
    if kunci == "artikel":
        st.warning("Skenario ini mengandung kebocoran data. Gunakan hanya sebagai pembanding, "
                   "bukan untuk prediksi sungguhan.")

model = muat_model(kunci, algo)

# ----------------------------------------------------------------------------
# Halaman utama
# ----------------------------------------------------------------------------
st.markdown("""
<div class="hero-banner">
  <div class="hero-chip">🧬 MACHINE LEARNING · RESEARCH PROTOTYPE</div>
  <h1>Prediksi Potensi Risiko HIV</h1>
  <p>Eksplorasi hasil model LightGBM, CatBoost, dan XGBoost dalam satu dashboard penelitian.</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["Prediksi Individu", "Prediksi Batch (CSV)", "Info Model", "Tentang dan Batasan"])

# ---------------------------- Tab 1: individu -------------------------------
with tab1:
    st.subheader("Masukkan data pasien")
    with st.form("form_prediksi"):
        nilai = {}
        for grup, daftar in grup_fitur().items():
            with st.expander(grup, expanded=True):
                kolom = st.columns(3)
                for i, f in enumerate(daftar):
                    with kolom[i % 3]:
                        nilai[f] = input_fitur(f)
        kirim = st.form_submit_button("Prediksi", type="primary")

    if kirim:
        st.session_state["x_individu"] = pd.DataFrame([nilai])[FITUR]

    x = st.session_state.get("x_individu")
    if x is None:
        st.info("Isi form di atas lalu tekan **Prediksi**.")
    else:
        st.divider()
        st.subheader("Hasil prediksi")
        p = float(proba(model, x)[0])
        positif = p >= ambang
        c1, c2, c3 = st.columns(3)
        c1.metric("Probabilitas terinfeksi", f"{p:.1%}")
        c2.metric("Ambang keputusan", f"{ambang:.0%}")
        c3.metric("Hasil prediksi", "Terinfeksi" if positif else "Tidak terinfeksi")
        st.progress(min(max(p, 0.0), 1.0))
        if positif:
            st.error(f"Prediksi: **TERINFEKSI** (probabilitas {p:.1%} >= ambang {ambang:.0%}).")
        else:
            st.success(f"Prediksi: **TIDAK TERINFEKSI** (probabilitas {p:.1%} < ambang {ambang:.0%}).")

        ood = luar_rentang(x.iloc[0].to_dict())
        if ood:
            st.warning("Beberapa input berada di luar rentang data latih, sehingga prediksi kurang "
                       "dapat diandalkan:\n\n" + "\n".join(f"- {t}" for t in ood))

        st.markdown("##### Perbandingan tiga algoritma")
        baris = []
        for a in ALGORITMA:
            pa = float(proba(muat_model(kunci, a), x)[0])
            baris.append({"Algoritma": a, "Probabilitas": pa,
                          "Prediksi": "Terinfeksi" if pa >= ambang else "Tidak terinfeksi"})
        tabel = pd.DataFrame(baris)
        kiri, kanan = st.columns([1, 1])
        with kiri:
            st.dataframe(tabel.style.format({"Probabilitas": "{:.1%}"}), hide_index=True)
            n_pos = int((tabel["Prediksi"] == "Terinfeksi").sum())
            st.caption(f"{n_pos} dari {len(ALGORITMA)} algoritma memprediksi terinfeksi pada ambang {ambang:.0%}.")
        with kanan:
            st.bar_chart(tabel.set_index("Algoritma")["Probabilitas"])

        st.markdown(f"##### Faktor yang paling memengaruhi prediksi ({algo})")
        c = kontribusi(model, x)
        if c is None:
            st.caption("Penjelasan per fitur tidak tersedia untuk model ini.")
        else:
            s = pd.Series(c, index=x.columns)
            top = s.reindex(s.abs().sort_values(ascending=False).index)[:8][::-1]
            fig, ax = plt.subplots(figsize=(7, 3.8))
            ax.barh([f"{k} = {x[k].iloc[0]:g}" for k in top.index], top.values,
                    color=np.where(top.values > 0, "#D45B64", "#167D8D"))
            ax.axvline(0, color="gray", linewidth=0.8)
            ax.set_xlabel("Kontribusi terhadap log-odds terinfeksi")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Merah menaikkan, biru menurunkan probabilitas terinfeksi. Ini menjelaskan perilaku "
                       "model, bukan hubungan sebab-akibat.")

        ringkas = x.copy()
        ringkas["Probabilitas"] = p
        ringkas["Prediksi"] = "Terinfeksi" if positif else "Tidak terinfeksi"
        ringkas["Skenario"] = SKENARIO[kunci]["kode"]
        ringkas["Algoritma"] = algo
        ringkas["Ambang"] = ambang
        st.download_button("Unduh hasil (CSV)", ringkas.to_csv(index=False).encode("utf-8"),
                           "hasil_prediksi.csv", "text/csv")

# ---------------------------- Tab 2: batch ----------------------------------
with tab2:
    st.subheader("Prediksi banyak pasien dari file CSV")
    st.write(f"File harus memuat {len(FITUR)} kolom fitur berikut (urutan bebas). "
             "Kolom target boleh ada; jika ada, metrik akan dihitung.")
    st.code(", ".join(FITUR), language=None)
    contoh = pd.DataFrame([{f: RENTANG[f]["median"] for f in FITUR}])
    st.download_button("Unduh template CSV", contoh.to_csv(index=False).encode("utf-8"),
                       "template_input.csv", "text/csv")
    berkas = st.file_uploader("Unggah file CSV", type="csv")
    if berkas is not None:
        df = pd.read_csv(berkas)
        hilang = [f for f in FITUR if f not in df.columns]
        if hilang:
            st.error("Kolom berikut tidak ditemukan: " + ", ".join(hilang))
        else:
            Xb = df[FITUR].apply(pd.to_numeric, errors="coerce")
            valid = Xb.notna().all(axis=1)
            if (~valid).any():
                st.warning(f"{int((~valid).sum())} baris tidak lengkap atau tidak numerik dan dilewati.")
            if valid.sum() == 0:
                st.error("Tidak ada baris valid untuk diprediksi.")
            else:
                hasil = df.copy()
                hasil["Probabilitas"] = np.nan
                hasil.loc[valid, "Probabilitas"] = proba(model, Xb[valid])
                hasil["Prediksi"] = np.where(~valid, "Data tidak lengkap",
                                             np.where(hasil["Probabilitas"] >= ambang,
                                                      "Terinfeksi", "Tidak terinfeksi"))
                n_valid = int(valid.sum())
                n_pos = int((hasil["Prediksi"] == "Terinfeksi").sum())
                m1, m2, m3 = st.columns(3)
                m1.metric("Baris diprediksi", n_valid)
                m2.metric("Diprediksi terinfeksi", n_pos)
                m3.metric("Proporsi terinfeksi", f"{n_pos / n_valid:.1%}")
                st.dataframe(hasil)

                fig, ax = plt.subplots(figsize=(7, 3))
                ax.hist(hasil["Probabilitas"].dropna(), bins=20, color="#167D8D", edgecolor="white")
                ax.axvline(ambang, color="#D45B64", linestyle="--", label=f"Ambang {ambang:.0%}")
                ax.set(xlabel="Probabilitas terinfeksi", ylabel="Jumlah pasien")
                ax.legend()
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                target = next((t for t in [meta.get("target"), "infected", "infection"] if t in df.columns), None)
                if target is not None:
                    yt = pd.to_numeric(df.loc[valid, target], errors="coerce")
                    ok = yt.isin([0, 1])
                    if ok.sum() > 0:
                        yt = yt[ok].astype(int)
                        pb = hasil.loc[valid, "Probabilitas"][ok].to_numpy()
                        yp = (pb >= ambang).astype(int)
                        st.markdown(f"##### Metrik terhadap kolom `{target}`")
                        met = {"Accuracy": accuracy_score(yt, yp),
                               "Precision": precision_score(yt, yp, zero_division=0),
                               "Recall": recall_score(yt, yp, zero_division=0),
                               "F1-Score": f1_score(yt, yp, zero_division=0),
                               "MCC": matthews_corrcoef(yt, yp)}
                        if yt.nunique() == 2:
                            met["AUC-ROC"] = roc_auc_score(yt, pb)
                        st.dataframe(pd.DataFrame([met]).round(4), hide_index=True)
                        st.dataframe(pd.crosstab(yt.rename("Aktual"), pd.Series(yp, index=yt.index, name="Prediksi")))
                st.download_button("Unduh hasil prediksi (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                                   "hasil_prediksi_batch.csv", "text/csv")

# ---------------------------- Tab 3: info model -----------------------------
with tab3:
    st.subheader(SKENARIO[kunci]["judul"])
    st.write(SKENARIO[kunci]["ket"])
    metrik = muat_metrik()
    if metrik is not None:
        kode = SKENARIO[kunci]["kode"]
        sub = metrik[metrik["Skenario"] == kode]
        kolom_tampil = [k for k in ["Algoritma", "Metode", "CV Accuracy", "Accuracy", "Precision", "Recall",
                                    "F1-Score", "AUC-ROC", "MCC", "Gap Train-Test"] if k in sub.columns]
        st.markdown("##### Metrik pada data uji")
        st.dataframe(sub[kolom_tampil].round(4), hide_index=True)
        if kode == "Artikel":
            st.caption("Data uji skenario ini seimbang dan berisi data sintetis, sehingga angkanya tidak "
                       "sebanding dengan skenario lain.")
        st.markdown("##### Perbandingan skenario (rata-rata tiga algoritma)")
        kol_num = [k for k in ["CV Accuracy", "Accuracy", "F1-Score", "AUC-ROC", "MCC", "Gap Train-Test"]
                   if k in metrik.columns]
        st.dataframe(metrik.groupby("Skenario")[kol_num].mean().round(4))
    params = (info.get("params") or {}).get(algo)
    if params:
        st.markdown(f"##### Parameter terbaik hasil tuning ({algo})")
        st.json(params)
    st.markdown(f"##### Kepentingan fitur global ({algo})")
    try:
        imp = pentingnya_fitur(model)
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.barh(imp.index, imp.values, color="#167D8D")
        ax.set_xlabel("Kepentingan relatif")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    except Exception:
        st.caption("Kepentingan fitur tidak tersedia untuk model ini.")

# ---------------------------- Tab 4: tentang --------------------------------
with tab4:
    st.subheader("Tentang dan batasan")
    st.markdown("""
**Sumber data.** Dataset *AIDS Virus Infection Prediction* (Kaggle) yang berasal dari uji klinis ACTG 175
pada pasien yang sudah HIV-positif. Target `infected` menggambarkan perkembangan penyakit pada pasien tersebut,
**bukan** risiko tertular HIV pada populasi umum.

**Batasan penting**
- Aplikasi ini adalah prototipe penelitian dan **bukan alat diagnosis**. Jangan dipakai sebagai dasar keputusan medis.
- Beberapa fitur (`time`, `cd420`, `cd820`, `offtrt`) diukur setelah awal studi, sehingga tidak tersedia saat
  penilaian awal pasien di dunia nyata.
- Data berasal dari satu uji klinis lama, sehingga belum tentu mewakili populasi atau praktik klinis saat ini.
- Skenario Artikel memiliki kebocoran data (SMOTE sebelum split) dan hanya ditampilkan sebagai pembanding.

**Skenario**
""")
    for k in TERSEDIA:
        st.markdown(f"- **{SKENARIO[k]['judul']}**: {SKENARIO[k]['ket']}")
