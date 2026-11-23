from __future__ import annotations

import html
from dataclasses import dataclass, field
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# Pemicu: kalau file ini dijalankan biasa (tombol Run / `python Web.py`),
# otomatis diteruskan ke `streamlit run` supaya web terbuka di browser.
if __name__ == "__main__":
    try:
        from streamlit.runtime import exists as _streamlit_running
        from streamlit.web import cli as _stcli
    except ImportError:
        _streamlit_running = None
    if _streamlit_running is not None and not _streamlit_running():
        import sys

        sys.argv = ["streamlit", "run", __file__]
        sys.exit(_stcli.main())

# ═════════════════════════ DATA ═════════════════════════
# Pembersihan mengikuti Train.py supaya angka di aplikasi konsisten dengan laporan.
BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "Data_Harga_Rumah_Surabaya.csv"
# Opsional: batas wilayah kecamatan Surabaya (GeoJSON) untuk peta berwarna.
GEOJSON_PATH = BASE_DIR / "data" / "surabaya_kecamatan.geojson"

MIN_DATA_PER_KECAMATAN = 30  # di bawah ini, statistik kecamatan diberi peringatan


def norm_kec(name: str) -> str:
    """Normalisasi nama kecamatan agar cocok antar sumber (huruf kecil, spasi rapi)."""
    return " ".join(str(name).lower().replace("-", " ").split())


def title_kec(name: str) -> str:
    return " ".join(w.capitalize() for w in norm_kec(name).split())


def load_clean(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()

    for col in ["Price", "Luas Bangunan", "Luas Tanah"]:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace(r"[^0-9]", "", regex=True), errors="coerce"
        )
    for col in ["Kamar Tidur", "Kamar Mandi", "Jumlah Lantai"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Kecamatan", "Price", "Luas Bangunan", "Luas Tanah",
                           "Kamar Tidur", "Kamar Mandi"]).copy()
    df["Kecamatan"] = df["Kecamatan"].map(norm_kec)
    return df


def kecamatan_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Median, rata-rata, dan jumlah data harga per kecamatan."""
    g = df.groupby("Kecamatan")["Price"]
    out = pd.DataFrame({
        "jumlah": g.size(),
        "median": g.median(),
        "rata_rata": g.mean(),
        "q1": g.quantile(0.25),
        "q3": g.quantile(0.75),
    }).reset_index()
    out["nama"] = out["Kecamatan"].map(title_kec)
    return out.sort_values("median", ascending=False).reset_index(drop=True)


def load_geojson(path: Path = GEOJSON_PATH, kecamatan_names: list[str] | None = None):
    """Muat GeoJSON jika ada. Mengembalikan GeoJSON dengan `id` fitur = nama kecamatan
    ternormalisasi, atau None bila file tidak ada / nama kecamatan tidak cocok."""
    import json

    if not path.exists():
        return None
    gj = json.loads(path.read_text(encoding="utf-8"))
    feats = gj.get("features", [])
    if not feats or not kecamatan_names:
        return None
    wanted = {norm_kec(n) for n in kecamatan_names}

    # cari properti yang namanya paling banyak cocok dengan nama kecamatan di data
    best_key, best_hits = None, 0
    for key in feats[0].get("properties", {}):
        hits = sum(norm_kec(f["properties"].get(key, "")) in wanted for f in feats)
        if hits > best_hits:
            best_key, best_hits = key, hits
    if best_key is None or best_hits < max(5, len(wanted) // 2):
        return None
    for f in feats:
        f["id"] = norm_kec(f["properties"].get(best_key, ""))
        f["properties"]["kec_key"] = f["id"]
    return gj


# ═════════════════════════ MODEL ═════════════════════════
# models.joblib = dict {"xgb": Pipeline(step "model" = XGBRegressor), "catb": Pipeline(step "model" = CatBoostRegressor)}.
FINAL_MODEL_PATH = BASE_DIR / "models.joblib"

MODEL_NAMES = ["Random Forest", "XGBoost", "CatBoost", "Ensemble XGBoost–CatBoost"]

# TODO: isi dari hasil evaluasi di data uji (MAE, RMSE, R²). File model tidak menyimpannya.
MODEL_METRICS: dict[str, dict[str, float | None]] = {
    name: {"MAE": None, "RMSE": None, "R²": None} for name in MODEL_NAMES
}

# Urutan fitur sesuai yang tersimpan di model XGBoost.
FEATURE_ORDER = [
    "Kecamatan", "Kamar Tidur", "Kamar Mandi", "Luas Tanah", "Luas Bangunan", "Sertifikat",
    "Daya Listrik", "Ruang Makan", "Ruang Tamu", "Jumlah Lantai", "Hadap", "Terjangkau Internet",
    "Lebar Jalan", "Sumber Air", "Hook", "Kondisi Properti", "Rasio_Bangunan_Tanah",
]
CATEGORICAL = ["Kecamatan", "Sertifikat", "Ruang Makan", "Ruang Tamu", "Hadap",
               "Terjangkau Internet", "Lebar Jalan", "Sumber Air", "Hook", "Kondisi Properti"]
# kolom model -> kunci di dict `inputs`
FORM_KEYS = {
    "Kecamatan": "kecamatan", "Kamar Tidur": "kamar_tidur", "Kamar Mandi": "kamar_mandi",
    "Luas Tanah": "luas_tanah", "Luas Bangunan": "luas_bangunan", "Sertifikat": "sertifikat",
    "Daya Listrik": "daya_listrik", "Ruang Makan": "ruang_makan", "Ruang Tamu": "ruang_tamu",
    "Jumlah Lantai": "jumlah_lantai", "Hadap": "hadap", "Terjangkau Internet": "terjangkau_internet",
    "Lebar Jalan": "lebar_jalan", "Sumber Air": "sumber_air", "Hook": "hook",
    "Kondisi Properti": "kondisi_properti",
}

# TODO (tanyakan ke teman): bobot ensemble. File model tidak menyimpannya, jadi sementara 50:50.
ENSEMBLE_WEIGHTS = {"xgb": 0.5, "catb": 0.5}
# Galat model pada skala log(harga). 0.34 = RMSE validasi XGBoost yang tersimpan di file model.
# TODO: ganti dengan RMSE/MAE ensemble di data uji.
LOG_ERROR = 0.34


@dataclass
class Prediction:
    price: float
    low: float
    high: float
    note: str = ""
    per_model: dict[str, float] = field(default_factory=dict)


@st.cache_data
def _semua_kategori() -> dict[str, list[str]]:
    """Kategori per kolom, urut abjad (sama dengan yang dipakai saat training XGBoost)."""
    d = load_clean()
    return {c: sorted(d[c].dropna().astype(str).str.strip().unique().tolist()) for c in CATEGORICAL}


@st.cache_resource
def _load_final_model():
    """Mengembalikan (models, pesan_error)."""
    if not FINAL_MODEL_PATH.exists():
        return None, None
    try:
        import joblib

        models = joblib.load(FINAL_MODEL_PATH)
        if not (isinstance(models, dict) and {"xgb", "catb"} <= set(models)):
            return None, "isi file tidak sesuai (butuh kunci 'xgb' dan 'catb')"
        return models, None
    except Exception as exc:  # mis. xgboost/catboost belum terpasang, versi tidak cocok
        return None, f"{type(exc).__name__}: {exc}"


def _features(inputs: dict) -> pd.DataFrame:
    row = {col: inputs[key] for col, key in FORM_KEYS.items()}
    row["Rasio_Bangunan_Tanah"] = inputs["luas_bangunan"] / inputs["luas_tanah"]
    return pd.DataFrame([row])[FEATURE_ORDER]


def _untuk_xgb(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    kat = _semua_kategori()
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c].astype(str), categories=kat[c])
    return X


def _untuk_catboost(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype(str)
    return X


def _predict_final(models: dict, inputs: dict) -> Prediction:
    """Rata-rata XGBoost dan CatBoost pada skala log, lalu np.expm1() (target dilatih sebagai log harga)."""
    X = _features(inputs)
    xgb_pipe, cat_m = models["xgb"], models["catb"]
    cols_x = list(getattr(xgb_pipe, "feature_names_in_", FEATURE_ORDER))
    cols_c = list(getattr(cat_m, "feature_names_", FEATURE_ORDER))
    log_x = float(xgb_pipe.predict(_untuk_xgb(X)[cols_x])[0])
    log_c = float(cat_m.predict(_untuk_catboost(X)[cols_c])[0])
    w = ENSEMBLE_WEIGHTS
    log_e = (w["xgb"] * log_x + w["catb"] * log_c) / (w["xgb"] + w["catb"])
    price = float(np.expm1(log_e))
    return Prediction(
        price=price,
        low=price * float(np.exp(-LOG_ERROR)),
        high=price * float(np.exp(LOG_ERROR)),
        note="Rata-rata XGBoost dan CatBoost (bobot sementara 50:50). Kisaran = ± galat validasi model.",
        per_model={"XGBoost": float(np.expm1(log_x)), "CatBoost": float(np.expm1(log_c))},
    )


def predict(inputs: dict) -> Prediction:
    models, _ = _load_final_model()
    return _predict_final(models, inputs)


def get_metrics_table() -> pd.DataFrame:
    rows = [{"Model": n, **MODEL_METRICS[n]} for n in MODEL_NAMES]
    return pd.DataFrame(rows)


def get_feature_importance() -> dict[str, pd.Series] | None:
    """Tingkat kepentingan fitur (persen) dari XGBoost dan CatBoost; None bila model belum termuat."""
    models, _ = _load_final_model()
    if models is None:
        return None
    try:
        xgb_m = models["xgb"].named_steps["model"]
        cat_m = models["catb"]
        cat_m = cat_m.named_steps["model"] if hasattr(cat_m, "named_steps") else cat_m
        xs = pd.Series(xgb_m.feature_importances_, index=xgb_m.get_booster().feature_names, dtype=float)
        cs = pd.Series(cat_m.get_feature_importance(), index=cat_m.feature_names_, dtype=float)
        return {"XGBoost": xs / xs.sum() * 100, "CatBoost": cs / cs.sum() * 100}
    except Exception:
        return None


def is_final_model_ready() -> bool:
    return _load_final_model()[0] is not None


def final_model_error() -> str | None:
    return _load_final_model()[1]


# ═════════════════════════ TAMPILAN ═════════════════════════
st.set_page_config(page_title="Harga Rumah Surabaya", page_icon="🏠", layout="wide")

# ───────────────────────── gaya ─────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;500;600;700;800;900&display=swap');
:root { --ink:#111111; --muted:#5f5f5f; --line:#e3e3e3; --soft:#f5f5f5; }
html, body, [class*="css"], .stApp { font-family: 'Schibsted Grotesk', system-ui, sans-serif; color: var(--ink); }
.stApp { background: #ffffff; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 1180px; padding-top: 5.5rem; padding-bottom: 4rem; }
h1, h2, h3 { letter-spacing: -0.02em; font-weight: 700; }

.eyebrow { font-size: .8rem; font-weight: 600; letter-spacing: .14em; text-transform: uppercase;
  color: var(--muted); margin: 0 0 .9rem 0; }
.app-title { font-size: clamp(3rem, 8vw, 5.6rem); font-weight: 800; line-height: 1.0;
  letter-spacing: -0.04em; margin: 0 0 1rem 0; color: var(--ink); }
.app-sub { font-size: 1.2rem; color: var(--muted); max-width: 52ch; margin: 0 0 2rem 0; line-height: 1.5; }

.stats { display: flex; gap: 3rem; flex-wrap: wrap; padding: 1.3rem 0; margin-bottom: 1.6rem;
  border-top: 1px solid var(--ink); border-bottom: 1px solid var(--line); }
.stat .n { font-size: 2rem; font-weight: 700; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; line-height: 1.1; }
.stat .l { font-size: .85rem; color: var(--muted); margin-top: .15rem; }

.result { background: var(--ink); color: #ffffff; padding: 1.6rem 1.8rem; border-radius: 20px; }
.result .label { font-size: .8rem; letter-spacing: .12em; text-transform: uppercase; color: #bdbdbd; margin-bottom: .5rem; }
.result .price { font-size: clamp(2.6rem, 5vw, 3.8rem); font-weight: 800; letter-spacing: -0.03em;
  line-height: 1.05; font-variant-numeric: tabular-nums; }
.result .range { font-size: 1.02rem; color: #d6d6d6; margin-top: .6rem; font-variant-numeric: tabular-nums; }
.empty { border: 1.5px dashed #b5b5b5; border-radius: 20px; color: var(--muted); background: #fafafa; }
.empty { padding: 2rem 1.6rem; font-size: 1.02rem; line-height: 1.55; }

/* tab */
div[data-baseweb="tab-list"] { gap: 1.8rem; border-bottom: 1px solid var(--line); }
button[data-baseweb="tab"] { font-weight: 600; font-size: 1.05rem; padding-left: 0; padding-right: 0; }
div[data-baseweb="tab-highlight"] { background: var(--ink); height: 3px; }

/* form & input */
[data-testid="stForm"] { border: 1px solid var(--line); border-radius: 20px; padding: 1.6rem; background: #ffffff; }
div[data-baseweb="input"], div[data-baseweb="select"] > div { border-radius: 12px; background: #ffffff; border: 1px solid #cfcfcf; }
div[data-baseweb="input"] > div { background: #ffffff; }
label p { font-weight: 600; font-size: .92rem; }

/* tombol */
[data-testid="stBaseButton-primaryFormSubmit"], button[kind="primaryFormSubmit"], button[kind="primary"] {
  background: var(--ink); color: #ffffff; border: 1px solid var(--ink); border-radius: 999px;
  padding: .6rem 1.8rem; font-weight: 600; }
[data-testid="stBaseButton-primaryFormSubmit"] p, button[kind="primaryFormSubmit"] p { color: #ffffff; }
[data-testid="stBaseButton-primaryFormSubmit"]:hover, button[kind="primaryFormSubmit"]:hover {
  background: #333333; border-color: #333333; color: #ffffff; }

/* metrik */
[data-testid="stMetric"] { border: 1px solid var(--line); border-radius: 16px; padding: 1rem 1.1rem; background: #ffffff; }
[data-testid="stMetricValue"] { font-weight: 700; letter-spacing: -0.02em; }

@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
</style>
""",
    unsafe_allow_html=True,
)


# ───────────────────────── data ─────────────────────────
@st.cache_data
def get_data():
    df = load_clean()
    return df, kecamatan_stats(df)


if not DATA_PATH.exists():
    st.error(f"File data tidak ditemukan: {DATA_PATH.name}. "
             "Letakkan di folder yang sama dengan Web.py, lalu muat ulang halaman.")
    st.stop()

df, stats = get_data()
kecamatan_list = sorted(stats["nama"].tolist())
name_to_key = {title_kec(k): k for k in stats["Kecamatan"]}


def _opsi(col: str, min_n: int = 10) -> list[str]:
    """Kategori pada kolom, diurutkan dari yang terbanyak; kategori sangat jarang dibuang."""
    vc = df[col].dropna().astype(str).str.strip().value_counts()
    return vc[vc >= min_n].index.tolist()


kondisi_opsi = _opsi("Kondisi Properti")
sertifikat_opsi = _opsi("Sertifikat")
ruang_makan_opsi = _opsi("Ruang Makan")
ruang_tamu_opsi = _opsi("Ruang Tamu")
hadap_opsi = _opsi("Hadap")
internet_opsi = _opsi("Terjangkau Internet")
lebar_jalan_opsi = _opsi("Lebar Jalan")
sumber_air_opsi = _opsi("Sumber Air")
hook_opsi = _opsi("Hook")
_dv = df["Daya Listrik"].dropna().value_counts()
daya_opsi = [float(v) for v in _dv[_dv >= 10].index]  # terbanyak lebih dulu

# Nilai awal untuk detail opsional = nilai paling umum di data
extra_default = {
    "daya_listrik": daya_opsi[0], "ruang_makan": ruang_makan_opsi[0], "ruang_tamu": ruang_tamu_opsi[0],
    "hadap": hadap_opsi[0], "terjangkau_internet": internet_opsi[0], "lebar_jalan": lebar_jalan_opsi[0],
    "sumber_air": sumber_air_opsi[0], "hook": hook_opsi[0],
}


def _label_sertifikat(v: str) -> str:
    return "Lainnya (PPJB, dll.)" if v.startswith("Lainnya") else v


def _id_num(v: float, dec: int = 0) -> str:
    """Angka format Indonesia: titik ribuan, koma desimal."""
    s = f"{v:,.{dec}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def rupiah(v: float) -> str:
    if v >= 1e9:
        return f"Rp {_id_num(v / 1e9, 2)} miliar"
    if v >= 1e6:
        return f"Rp {_id_num(v / 1e6, 0)} juta"
    return f"Rp {_id_num(v, 0)}"


# ───────────────────────── header ─────────────────────────
st.markdown('<p class="eyebrow">Kelompok 7 · Prediksi Properti</p>', unsafe_allow_html=True)
st.markdown('<p class="app-title">Harga Rumah<br>Surabaya</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="app-sub">Estimasi harga rumah berdasarkan kecamatan, luas, dan jumlah kamar, '
    "serta sebaran harga antar kecamatan.</p>",
    unsafe_allow_html=True,
)
st.markdown(
    f"""<div class="stats">
  <div class="stat"><div class="n">{_id_num(len(df))}</div><div class="l">data iklan rumah</div></div>
  <div class="stat"><div class="n">{len(stats)}</div><div class="l">kecamatan</div></div>
  <div class="stat"><div class="n">{rupiah(df["Price"].median())}</div><div class="l">median harga</div></div>
</div>""",
    unsafe_allow_html=True,
)
if not is_final_model_ready():
    _err = final_model_error()
    st.error("Model belum bisa dimuat. Pastikan models.joblib ada di folder yang sama dengan Web.py "
             "dan library xgboost serta catboost sudah terpasang."
             + (f" Detail: {_err}" if _err else ""))
    st.stop()

tab_pred, tab_map, tab_model, tab_about = st.tabs(
    ["Prediksi", "Peta Harga", "Performa Model", "Tentang"]
)

# ───────────────────────── tab 1: prediksi ─────────────────────────
with tab_pred:
    left, right = st.columns([5, 6], gap="large")

    with left:
        with st.form("form_prediksi"):
            kec_name = st.selectbox("Kecamatan", kecamatan_list)
            c1, c2 = st.columns(2)
            luas_tanah = c1.number_input("Luas tanah (m²)", min_value=20, max_value=2000, value=100, step=5)
            luas_bangunan = c2.number_input("Luas bangunan (m²)", min_value=20, max_value=3000, value=120, step=5)
            c3, c4 = st.columns(2)
            kamar_tidur = c3.number_input("Kamar tidur", min_value=1, max_value=10, value=3, step=1)
            kamar_mandi = c4.number_input("Kamar mandi", min_value=1, max_value=10, value=2, step=1)
            c5, c6 = st.columns(2)
            jumlah_lantai = c5.number_input("Jumlah lantai", min_value=1, max_value=4, value=2, step=1)
            kondisi_properti = c6.selectbox("Kondisi properti", kondisi_opsi)
            sertifikat = st.selectbox("Sertifikat", sertifikat_opsi, format_func=_label_sertifikat)
            with st.expander("Detail tambahan (opsional)"):
                st.caption("Jika dibiarkan, dipakai nilai yang paling umum di data.")
                e1, e2 = st.columns(2)
                daya_listrik = e1.selectbox("Daya listrik", daya_opsi,
                                            format_func=lambda v: f"{int(v):,} watt".replace(",", "."))
                lebar_jalan = e2.selectbox("Lebar jalan", lebar_jalan_opsi)
                e3, e4 = st.columns(2)
                ruang_makan = e3.selectbox("Ruang makan", ruang_makan_opsi)
                ruang_tamu = e4.selectbox("Ruang tamu", ruang_tamu_opsi)
                e5, e6 = st.columns(2)
                hadap = e5.selectbox("Arah hadap", hadap_opsi)
                sumber_air = e6.selectbox("Sumber air", sumber_air_opsi)
                e7, e8 = st.columns(2)
                internet = e7.selectbox("Terjangkau internet", internet_opsi)
                hook = e8.selectbox("Rumah hook", hook_opsi)
            submitted = st.form_submit_button("Hitung estimasi", type="primary")

        if submitted:
            st.session_state["last_input"] = {
                "kecamatan": name_to_key[kec_name],
                "nama_kecamatan": kec_name,
                "luas_tanah": luas_tanah,
                "luas_bangunan": luas_bangunan,
                "kamar_tidur": kamar_tidur,
                "kamar_mandi": kamar_mandi,
                "jumlah_lantai": jumlah_lantai,
                "kondisi_properti": kondisi_properti,
                "sertifikat": sertifikat,
                "daya_listrik": daya_listrik,
                "ruang_makan": ruang_makan,
                "ruang_tamu": ruang_tamu,
                "hadap": hadap,
                "terjangkau_internet": internet,
                "lebar_jalan": lebar_jalan,
                "sumber_air": sumber_air,
                "hook": hook,
            }
            st.session_state["last_pred"] = predict(st.session_state["last_input"])

    with right:
        pred = st.session_state.get("last_pred")
        inp = st.session_state.get("last_input")
        if pred is None:
            st.markdown(
                '<div class="empty">Isi data rumah di sebelah kiri, lalu tekan <b>Hitung estimasi</b>. '
                "Hasil dan perbandingannya dengan harga di kecamatan tersebut akan tampil di sini.</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""<div class="result">
  <div class="label">Estimasi harga, {inp['nama_kecamatan']}</div>
  <div class="price">{rupiah(pred.price)}</div>
  <div class="range">Kisaran {rupiah(pred.low)} – {rupiah(pred.high)}</div>
</div>""",
                unsafe_allow_html=True,
            )
            if pred.note:
                st.caption(pred.note)
            if pred.per_model:
                pm_cols = st.columns(len(pred.per_model))
                for c_, (nama_, nilai_) in zip(pm_cols, pred.per_model.items()):
                    c_.metric(nama_, rupiah(nilai_))

            row = stats[stats["Kecamatan"] == inp["kecamatan"]].iloc[0]
            m1, m2, m3 = st.columns(3)
            m1.metric("Median kecamatan", rupiah(row["median"]), help="Dari data iklan rumah pada dataset.")
            m2.metric("Per m² bangunan", rupiah(pred.price / inp["luas_bangunan"]))
            diff = (pred.price - row["median"]) / row["median"] * 100
            m3.metric("Dibanding median", f"{diff:+.0f}%".replace(".", ","))
            if row["jumlah"] < MIN_DATA_PER_KECAMATAN:
                st.warning(f"Data {inp['nama_kecamatan']} hanya {int(row['jumlah'])} baris; "
                           "estimasi dan median kecamatan ini kurang dapat diandalkan.")
            if inp["luas_bangunan"] / inp["luas_tanah"] > 6:
                st.warning("Luas bangunan lebih dari 6× luas tanah. Pastikan angkanya benar.")

        st.caption("Hasil merupakan estimasi berdasarkan pola pada data, bukan penetapan harga resmi.")

# ───────────────────────── tab 2: peta ─────────────────────────
with tab_map:
    OPSI_MODEL = "Estimasi model (rumah acuan)"
    metric_label = st.radio(
        "Nilai yang ditampilkan",
        ["Median harga", "Rata-rata harga", "Jumlah data", OPSI_MODEL],
        horizontal=True,
    )
    col = {"Median harga": "median", "Rata-rata harga": "rata_rata", "Jumlah data": "jumlah"}.get(metric_label)
    fmt = (lambda v: f"{int(v)} data") if col == "jumlah" else rupiah

    gj = load_geojson(kecamatan_names=stats["Kecamatan"].tolist())
    plot_df = stats.copy()
    if metric_label == OPSI_MODEL:
        # Rumah acuan = nilai median data; harga diestimasi per kecamatan dengan fungsi predict() yang sama
        acuan = {
            "luas_tanah": int(df["Luas Tanah"].median()),
            "luas_bangunan": int(df["Luas Bangunan"].median()),
            "kamar_tidur": int(df["Kamar Tidur"].median()),
            "kamar_mandi": int(df["Kamar Mandi"].median()),
            "jumlah_lantai": int(df["Jumlah Lantai"].median()),
            "kondisi_properti": kondisi_opsi[0],
            "sertifikat": sertifikat_opsi[0],
            **extra_default,
        }
        plot_df["Nilai"] = [predict({"kecamatan": k, **acuan}).price for k in plot_df["Kecamatan"]]
        cat = (f"Rumah acuan: tanah {acuan['luas_tanah']} m², bangunan {acuan['luas_bangunan']} m², "
               f"{acuan['kamar_tidur']} kamar tidur, {acuan['kamar_mandi']} kamar mandi, {acuan['jumlah_lantai']} lantai, "
               f"kondisi {acuan['kondisi_properti']}, sertifikat {acuan['sertifikat'].split(' - ')[0]} (nilai median/terbanyak di data).")
        st.caption(cat)
    else:
        plot_df["Nilai"] = plot_df[col]
    plot_df["Tampil"] = plot_df["Nilai"].map(fmt)

    if gj is not None:
        import plotly.express as px

        fig = px.choropleth_map(
            plot_df, geojson=gj, locations="Kecamatan", color="Nilai",
            hover_name="nama", hover_data={"Kecamatan": False, "Nilai": False, "Tampil": True, "jumlah": True},
            color_continuous_scale="Greys", center={"lat": -7.2756, "lon": 112.7378}, zoom=9.8,
            map_style="carto-positron", labels={"Tampil": metric_label, "jumlah": "Jumlah data"},
        )
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=520, coloraxis_showscale=False)
        st.plotly_chart(fig)
    else:
        bar = (
            alt.Chart(plot_df)
            .mark_bar(color="#111111")
            .encode(
                y=alt.Y("nama:N", sort="-x", title=None),
                x=alt.X("Nilai:Q", title=metric_label),
                tooltip=[alt.Tooltip("nama:N", title="Kecamatan"),
                         alt.Tooltip("Tampil:N", title=metric_label),
                         alt.Tooltip("jumlah:Q", title="Jumlah data")],
            )
            .properties(height=28 * len(plot_df) + 20)
        )
        st.altair_chart(bar)

    table = plot_df[["nama", "jumlah", "median", "rata_rata"]].rename(
        columns={"nama": "Kecamatan", "jumlah": "Jumlah data", "median": "Median", "rata_rata": "Rata-rata"}
    )
    table["Median"] = table["Median"].map(rupiah)
    table["Rata-rata"] = table["Rata-rata"].map(rupiah)
    st.dataframe(table, hide_index=True)
    few = plot_df[plot_df["jumlah"] < MIN_DATA_PER_KECAMATAN]["nama"].tolist()
    if few:
        st.caption("Data sedikit (kurang dari 30 baris), baca dengan hati-hati: " + ", ".join(sorted(few)) + ".")

# ───────────────────────── tab 3: performa model ─────────────────────────
with tab_model:
    metrics = get_metrics_table()
    if metrics[["MAE", "RMSE", "R²"]].notna().any().any():
        st.subheader("Perbandingan model")
        st.dataframe(metrics.fillna("–"), hide_index=True)

    st.subheader("Tingkat kepentingan fitur")
    imp = get_feature_importance()
    if imp is not None:
        pick = st.selectbox("Model", list(imp.keys()))
        s_ = imp[pick].sort_values().rename("Importance").reset_index()
        s_.columns = ["Fitur", "Importance"]
        st.altair_chart(
            alt.Chart(s_).mark_bar(color="#111111").encode(
                y=alt.Y("Fitur:N", sort="-x", title=None), x=alt.X("Importance:Q")
            )
        )

# ───────────────────────── tab 4: tentang ─────────────────────────
with tab_about:
    st.subheader("Tentang aplikasi")
    st.write(
        "Aplikasi ini bagian dari penelitian Kelompok 7 tentang prediksi harga rumah di Kota Surabaya. "
        "Model yang dibandingkan: Random Forest, XGBoost, CatBoost, dan ensemble XGBoost–CatBoost, "
        "dengan evaluasi MAE, RMSE, dan R²."
    )
    st.write(
        f"**Data:** Surabaya Housing Dataset (Kaggle, hanselds), {len(df):,} baris dari "
        f"{len(stats)} kecamatan setelah pembersihan.".replace(",", ".")
    )
    st.write(
        "**Masukan model:** kecamatan, luas tanah, luas bangunan, kamar tidur, kamar mandi, jumlah lantai, "
        "kondisi properti, sertifikat, serta detail tambahan (daya listrik, lebar jalan, ruang makan, ruang tamu, "
        "arah hadap, sumber air, akses internet, dan rumah hook)."
    )
    st.info("Hasil prediksi merupakan estimasi berdasarkan pola pada data yang digunakan dan bukan "
            "merupakan penetapan harga resmi rumah.")