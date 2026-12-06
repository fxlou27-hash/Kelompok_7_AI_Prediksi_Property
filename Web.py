"""Harga Rumah Surabaya - aplikasi web Kelompok 7 (Streamlit).

Jalankan lokal :  streamlit run Web.py
Berkas di folder repo:
    models.joblib                      dict {"xgb": Pipeline, "catb": Pipeline, "rf": Pipeline} hasil Train.py
    Data_Harga_Rumah_Surabaya.csv      data asli: preprocessing ulang (identik Train.py) untuk input, evaluasi, statistik kecamatan
    data/surabaya_kecamatan.geojson    batas kecamatan untuk peta
    xgb_/rf_/catb_learning_curve.png   kurva pembelajaran hasil Train.py
Preprocessing di web.py DIREPLIKASI dari Train.py (hapus duplikat, buang data tak logis, trimming harga/m2, winsorizing luas,
imputasi median Daya Listrik + penanda, fitur rasio) dengan random_state=42, sehingga batas clip/median/split sama persis.
Semua angka evaluasi (MAE/RMSE/R2 uji, baseline, feature importance) DIHITUNG LANGSUNG dari models.joblib.
Satu-satunya angka tetap adalah validasi silang (CV): butuh pelatihan ulang, jadi disalin dari keluaran Train.py.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pandas.api.types import is_numeric_dtype
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Harga Rumah Surabaya", page_icon="🏠", layout="wide")

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models.joblib"
CSV_PATH = BASE / "Data_Harga_Rumah_Surabaya.csv"
GEOJSON_PATH = BASE / "data" / "surabaya_kecamatan.geojson"

# ----------------------------------------------------------------------------- konstanta
FITUR = ["Kecamatan", "Kamar Tidur", "Kamar Mandi", "Luas Tanah", "Luas Bangunan", "Sertifikat", "Daya Listrik",
         "Ruang Makan", "Ruang Tamu", "Jumlah Lantai", "Hadap", "Terjangkau Internet", "Lebar Jalan", "Sumber Air",
         "Hook", "Kondisi Properti", "Daya_hilang", "Rasio_Bangunan_Tanah"]      # urutan sama dengan saat training
KOLOM_TEKS = ["Kecamatan", "Sertifikat", "Ruang Makan", "Ruang Tamu", "Hadap", "Terjangkau Internet", "Lebar Jalan",
              "Sumber Air", "Hook", "Kondisi Properti"]
NA = "(tidak diketahui)"
MODE_DEFAULT = {"Sertifikat": "SHM - Sertifikat Hak Milik", "Ruang Makan": "Tidak", "Ruang Tamu": "Tidak", "Hadap": "Selatan",
                "Terjangkau Internet": "Ya", "Lebar Jalan": "2 Mobil", "Sumber Air": "PAM atau PDAM", "Hook": "Tidak",
                "Kondisi Properti": "Bagus"}                      # kategori terbanyak pada data

BASELINE = "Baseline (median harga latih)"
NAMA_MODEL = ["Random Forest", "XGBoost", "CatBoost", "Ensemble (XGBoost + CatBoost)"]
KUNCI_MODEL = {"Random Forest": "rf", "XGBoost": "xgb", "CatBoost": "catb"}
ENSEMBLE = NAMA_MODEL[3]                                                 # rata-rata prediksi log XGBoost dan CatBoost

# Validasi silang 5-fold pada data latih (RMSE skala log) - keluaran blok Cross-val di Train.py
CV = pd.DataFrame({"Model": ["Random Forest", "XGBoost", "CatBoost"],
                   "RMSE latih": [0.2050, 0.2879, 0.3067], "RMSE validasi silang": [0.3509, 0.3493, 0.3537]}).set_index("Model")
CV["Selisih (gap)"] = CV["RMSE validasi silang"] - CV["RMSE latih"]

def _baca_csv():
    if not CSV_PATH.exists():
        return None
    try:
        df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
        df.columns = df.columns.str.strip()
        return df
    except Exception:
        return None


def siapkan_data(df: pd.DataFrame) -> dict:
    """Replika preprocessing Train.py (urutan langkah sama, random_state=42)."""
    h = df.copy()
    h.columns = h.columns.str.strip()
    for c in ["Price", "Luas Bangunan", "Luas Tanah"]:
        if not is_numeric_dtype(h[c]):
            h[c] = h[c].astype(str).str.replace(r"[^0-9]", "", regex=True)
        h[c] = pd.to_numeric(h[c], errors="coerce")
    for c in ["Kamar Tidur", "Kamar Mandi", "Jumlah Lantai", "Daya Listrik"]:
        h[c] = pd.to_numeric(h[c], errors="coerce")
    for c in h.columns:
        if not is_numeric_dtype(h[c]):
            h[c] = h[c].str.strip()
    n_awal = len(h)
    h = h.drop_duplicates()
    n_dup = n_awal - len(h)
    h = h.dropna(subset=["Price", "Luas Bangunan", "Luas Tanah", "Kamar Tidur", "Kamar Mandi"])
    h = h.drop(columns=["Kondisi Perabotan"])
    lantai = h["Jumlah Lantai"].fillna(h["Jumlah Lantai"].max())
    tak_logis = h["Luas Bangunan"] > 2 * h["Luas Tanah"] * lantai
    h = h[~tak_logis]
    bersih = h.copy()
    X, y = h.drop(columns=["Price"]), np.log1p(h["Price"])
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.1, random_state=42)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.2, random_state=42)
    harga_m2 = np.expm1(y_tr) / X_tr["Luas Tanah"]
    lo, hi = harga_m2.quantile([0.001, 0.999])
    keep = harga_m2.between(lo, hi)
    X_tr, y_tr = X_tr[keep].copy(), y_tr[keep]
    X_va, X_te = X_va.copy(), X_te.copy()
    clip = {}
    for c in ["Luas Tanah", "Luas Bangunan"]:
        clip[c] = [float(v) for v in X_tr[c].quantile([0.01, 0.99])]
        for d in (X_tr, X_va, X_te):
            d[c] = d[c].clip(*clip[c])
    median_daya = float(X_tr["Daya Listrik"].median())
    for d in (X_tr, X_va, X_te):
        d["Daya_hilang"] = d["Daya Listrik"].isna().astype(int)
        d["Daya Listrik"] = d["Daya Listrik"].fillna(median_daya)
        d["Rasio_Bangunan_Tanah"] = d["Luas Bangunan"] / d["Luas Tanah"]
    kat = {c: sorted(X_tr[c].dropna().astype(str).unique()) for c in KOLOM_TEKS}
    return {"Xtr": X_tr[FITUR], "Xva": X_va[FITUR], "Xte": X_te[FITUR], "ytr": y_tr, "yva": y_va, "yte": y_te, "clip": clip,
            "median_daya": median_daya, "kat": kat, "bersih": bersih, "n_awal": n_awal, "n_dup": n_dup, "n_tak_logis": int(tak_logis.sum()),
            "n_trim": int((~keep).sum())}


@st.cache_data(show_spinner="Membaca dan membersihkan data ...")
def data_siap():
    """Hasil siapkan_data atau None bila CSV tidak ada / gagal dibaca."""
    df = _baca_csv()
    if df is None:
        return None
    try:
        return siapkan_data(df)
    except Exception:
        return None


def data_bersih():
    """(fitur, log harga, harga asli) data setelah dibersihkan (nilai asli, belum di-clip) untuk statistik dan eksplorasi."""
    s = data_siap()
    if s is None:
        return None
    b = s["bersih"]
    return b.drop(columns=["Price"]), np.log1p(b["Price"]), b["Price"]


@st.cache_resource(show_spinner="Memuat model ...")
def muat_model():
    """Return (dict model | None, pesan galat | None). Galat versi library ditampilkan apa adanya agar mudah dilacak."""
    if not MODEL_PATH.exists():
        return None, f"Berkas model tidak ditemukan: {MODEL_PATH.name}. Letakkan models.joblib satu folder dengan web.py."
    try:
        obj = joblib.load(MODEL_PATH)
    except Exception as e:                                               # biasanya beda versi scikit-learn / xgboost / catboost
        return None, f"Model gagal dimuat ({type(e).__name__}: {e}). Samakan versi library dengan requirements.txt."
    if not isinstance(obj, dict) or not any(k in obj for k in KUNCI_MODEL.values()):
        return None, "Isi models.joblib tidak dikenali (diharapkan dict dengan kunci 'rf', 'xgb', 'catb')."
    return obj, None


@st.cache_data(show_spinner=False)
def kategori_form(_models) -> dict[str, list[str]]:
    """Daftar kategori tiap kolom teks = kategori pada data latih (sama dengan CategoricalDtype saat training)."""
    d = data_siap()
    return dict(d["kat"]) if d is not None else {}


def _metrik(yte, p) -> dict:
    """Metrik skala log (utama) dan skala Rupiah (juta) - sama dengan fungsi metrik di Train.py."""
    a_idr, p_idr = np.expm1(np.asarray(yte, dtype=float)), np.expm1(np.asarray(p, dtype=float))
    return {"MAE": mean_absolute_error(yte, p), "RMSE": float(np.sqrt(mean_squared_error(yte, p))), "R2": r2_score(yte, p),
            "MAE_Rp": mean_absolute_error(a_idr, p_idr) / 1e6, "RMSE_Rp": float(np.sqrt(mean_squared_error(a_idr, p_idr))) / 1e6,
            "R2_Rp": r2_score(a_idr, p_idr)}


def _pohon_terbaik(models) -> dict[str, int]:
    """Iterasi/jumlah pohon terbaik pada data validasi (sama dengan garis merah pada kurva pembelajaran)."""
    out = {}
    try:
        out["XGBoost"] = int(models["xgb"].named_steps["model"].best_iteration) + 1
    except Exception:
        pass
    try:
        out["CatBoost"] = int(models["catb"].named_steps["model"].get_best_iteration()) + 1
    except Exception:
        pass
    return out


@st.cache_data(show_spinner="Menghitung evaluasi dari model ...")
def evaluasi_live(_models):
    """MAE/RMSE/R2 pada data uji + baseline + feature importance, dihitung dari model yang dimuat (bukan angka tempelan)."""
    s = data_siap()
    if s is None or not _models:
        return None
    Xte, yte = s["Xte"], s["yte"]
    kat = kategori_form(_models)
    pred = {n: _models[k].predict(siapkan(Xte, k, kat)) for n, k in KUNCI_MODEL.items() if k in _models}
    if "XGBoost" in pred and "CatBoost" in pred:
        pred[NAMA_MODEL[3]] = (pred["XGBoost"] + pred["CatBoost"]) / 2
    pred[BASELINE] = np.full(len(yte), float(np.median(s["ytr"])))             # DummyRegressor(strategy="median") pada Train.py
    metrik = pd.DataFrame({n: _metrik(yte, p) for n, p in pred.items()}).T.sort_values("RMSE")
    metrik.index.name = "Model"
    fi = {}
    if "rf" in _models:                                                  # kolom one-hot/penanda digabung ke fitur asal (seperti Train.py)
        rf = _models["rf"]
        nama = rf.named_steps["prep"].get_feature_names_out()
        imp = pd.Series(rf.named_steps["model"].feature_importances_, index=nama)
        fi["Random Forest"] = pd.Series({c: imp[[n for n in nama if f"__{c}_" in n or n.endswith(f"_{c}")]].sum() for c in FITUR})
    for n, k in (("XGBoost", "xgb"), ("CatBoost", "catb")):
        if k in _models:
            fi[n] = pd.Series(_models[k].named_steps["model"].feature_importances_, index=FITUR)
    ganti = {"Rasio_Bangunan_Tanah": "Rasio Bangunan/Tanah", "Daya_hilang": "Penanda Daya Listrik kosong"}
    fi = {n: (v / v.sum()).rename(index=ganti) for n, v in fi.items()}
    terbaik = _pohon_terbaik(_models)
    if "rf" in _models:                                                  # jumlah pohon RF dengan RMSE validasi terendah (seperti Train.py)
        try:
            rf = _models["rf"]
            Xv = rf[:-1].transform(siapkan(s["Xva"], "rf", kat))
            tp = np.array([t.predict(Xv) for t in rf.named_steps["model"].estimators_])
            cum = np.cumsum(tp, axis=0) / np.arange(1, len(tp) + 1)[:, None]
            terbaik["Random Forest"] = int(np.argmin(np.sqrt(((cum - np.asarray(s["yva"])) ** 2).mean(axis=1)))) + 1
        except Exception:
            pass
    return {"metrik": metrik, "fi": fi, "n_uji": len(yte), "n_data": len(s["bersih"]), "n_kec": int(s["bersih"]["Kecamatan"].nunique()), "terbaik": terbaik}


@st.cache_data(show_spinner=False)
def data_kecamatan(_models) -> pd.DataFrame:
    """Harga tipikal per kecamatan: median harga pada dataset yang sudah dibersihkan."""
    d = data_bersih()
    if d is None:
        return pd.DataFrame(columns=["Kecamatan", "Harga", "Jumlah data", "Rata-rata", "Sumber"])
    g = pd.DataFrame({"Kecamatan": d[0]["Kecamatan"].astype(str).str.lower(), "Harga": d[2].values})
    r = g.groupby("Kecamatan")["Harga"].agg(["median", "count", "mean"]).reset_index()
    r.columns = ["Kecamatan", "Harga", "Jumlah data", "Rata-rata"]
    r["Sumber"] = "Median harga pada dataset"
    return r


@st.cache_data(show_spinner=False)
def muat_geojson():
    if not GEOJSON_PATH.exists():
        return None
    try:
        return json.loads(GEOJSON_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


# ----------------------------------------------------------------------------- utilitas
def _id(x: float, desimal: int = 0) -> str:
    return f"{x:,.{desimal}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def rp(v: float) -> str:
    if v >= 1e9:
        return f"Rp {_id(v / 1e9, 2)} miliar"
    return f"Rp {_id(v / 1e6, 0)} juta"


def rp_penuh(v: float) -> str:
    return f"Rp {_id(round(v))}"


def bangun_input(v: dict, par: dict | None = None) -> pd.DataFrame:
    """Terapkan preprocessing Train.py pada satu rumah: winsorizing luas (batas data latih), Daya_hilang + median, lalu rasio."""
    par = par or data_siap()
    lt = float(np.clip(v["Luas Tanah"], *par["clip"]["Luas Tanah"]))
    lb = float(np.clip(v["Luas Bangunan"], *par["clip"]["Luas Bangunan"]))
    daya = v.get("Daya Listrik", np.nan)
    hilang = int(pd.isna(daya))
    baris = {c: v.get(c, np.nan) for c in FITUR}
    baris.update({"Luas Tanah": lt, "Luas Bangunan": lb, "Daya Listrik": par["median_daya"] if hilang else float(daya),
                  "Daya_hilang": hilang, "Rasio_Bangunan_Tanah": lb / lt})
    return pd.DataFrame([baris], columns=FITUR)


def catatan_clip(v: dict, par: dict | None = None) -> list[str]:
    """Pesan bila luas yang diisi di luar rentang data latih (nilai dipotong ke batas, sama seperti saat training)."""
    par = par or data_siap()
    out = []
    for c, satuan in (("Luas Tanah", "luas tanah"), ("Luas Bangunan", "luas bangunan")):
        lo, hi = par["clip"][c]
        if not lo <= v[c] <= hi:
            out.append(f"{satuan.capitalize()} {_id(v[c])} m² di luar rentang data latih ({_id(lo)}–{_id(hi)} m²); model memakai batas terdekat "
                       f"({_id(min(max(v[c], lo), hi))} m²).")
    return out


def siapkan(df: pd.DataFrame, kunci: str, kategori: dict) -> pd.DataFrame:
    """Format fitur persis seperti saat training tiap model (lihat Train.py)."""
    d = df[FITUR].copy()
    for c in FITUR:
        if c not in KOLOM_TEKS:
            d[c] = d[c].astype(int if c == "Daya_hilang" else float)
    if kunci == "xgb":                                                   # tipe category, NaN dibiarkan
        for c in KOLOM_TEKS:
            d[c] = pd.Categorical(d[c], categories=kategori.get(c) or sorted(d[c].dropna().unique()))
    else:
        for c in KOLOM_TEKS:
            d[c] = d[c].astype(object)
        if kunci == "catb":                                              # kategori kosong -> "Missing"
            for c in KOLOM_TEKS:
                d[c] = d[c].where(d[c].notna(), "Missing")
    return d


def prediksi_log(models: dict, df: pd.DataFrame, kategori: dict, nama: list[str] | None = None) -> dict[str, float]:
    """Prediksi (skala log) tiap model yang diminta; default semua model dasar. Ensemble = rata-rata log XGBoost dan CatBoost."""
    minta = list(nama or KUNCI_MODEL)
    perlu = set(minta) | ({"XGBoost", "CatBoost"} if ENSEMBLE in minta else set())
    dasar = {}
    for n, k in KUNCI_MODEL.items():
        if n in perlu and k in models:
            dasar[n] = float(models[k].predict(siapkan(df, k, kategori))[0])
    if ENSEMBLE in minta and "XGBoost" in dasar and "CatBoost" in dasar:
        dasar[ENSEMBLE] = (dasar["XGBoost"] + dasar["CatBoost"]) / 2
    return {n: dasar[n] for n in minta if n in dasar}                    # urutan sesuai permintaan


def model_tersedia(models: dict) -> list[str]:
    """Model yang bisa dipilih di tab Prediksi/Peta; ensemble butuh XGBoost dan CatBoost sekaligus."""
    ada = []
    for m in PREDIKSI_MODEL:
        if m == ENSEMBLE:
            if "xgb" in models and "catb" in models:
                ada.append(m)
        elif KUNCI_MODEL[m] in models:
            ada.append(m)
    return ada


# ----------------------------------------------------------------------------- tampilan
BIRU = "#2563eb"
CSS = """<style>
.block-container{max-width:1280px;padding-top:2.2rem;padding-bottom:3rem}
footer{visibility:hidden}
.eyebrow{font-size:.88rem;font-weight:700;letter-spacing:.28em;text-transform:uppercase;color:#475569}
.judul{font-size:1.9rem;font-weight:800;line-height:1.15;margin:.55rem 0 .45rem;color:#0f172a}
.sub{color:#475569;font-size:1.08rem;max-width:600px;line-height:1.6}
.garis{border:0;border-top:1.5px solid #bfdbfe;margin:1.3rem 0}
.kpi .angka{font-size:2.5rem;font-weight:800;line-height:1.1;color:#1e3a8a}
.kpi .ket{color:#64748b;font-size:.95rem}
.banner{border:1.5px solid #93c5fd;background:#eff6ff;border-radius:18px;padding:18px 24px;color:#0f172a;line-height:1.7}
.pill{display:inline-block;background:#1d4ed8;color:#fff;border-radius:999px;padding:3px 13px;font-size:.78rem;font-weight:800;letter-spacing:.07em;text-transform:uppercase;margin-right:10px}
.kosong{border:1.5px dashed #93c5fd;border-radius:18px;padding:28px 30px;color:#334155;line-height:1.7;font-size:1.05rem}
.hasil{background:linear-gradient(135deg,#1e40af,#2563eb);color:#fff;border-radius:22px;padding:28px 32px}
.hasil .label{font-size:.85rem;letter-spacing:.2em;text-transform:uppercase;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
.hasil .pill{background:#fff;color:#1d4ed8;margin:0;letter-spacing:.08em}
.hasil .angka{font-size:3.5rem;font-weight:800;line-height:1.15;margin:.6rem 0 .3rem}
.hasil .kisaran{font-size:1.1rem;opacity:.95}
.catatan{color:#64748b;font-size:.86rem;margin:.55rem 0 1rem}
.mini{border:1.5px solid #dbeafe;border-radius:16px;padding:14px 18px;background:#fff}
.mini .mt{color:#334155;font-weight:700;font-size:.92rem}
.mini .mv{font-size:1.5rem;font-weight:800;color:#1e3a8a;margin-top:6px}
[data-testid="stForm"]{border:0;padding:0}
div[data-testid="stVerticalBlockBorderWrapper"]{border-radius:20px}
.stButton>button,[data-testid="stFormSubmitButton"] button{border-radius:999px;padding:.55rem 1.7rem;font-weight:700}
button[data-baseweb="tab"] p{font-weight:600;font-size:1rem}
</style>"""
PREDIKSI_MODEL = NAMA_MODEL                                               # empat pilihan model pada tab Prediksi
ACUAN = {"Luas Tanah": 100.0, "Luas Bangunan": 120.0, "Kamar Tidur": 3, "Kamar Mandi": 2}
MIN_DATA_KEC = 30                                                         # di bawah ini, estimasi kecamatan diberi peringatan


def kartu_mini(judul: str, nilai: str, bantuan: str = "") -> str:
    return f'<div class="mini" title="{bantuan}"><div class="mt">{judul}</div><div class="mv">{nilai}</div></div>'


@st.cache_data(show_spinner=False)
def default_detail(_models) -> dict:
    """Nilai bawaan kolom detail: kategori terbanyak dan median numerik pada data (bukan angka karangan)."""
    out = {c: MODE_DEFAULT.get(c, NA) for c in KOLOM_TEKS[1:]}
    out.update({"Daya Listrik": 2200, "Jumlah Lantai": 2})
    d, s = data_bersih(), data_siap()
    if d is not None:
        X = d[0]
        for c in KOLOM_TEKS[1:]:
            m = X[c].mode(dropna=True)
            if len(m):
                out[c] = str(m.iloc[0])
        out["Daya Listrik"] = int(min(max(round(s["median_daya"]), 450), 50000))
        out["Jumlah Lantai"] = int(min(max(round(X["Jumlah Lantai"].median()), 1), 10)) if X["Jumlah Lantai"].notna().any() else 2
    return out


def prediksi_batch(models: dict, nama: str, baris: list[dict], kategori: dict) -> np.ndarray:
    par = data_siap()
    df = pd.concat([bangun_input(v, par) for v in baris], ignore_index=True)
    if nama == ENSEMBLE:
        return (models["xgb"].predict(siapkan(df, "xgb", kategori)) + models["catb"].predict(siapkan(df, "catb", kategori))) / 2
    kunci = KUNCI_MODEL[nama]
    return models[kunci].predict(siapkan(df, kunci, kategori))


# ----------------------------------------------------------------------------- header
def header(d):
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">Kelompok 7 · Prediksi Properti</div><div class="judul">Harga Rumah Surabaya</div>'
                '<div class="sub">Estimasi harga rumah berdasarkan kecamatan, luas, dan jumlah kamar, serta sebaran harga antar kecamatan.</div>'
                '<hr class="garis">', unsafe_allow_html=True)
    n, kec, med = ("-", "-", "-") if d is None else (_id(len(d[0])), str(d[0]["Kecamatan"].nunique()), rp(float(d[2].median())))
    c = st.columns([1, 1, 1.6, 3])
    for kol, (angka, ket) in zip(c, [(n, "data iklan rumah"), (kec, "kecamatan"), (med, "median harga")]):
        kol.markdown(f'<div class="kpi"><div class="angka">{angka}</div><div class="ket">{ket}</div></div>', unsafe_allow_html=True)
    st.markdown('<hr class="garis">', unsafe_allow_html=True)
    st.markdown('<div class="banner">Estimasi dihitung oleh model <b>Random Forest</b>, <b>XGBoost</b>, <b>CatBoost</b>, atau <b>ensemble XGBoost–CatBoost</b> '
                'hasil pelatihan (<code>Train.py</code>); pilih salah satu pada tab Prediksi. Perbandingan kinerja semua model ada di tab Performa Model.</div>', unsafe_allow_html=True)
    st.write("")


# ----------------------------------------------------------------------------- tab prediksi
def inisialisasi_form(kategori, kec_label, dflt, tersedia, ev):
    ss = st.session_state
    ss.setdefault("in_Kecamatan", next(iter(kec_label)))
    for k, v in {"in_Luas Tanah": ACUAN["Luas Tanah"], "in_Luas Bangunan": ACUAN["Luas Bangunan"], "in_Kamar Tidur": ACUAN["Kamar Tidur"],
                 "in_Kamar Mandi": ACUAN["Kamar Mandi"], "in_lantai_tahu": True, "in_Jumlah Lantai": dflt["Jumlah Lantai"],
                 "in_daya_tahu": True, "in_Daya Listrik": dflt["Daya Listrik"]}.items():
        ss.setdefault(k, v)
    for c in KOLOM_TEKS[1:]:
        pilihan = [NA] + kategori.get(c, [])
        ss.setdefault(f"in_{c}", dflt.get(c) if dflt.get(c) in pilihan else NA)
    if ev is not None:                                                    # model bawaan = RMSE uji terkecil di antara pilihan
        ss.setdefault("model_utama", ev["metrik"].loc[[m for m in tersedia if m in ev["metrik"].index], "RMSE"].idxmin())
    ss.setdefault("model_utama", tersedia[0])


def tab_prediksi(models, kategori, dflt, tersedia):
    kec_label = {k.title(): k for k in kategori["Kecamatan"]}
    ev = evaluasi_live(models)
    inisialisasi_form(kategori, kec_label, dflt, tersedia, ev)

    def opsi(c):
        return [NA] + kategori.get(c, [])

    kiri, kanan = st.columns([5, 6], gap="large")
    with kiri:
        with st.container(border=True):
            with st.form("form_prediksi", border=False):
                st.radio("Model prediksi", tersedia, horizontal=True, key="model_utama")
                kec = st.selectbox("Kecamatan", list(kec_label), key="in_Kecamatan")
                a, b = st.columns(2)
                lt = a.number_input("Luas tanah (m²)", min_value=10.0, max_value=10000.0, step=5.0, key="in_Luas Tanah")
                lb = b.number_input("Luas bangunan (m²)", min_value=10.0, max_value=10000.0, step=5.0, key="in_Luas Bangunan")
                a, b = st.columns(2)
                kt = a.number_input("Kamar tidur", min_value=1, max_value=20, step=1, key="in_Kamar Tidur")
                km = b.number_input("Kamar mandi", min_value=1, max_value=20, step=1, key="in_Kamar Mandi")
                with st.expander("Detail tambahan (opsional)"):
                    st.caption("Bawaan = nilai terbanyak/median pada data. Pilih “(tidak diketahui)” bila datanya tidak ada.")
                    e1, e2 = st.columns(2)
                    with e1:
                        sert = st.selectbox("Sertifikat", opsi("Sertifikat"), key="in_Sertifikat")
                        kondisi = st.selectbox("Kondisi properti", opsi("Kondisi Properti"), key="in_Kondisi Properti")
                        hadap = st.selectbox("Hadap", opsi("Hadap"), key="in_Hadap")
                        jalan = st.selectbox("Lebar jalan", opsi("Lebar Jalan"), key="in_Lebar Jalan")
                        air = st.selectbox("Sumber air", opsi("Sumber Air"), key="in_Sumber Air")
                        hook = st.selectbox("Hook (posisi sudut)", opsi("Hook"), key="in_Hook")
                    with e2:
                        lantai_tahu = st.checkbox("Jumlah lantai diketahui", key="in_lantai_tahu")
                        lantai = st.number_input("Jumlah lantai", min_value=1, max_value=10, step=1, key="in_Jumlah Lantai")
                        daya_tahu = st.checkbox("Daya listrik diketahui", key="in_daya_tahu")
                        daya = st.number_input("Daya listrik (VA)", min_value=450, max_value=50000, step=100, key="in_Daya Listrik")
                        makan = st.selectbox("Ruang makan", opsi("Ruang Makan"), key="in_Ruang Makan")
                        tamu = st.selectbox("Ruang tamu", opsi("Ruang Tamu"), key="in_Ruang Tamu")
                        net = st.selectbox("Terjangkau internet", opsi("Terjangkau Internet"), key="in_Terjangkau Internet")
                kirim = st.form_submit_button("Hitung estimasi", type="primary")

    with kanan:
        if kirim:
            def nilai(x):
                return np.nan if x == NA else x
            v = {"Kecamatan": kec_label[kec], "Kamar Tidur": kt, "Kamar Mandi": km, "Luas Tanah": lt, "Luas Bangunan": lb, "Sertifikat": nilai(sert),
                 "Daya Listrik": daya if daya_tahu else np.nan, "Ruang Makan": nilai(makan), "Ruang Tamu": nilai(tamu), "Jumlah Lantai": lantai if lantai_tahu else np.nan,
                 "Hadap": nilai(hadap), "Terjangkau Internet": nilai(net), "Lebar Jalan": nilai(jalan), "Sumber Air": nilai(air), "Hook": nilai(hook),
                 "Kondisi Properti": nilai(kondisi)}
            par = data_siap()
            df = bangun_input(v, par)
            try:
                st.session_state["hasil"] = {"df": df, "log": prediksi_log(models, df, kategori, tersedia), "utama": st.session_state["model_utama"],
                                             "kec": v["Kecamatan"], "lb": float(lb), "catatan": catatan_clip(v, par)}
            except Exception as e:
                st.error(f"Prediksi gagal ({type(e).__name__}: {e}). Periksa kesesuaian versi library dengan requirements.txt.")
        h = st.session_state.get("hasil")
        if not h:
            st.markdown('<div class="kosong">Isi data rumah di sebelah kiri, lalu tekan <b>Hitung estimasi</b>. Hasil dan perbandingannya dengan harga di '
                        'kecamatan tersebut akan tampil di sini.</div>', unsafe_allow_html=True)
            st.caption("Hasil merupakan estimasi berdasarkan pola pada data, bukan penetapan harga resmi.")
        else:
            tampil_hasil(h, models, ev)


def tampil_hasil(h, models, ev):
    utama = h["utama"] if h["utama"] in h["log"] else next(iter(h["log"]))
    log_p = h["log"][utama]
    harga = float(np.expm1(log_p))
    rmse = float(ev["metrik"].loc[utama, "RMSE"]) if ev is not None and utama in ev["metrik"].index else None
    kisaran = f'<div class="kisaran">Kisaran {rp(float(np.expm1(log_p - rmse)))} – {rp(float(np.expm1(log_p + rmse)))}</div>' if rmse else ""
    st.markdown(f'<div class="hasil"><div class="label">Estimasi harga, {h["kec"].title()} <span class="pill">{utama}</span></div>'
                f'<div class="angka">{rp(harga)}</div>{kisaran}</div>', unsafe_allow_html=True)
    for pesan in h.get("catatan", []):
        st.info(pesan)
    st.markdown(f'<div class="catatan">Kisaran = estimasi ± 1 RMSE uji model pada skala log (indikatif, bukan selang kepercayaan statistik). '
                'Hasil merupakan estimasi berdasarkan pola pada data, bukan penetapan harga resmi.</div>', unsafe_allow_html=True)
    k1, k2 = st.columns(2)
    k1.markdown(kartu_mini("Prediksi (skala log)", _id(log_p, 4), "Keluaran langsung model: log(1 + harga)."), unsafe_allow_html=True)
    k2.markdown(kartu_mini("Harga asli (Rp)", rp_penuh(harga), "Prediksi log dikembalikan ke Rupiah: e^prediksi - 1."), unsafe_allow_html=True)
    st.caption(f"Model memprediksi log(1 + harga). Harga asli = e^{_id(log_p, 4)} − 1 = {rp_penuh(harga)}. "
               "Nilai log ditampilkan dibulatkan 4 desimal, jadi hitungan manual dengan angka itu bisa selisih tipis.")
    stat = data_kecamatan(models)
    t = stat[stat["Kecamatan"] == h["kec"]]
    med_kec = float(t["Harga"].iloc[0]) if len(t) else None
    c = st.columns(3)
    c[0].markdown(kartu_mini("Median kecamatan", rp(med_kec) if med_kec else "-", "Dari data iklan rumah pada dataset."), unsafe_allow_html=True)
    c[1].markdown(kartu_mini("Per m² bangunan", rp(harga / h["lb"]), "Estimasi harga dibagi luas bangunan."), unsafe_allow_html=True)
    c[2].markdown(kartu_mini("Dibanding median", f"{(harga / med_kec - 1) * 100:+.0f}%" if med_kec else "-", "Selisih estimasi terhadap median kecamatan."), unsafe_allow_html=True)
    n = t["Jumlah data"].iloc[0] if len(t) else np.nan
    if pd.notna(n) and n < MIN_DATA_KEC:
        st.warning(f"Data {h['kec'].title()} hanya {int(n)} baris (kurang dari {MIN_DATA_KEC}); estimasi dan median kecamatan ini kurang dapat diandalkan.")
    if len(h["log"]) > 1:
        with st.expander("Bandingkan semua model"):
            tab = pd.DataFrame({"Model": list(h["log"]), "Prediksi (log)": [_id(x, 4) for x in h["log"].values()],
                                "Estimasi (Rp)": [rp(float(np.expm1(x))) for x in h["log"].values()],
                                "Selisih vs model terpilih": [f"{(np.expm1(x) / harga - 1) * 100:+.1f}%".replace(".", ",") for x in h["log"].values()]})
            st.dataframe(tab, hide_index=True)
    with st.expander("Data masukan yang dikirim ke model"):
        st.dataframe(h["df"].T.rename(columns={0: "Nilai"}).astype(str))


# ----------------------------------------------------------------------------- tab peta
def _choropleth():
    return (go.Choroplethmap, "map") if hasattr(go, "Choroplethmap") else (go.Choroplethmapbox, "mapbox")


def buat_peta(m: pd.DataFrame, geo: dict, judul_warna: str) -> go.Figure:
    """Peta choropleth interaktif: batas dari geojson, warna biru = nilai. Kecamatan tanpa data berwarna abu-abu."""
    Trace, kunci = _choropleth()
    semua = [f["properties"]["kecamatan"] for f in geo["features"]]
    fig = go.Figure()
    fig.add_trace(Trace(geojson=geo, locations=semua, z=[0] * len(semua), featureidkey="properties.kecamatan", showscale=False,
                        colorscale=[[0, "#e2e8f0"], [1, "#e2e8f0"]], marker=dict(line=dict(width=0.6, color="white")), hoverinfo="skip"))
    z = m["nilai"].astype(float)
    fig.add_trace(Trace(geojson=geo, locations=m["Nama"], z=z, featureidkey="properties.kecamatan", colorscale="Blues",
                        zmin=float(z.min()), zmax=float(np.nanquantile(z, 0.95)) if len(z) > 4 else float(z.max()), marker=dict(line=dict(width=0.6, color="white"), opacity=0.88),
                        colorbar=dict(title=dict(text=judul_warna), thickness=14, len=0.7), customdata=m[["hover"]].to_numpy(),
                        hovertemplate="<b>%{location}</b><br>%{customdata[0]}<extra></extra>"))
    fig.update_layout(**{kunci: dict(style="carto-positron", center=dict(lat=-7.275, lon=112.72), zoom=10.3)},
                      margin=dict(l=0, r=0, t=0, b=0), height=580, paper_bgcolor="white")
    return fig


def tab_peta(models, kategori, dflt, tersedia):
    d = data_kecamatan(models)
    geo = muat_geojson()
    if d.empty:
        st.error("Data kecamatan tidak tersedia (butuh Data_Harga_Rumah_Surabaya.csv).")
        return
    if geo is None:
        st.error("Berkas data/surabaya_kecamatan.geojson tidak ditemukan atau rusak.")
        return
    ada_stat = d["Jumlah data"].notna().any()
    opsi = (["Median harga", "Rata-rata harga", "Jumlah data"] if ada_stat else ["Median harga"]) + ["Estimasi model (rumah acuan)"]
    pilih = st.radio("Nilai yang ditampilkan", opsi, horizontal=True, key="peta_opsi")
    d = d.copy()
    d["Nama"] = d["Kecamatan"].str.title()
    d["jumlah"] = d["Jumlah data"].fillna(0).astype(int).astype(str).where(d["Jumlah data"].notna(), "-")
    if pilih == "Median harga":
        d["nilai"], satuan = d["Harga"] / 1e9, "miliar Rp"
        d["teks"] = "Median harga=" + d["Harga"].map(rp)
    elif pilih == "Rata-rata harga":
        d["nilai"], satuan = d["Rata-rata"] / 1e9, "miliar Rp"
        d["teks"] = "Rata-rata harga=" + d["Rata-rata"].map(rp)
    elif pilih == "Jumlah data":
        d["nilai"], satuan = d["Jumlah data"], "jumlah data"
        d["teks"] = "Jumlah data=" + d["jumlah"]
    else:
        a, b, c, e, f = st.columns([1.3, 1, 1, 1, 1])
        nm = a.radio("Model", tersedia, horizontal=True, key="peta_model")
        lt = b.number_input("Luas tanah (m²)", 10.0, 10000.0, ACUAN["Luas Tanah"], 5.0, key="peta_lt")
        lb = c.number_input("Luas bangunan (m²)", 10.0, 10000.0, ACUAN["Luas Bangunan"], 5.0, key="peta_lb")
        kt = e.number_input("Kamar tidur", 1, 20, ACUAN["Kamar Tidur"], key="peta_kt")
        km = f.number_input("Kamar mandi", 1, 20, ACUAN["Kamar Mandi"], key="peta_km")
        kecs = [k for k in kategori["Kecamatan"] if k in set(d["Kecamatan"])] or list(kategori["Kecamatan"])
        base = {"Kamar Tidur": kt, "Kamar Mandi": km, "Luas Tanah": lt, "Luas Bangunan": lb, "Daya Listrik": dflt["Daya Listrik"], "Jumlah Lantai": dflt["Jumlah Lantai"],
                **{c: dflt[c] for c in KOLOM_TEKS[1:]}}
        pred = np.expm1(prediksi_batch(models, nm, [{**base, "Kecamatan": k} for k in kecs], kategori))
        d = d.merge(pd.DataFrame({"Kecamatan": kecs, "Estimasi": pred}), on="Kecamatan", how="inner")
        d["nilai"], satuan = d["Estimasi"] / 1e9, "miliar Rp"
        d["teks"] = f"Estimasi {nm}=" + d["Estimasi"].map(rp)
        st.caption(f"Estimasi harga rumah yang sama (luas tanah {_id(lt)} m², bangunan {_id(lb)} m², {kt} KT, {km} KM, detail lain = nilai terbanyak data) "
                   "di tiap kecamatan, sehingga selisihnya hanya berasal dari lokasi.")
    d["hover"] = d["teks"] + ("" if pilih == "Jumlah data" or not ada_stat else "<br>Jumlah data=" + d["jumlah"])
    st.plotly_chart(buat_peta(d, geo, satuan))
    st.caption("Warna dipotong pada persentil 95 agar perbedaan antar kecamatan lain tetap terlihat; nilai asli ada pada tooltip. "
               "Kecamatan abu-abu tidak ada dalam dataset. Geser dan zoom untuk menjelajah.")
    urut = d.sort_values("nilai", ascending=False)
    st.altair_chart(alt.Chart(urut).mark_bar(color=BIRU).encode(
        x=alt.X("Nama:N", sort="-y", title=None), y=alt.Y("nilai:Q", title=satuan), tooltip=["Nama", "teks"]).properties(height=300))
    tabel = urut[["Nama", "teks"]].rename(columns={"Nama": "Kecamatan", "teks": pilih})
    tabel[pilih] = tabel[pilih].str.split("=", n=1).str[1]
    if pilih != "Jumlah data" and ada_stat:
        tabel["Jumlah data"] = urut["jumlah"].values
    st.dataframe(tabel, hide_index=True)


# ----------------------------------------------------------------------------- tab performa
def tab_performa(models):
    ev = evaluasi_live(models)
    if ev is None:
        st.info("Evaluasi dihitung dari CSV; Data_Harga_Rumah_Surabaya.csv tidak ditemukan di folder Web.py.")
        return
    metrik = ev["metrik"]
    model_saja = metrik.drop(index=BASELINE, errors="ignore")
    st.subheader("Perbandingan model")
    st.caption(f"Dihitung langsung dari models.joblib pada {_id(ev['n_uji'])} data uji (split dan preprocessing sama dengan Train.py, random_state=42). "
               "MAE dan RMSE dalam skala log(1 + harga); makin kecil makin baik. R² makin besar makin baik.")
    c = st.columns(3)
    for kol, (jdl, kolm, fn) in zip(c, [("MAE terkecil", "MAE", "idxmin"), ("RMSE terkecil", "RMSE", "idxmin"), ("R² tertinggi", "R2", "idxmax")]):
        pilih = getattr(model_saja[kolm], fn)()
        kol.markdown(kartu_mini(jdl, f"{model_saja.loc[pilih, kolm]:.4f}".replace(".", ","), pilih), unsafe_allow_html=True)
    st.write("")
    tab = metrik.copy()
    tab["Perkiraan galat relatif (e^MAE - 1)"] = np.expm1(tab["MAE"]) * 100
    st.dataframe(tab, column_config={
        "MAE": st.column_config.NumberColumn("MAE (log)", format="%.4f"), "RMSE": st.column_config.NumberColumn("RMSE (log)", format="%.4f"),
        "R2": st.column_config.NumberColumn("R² (log)", format="%.4f"),
        "MAE_Rp": st.column_config.NumberColumn("MAE (Rp juta)", format="%.1f"), "RMSE_Rp": st.column_config.NumberColumn("RMSE (Rp juta)", format="%.1f"),
        "R2_Rp": st.column_config.NumberColumn("R² (Rupiah)", format="%.4f"),
        "Perkiraan galat relatif (e^MAE - 1)": st.column_config.NumberColumn(format="%.1f%%")})
    st.caption("Baseline = selalu menebak median harga data latih (DummyRegressor); model yang berguna harus jauh lebih baik dari baris ini. "
               "Kolom (Rp juta) dan R² (Rupiah) dihitung setelah prediksi dikembalikan ke Rupiah, sehingga rumah mahal berpengaruh lebih besar.")
    panjang = model_saja.reset_index().melt("Model", ["MAE", "RMSE"], var_name="Metrik", value_name="Nilai")
    st.altair_chart(alt.Chart(panjang).mark_bar().encode(
        x=alt.X("Model:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)), y="Nilai:Q", xOffset="Metrik:N",
        color=alt.Color("Metrik:N", scale=alt.Scale(range=["#93c5fd", "#1d4ed8"])), tooltip=["Model", "Metrik", alt.Tooltip("Nilai:Q", format=".4f")]).properties(height=300))
    st.subheader("Validasi silang 5-fold")
    st.dataframe(CV, column_config={k: st.column_config.NumberColumn(format="%.4f") for k in CV.columns})
    besar, kecil = CV["Selisih (gap)"].idxmax(), CV["Selisih (gap)"].idxmin()
    st.caption("Selisih (gap) = RMSE validasi silang − RMSE latih; gap besar menandakan model cenderung menghafal data latih. "
               f"{besar} gap terbesar ({CV.loc[besar, 'Selisih (gap)']:.4f}), {kecil} terkecil ({CV.loc[kecil, 'Selisih (gap)']:.4f}). "
               "Dihitung dengan kode Cross-val di Train.py (butuh pelatihan ulang, jadi disalin dari keluaran Train.py, tidak dapat dibaca dari models.joblib).")
    st.subheader("Kurva pembelajaran")
    kurva = [("XGBoost", "xgb_learning_curve.png", "iterasi"), ("Random Forest", "rf_learning_curve.png", "pohon"), ("CatBoost", "catb_learning_curve.png", "iterasi")]
    ada = [(n, BASE / f, u) for n, f, u in kurva if (BASE / f).exists()]
    if ada:
        for kol, (n, p, u) in zip(st.columns(len(ada)), ada):
            kol.image(str(p))
            t = ev["terbaik"].get(n)
            kol.caption(f"{n}: {u} terbaik pada data validasi = {t}." if t else n)
        st.caption("Garis biru = RMSE data latih, oranye putus-putus = RMSE validasi, garis merah = iterasi/jumlah pohon terbaik pada validasi. "
                   "Jarak antara kedua kurva menunjukkan seberapa besar model menghafal data latih. Bila garis merah berada di ujung kanan "
                   "(seperti CatBoost), early stopping belum sempat berhenti, jadi iterasi lebih banyak masih mungkin menurunkan error validasi.")
    else:
        st.info("Gambar kurva pembelajaran (xgb_/rf_/catb_learning_curve.png) tidak ditemukan di folder Web.py.")
    st.subheader("Tingkat kepentingan fitur")
    model = st.radio("Model", list(ev["fi"]), horizontal=True, key="fi_model")
    s = ev["fi"][model].sort_values(ascending=False)
    df = s.rename("Kontribusi").reset_index().rename(columns={"index": "Fitur"})
    st.altair_chart(alt.Chart(df).mark_bar(color=BIRU).encode(
        x=alt.X("Kontribusi:Q", axis=alt.Axis(format="%")), y=alt.Y("Fitur:N", sort="-x", title=None),
        tooltip=["Fitur", alt.Tooltip("Kontribusi:Q", format=".1%")]).properties(height=470))
    st.write("**Tiga fitur terpenting:** " + ", ".join(f"{r.Fitur} ({_id(r.Kontribusi * 100, 1)}%)" for r in df.head(3).itertuples()))
    st.caption("Dibaca langsung dari model dan dinormalkan agar jumlahnya 100%, sehingga urutan ketiga model dapat dibandingkan. "
               "Pada Random Forest, kolom one-hot dan penanda missing digabung kembali ke fitur aslinya. Ini menunjukkan seberapa besar fitur dipakai model, bukan hubungan sebab-akibat.")


# ----------------------------------------------------------------------------- tab eksplorasi
def tab_eksplorasi():
    d = data_bersih()
    if d is None:
        st.info("Eksplorasi data membutuhkan Data_Harga_Rumah_Surabaya.csv di folder web.py.")
        return
    df = d[0].copy()
    df["Harga"] = d[2].values
    st.subheader("Eksplorasi data")
    pilih = st.selectbox("Kecamatan", ["Semua kecamatan"] + sorted(k.title() for k in df["Kecamatan"].unique()), key="eks_kec")
    if pilih != "Semua kecamatan":
        df = df[df["Kecamatan"].str.title() == pilih]
    c = st.columns(4)
    for kol, (j, v) in zip(c, [("Jumlah data", _id(len(df))), ("Median harga", rp(float(df["Harga"].median()))),
                               ("Harga terendah", rp(float(df["Harga"].min()))), ("Harga tertinggi", rp(float(df["Harga"].max())))]):
        kol.markdown(kartu_mini(j, v), unsafe_allow_html=True)
    st.write("")
    if len(df) >= 5:
        v = df["Harga"].to_numpy()
        tepi = np.logspace(np.log10(v.min()), np.log10(v.max() * 1.0001), 31)
        cnt, _ = np.histogram(v, bins=tepi)
        hist = pd.DataFrame({"dari": tepi[:-1] / 1e9, "sampai": tepi[1:] / 1e9, "Jumlah": cnt})
        st.markdown("**Sebaran harga** (skala log)")
        st.altair_chart(alt.Chart(hist).mark_bar(color=BIRU).encode(
            x=alt.X("dari:Q", scale=alt.Scale(type="log"), title="Harga (miliar Rp)"), x2="sampai:Q", y=alt.Y("Jumlah:Q"),
            tooltip=[alt.Tooltip("dari:Q", format=".2f", title="Dari (miliar)"), alt.Tooltip("sampai:Q", format=".2f", title="Sampai (miliar)"), "Jumlah"]).properties(height=260))
        st.markdown("**Luas tanah vs harga** (skala log, maksimal 3.000 titik)")
        sampel = df.sample(min(len(df), 3000), random_state=1).assign(**{"Harga (miliar)": lambda x: x["Harga"] / 1e9})
        st.altair_chart(alt.Chart(sampel).mark_circle(color=BIRU, opacity=0.35, size=40).encode(
            x=alt.X("Luas Tanah:Q", scale=alt.Scale(type="log"), title="Luas tanah (m²)"),
            y=alt.Y("Harga (miliar):Q", scale=alt.Scale(type="log"), title="Harga (miliar Rp)"),
            tooltip=["Kecamatan", "Luas Tanah", "Luas Bangunan", "Kamar Tidur", alt.Tooltip("Harga (miliar):Q", format=".2f")]).properties(height=320))
    st.markdown("**Data**")
    st.dataframe(df.head(300), hide_index=True)
    st.download_button("Unduh data terfilter (CSV)", df.to_csv(index=False).encode("utf-8"), "data_harga_rumah_terfilter.csv", "text/csv")


# ----------------------------------------------------------------------------- tab tentang
def tab_tentang(models):
    sd = data_siap()
    if sd is not None:
        ntr, nva, nte = len(sd["Xtr"]), len(sd["Xva"]), len(sd["Xte"])
        lt, lb = sd["clip"]["Luas Tanah"], sd["clip"]["Luas Bangunan"]
        data_txt = (f"Surabaya Housing Dataset (Kaggle, hanselds): 8.980 baris dan 18 kolom dari 27 kecamatan. Setelah dibersihkan ({_id(sd['n_dup'])} duplikat dan "
                    f"{_id(sd['n_tak_logis'])} baris luas bangunan tak logis dibuang) tersisa {_id(len(sd['bersih']))} baris. ")
        split_txt = f"Pembagian data: {_id(ntr)} latih, {_id(nva)} validasi, {_id(nte)} uji."
        prep_txt = (f"Pada data latih, {_id(sd['n_trim'])} baris dengan harga per m² tanah ekstrem (0,1% terendah dan tertinggi) dibuang, luas tanah dan luas bangunan dipotong pada persentil 1–99% "
                    f"({_id(lt[0])}–{_id(lt[1])} m² dan {_id(lb[0])}–{_id(lb[1])} m²), dan Daya Listrik yang kosong diisi median data latih ({_id(sd['median_daya'])} VA) "
                    "disertai penanda *Daya_hilang*. Seluruh statistik ini dihitung dari data latih saja.")
    else:
        data_txt = split_txt = prep_txt = ""
    st.subheader("Tentang aplikasi")
    st.markdown(f"""
Aplikasi ini bagian dari penelitian Kelompok 7 tentang prediksi harga rumah di Kota Surabaya. Model yang dibandingkan: Random Forest, XGBoost, CatBoost,
dan ensemble XGBoost–CatBoost, dengan evaluasi MAE, RMSE, dan R² serta pembanding baseline. Pada tab Prediksi tersedia empat pilihan model: **Random Forest**, **XGBoost**, **CatBoost**, atau **ensemble XGBoost–CatBoost**.

**Cara menggunakan**
1. Buka tab **Prediksi**, pilih model, lalu isi kecamatan, luas tanah, luas bangunan, kamar tidur, dan kamar mandi.
2. Bila perlu, buka **Detail tambahan** untuk sertifikat, kondisi, hadap, dan fitur lain. Biarkan bawaan bila tidak tahu.
3. Tekan **Hitung estimasi**, lalu baca estimasi harga (prediksi skala log dan harga asli dalam Rupiah), kisaran, dan perbandingannya dengan median kecamatan.
4. Gunakan tab **Peta Harga**, **Performa Model**, dan **Eksplorasi Data** untuk memahami sebaran harga dan kualitas model.

**Data.** {data_txt}Target adalah harga (`Price`) yang dilatih pada skala log(1 + harga). Kolom *Kondisi Perabotan* tidak dipakai; ditambahkan fitur *Rasio Bangunan/Tanah* dan penanda *Daya_hilang*, sehingga model memakai 18 fitur.
{prep_txt}

**Model.** Random Forest (300 pohon, tanpa batas kedalaman, `min_samples_leaf=2`, `max_features=0,5`; imputasi, one-hot, dan target encoding out-of-fold di dalam pipeline),
XGBoost (`max_depth=4`, `learning_rate=0,03`) dan CatBoost (`depth=5`, `learning_rate=0,03`), keduanya maksimum 2000 iterasi dengan early stopping, serta ensemble rata-rata XGBoost dan CatBoost. {split_txt}

**Tim.** Arya Satya, Owen Christian Loa, Fransiskus Xaverius Kenneth Lou, Marchello Laurensius Karundeng. Program Studi S1 Informatika, Fakultas Teknik,
Universitas Katolik Widya Mandala Surabaya (2026).

**Keterbatasan.**
- Estimasi bersifat indikatif dan bukan penetapan harga resmi.
- Luas tanah/bangunan di luar rentang data latih dipotong ke batas rentang, dan rumah dengan karakteristik tidak lazim dapat kurang akurat.
- Kecamatan dengan data sedikit memiliki estimasi yang kurang dapat diandalkan.
- Model hanya mengenal karakteristik pada data; kondisi pasar terkini atau lokasi persis di dalam kecamatan tidak ikut dihitung.
""")
    st.info("Hasil prediksi merupakan estimasi berdasarkan pola pada data yang digunakan dan bukan merupakan penetapan harga resmi rumah.")


# ----------------------------------------------------------------------------- utama
def main():
    models, err = muat_model()
    st.markdown(CSS, unsafe_allow_html=True)
    if err:
        st.error(err)
        st.stop()
    kategori = kategori_form(models)
    if "Kecamatan" not in kategori:
        st.error("Data tidak dapat dibaca: pastikan Data_Harga_Rumah_Surabaya.csv ada satu folder dengan Web.py.")
        st.stop()
    tersedia = model_tersedia(models)
    if not tersedia:
        st.error("models.joblib tidak berisi model apa pun ('rf', 'xgb', 'catb').")
        st.stop()
    dflt = default_detail(models)
    header(data_bersih())
    t1, t2, t3, t4, t5 = st.tabs(["Prediksi", "Peta Harga", "Performa Model", "Eksplorasi Data", "Tentang"])
    with t1:
        tab_prediksi(models, kategori, dflt, tersedia)
    with t2:
        tab_peta(models, kategori, dflt, tersedia)
    with t3:
        tab_performa(models)
    with t4:
        tab_eksplorasi()
    with t5:
        tab_tentang(models)


main()