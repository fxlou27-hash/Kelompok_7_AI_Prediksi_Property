"""Harga Rumah Surabaya - aplikasi web Kelompok 7 (Streamlit).

Jalankan lokal :  streamlit run web.py
Berkas di folder repo:
    models.joblib                      dict {"xgb": Pipeline, "catb": Pipeline, "rf": Pipeline} hasil Train.py
    Data_Harga_Rumah_Surabaya.csv      data asli: kategori form, evaluasi, statistik kecamatan
    data/surabaya_kecamatan.geojson    batas kecamatan untuk peta
Prediksi memakai dua pilihan model (XGBoost atau CatBoost). Semua angka evaluasi (MAE/RMSE/R2 uji, feature importance) DIHITUNG
LANGSUNG dari models.joblib + CSV dengan preprocessing dan split yang sama dengan Train.py (random_state=42).
Satu-satunya angka tetap adalah validasi silang (CV): butuh pelatihan ulang sehingga tidak bisa dibaca dari model.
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
         "Hook", "Kondisi Properti", "Daya_hilang", "Rasio_Bangunan_Tanah"]
KOLOM_TEKS = ["Kecamatan", "Sertifikat", "Ruang Makan", "Ruang Tamu", "Hadap", "Terjangkau Internet", "Lebar Jalan",
              "Sumber Air", "Hook", "Kondisi Properti"]
NA = "(tidak diketahui)"
MODE_DEFAULT = {"Sertifikat": "SHM - Sertifikat Hak Milik", "Ruang Makan": "Tidak", "Ruang Tamu": "Tidak", "Hadap": "Selatan",
                "Terjangkau Internet": "Ya", "Lebar Jalan": "2 Mobil", "Sumber Air": "PAM atau PDAM", "Hook": "Tidak",
                "Kondisi Properti": "Bagus"}                      # kategori terbanyak pada data

NAMA_MODEL = ["Random Forest", "XGBoost", "CatBoost", "Ensemble (XGBoost + CatBoost)"]
KUNCI_MODEL = {"Random Forest": "rf", "XGBoost": "xgb", "CatBoost": "catb"}

# Validasi silang 5-fold pada data latih (RMSE skala log) - dihitung dengan kode Cross-val di Train.py
CV = pd.DataFrame({"Model": ["Random Forest", "XGBoost", "CatBoost"],
                   "RMSE latih": [0.3618, 0.2772, 0.3015], "RMSE validasi silang": [0.3764, 0.3431, 0.3455]}).set_index("Model")
CV["Selisih (gap)"] = CV["RMSE validasi silang"] - CV["RMSE latih"]

# Contoh nyata: baris-baris dataset (nomor baris = indeks pada CSV; Daya Listrik kosong diisi rata-rata seperti di Train.py)
CONTOH = {"(isi manual)": None,
          "Contoh 1 - Rungkut, 2 kamar tidur (baris 832)": {"Baris": 832, "Kecamatan": "Rungkut", "Kamar Tidur": 2, "Kamar Mandi": 2, "Luas Tanah": 91.0, "Luas Bangunan": 63.0,
                                                           "Sertifikat": "SHM - Sertifikat Hak Milik", "Daya Listrik": 2200, "Ruang Makan": "Ya", "Ruang Tamu": "Ya",
                                                           "Lantai_tahu": True, "Jumlah Lantai": 1, "Hadap": "Utara", "Terjangkau Internet": "Ya", "Lebar Jalan": "2 Mobil",
                                                           "Sumber Air": "PAM atau PDAM", "Hook": "Tidak", "Kondisi Properti": "Bagus"},
          "Contoh 2 - Sukolilo, 2 lantai, baru (baris 5919)": {"Baris": 5919, "Kecamatan": "Sukolilo", "Kamar Tidur": 4, "Kamar Mandi": 3, "Luas Tanah": 136.0, "Luas Bangunan": 200.0,
                                                              "Sertifikat": "SHM - Sertifikat Hak Milik", "Daya Listrik": 3500, "Ruang Makan": "Tidak", "Ruang Tamu": "Tidak",
                                                              "Lantai_tahu": True, "Jumlah Lantai": 2, "Hadap": "Utara", "Terjangkau Internet": "Ya", "Lebar Jalan": "2 Mobil",
                                                              "Sumber Air": "PAM atau PDAM", "Hook": "Tidak", "Kondisi Properti": "Baru"},
          "Contoh 3 - Sukolilo, data tidak lengkap (baris 3829)": {"Baris": 3829, "Kecamatan": "Sukolilo", "Kamar Tidur": 3, "Kamar Mandi": 3, "Luas Tanah": 135.0, "Luas Bangunan": 180.0,
                                                                  "Sertifikat": "SHM - Sertifikat Hak Milik", "Daya Listrik": 2981, "Ruang Makan": NA, "Ruang Tamu": "Tidak",
                                                                  "Lantai_tahu": True, "Jumlah Lantai": 1, "Hadap": NA, "Terjangkau Internet": "Tidak", "Lebar Jalan": NA,
                                                                  "Sumber Air": NA, "Hook": "Tidak", "Kondisi Properti": "Bagus"}}


def _baca_csv():
    if not CSV_PATH.exists():
        return None
    try:
        df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
        df.columns = df.columns.str.strip()
        return df
    except Exception:
        return None


@st.cache_data(show_spinner="Membaca data ...")
def data_bersih():
    """Preprocessing identik dengan Train.py. Return (X 18 fitur, y = log1p(harga), harga asli) atau None bila CSV tidak ada."""
    df = _baca_csv()
    if df is None:
        return None
    try:
        h = df.copy()
        for c in ["Price", "Luas Bangunan", "Luas Tanah"]:
            h[c] = h[c].replace("[^0-9]", "", regex=True).astype(float)
        for c in ["Kamar Tidur", "Kamar Mandi", "Daya Listrik"]:
            h[c] = pd.to_numeric(h[c], errors="coerce")
        h["Daya_hilang"] = h["Daya Listrik"].isna().astype(int)
        h["Daya Listrik"] = h["Daya Listrik"].fillna(h["Daya Listrik"].mean())
        h = h.dropna(subset=["Price", "Luas Bangunan", "Luas Tanah", "Kamar Tidur", "Kamar Mandi"])
        h["Rasio_Bangunan_Tanah"] = h["Luas Bangunan"] / h["Luas Tanah"]
        return h[FITUR].copy(), np.log1p(h["Price"]), h["Price"]
    except Exception:
        return None


@st.cache_resource(show_spinner="Memuat model ...")
def muat_model():
    """Return (dict model | None, pesan galat | None). Galat versi library ditampilkan apa adanya agar mudah dilacak."""
    if not MODEL_PATH.exists():
        return None, f"Berkas model tidak ditemukan: {MODEL_PATH.name}. Letakkan models.joblib satu folder dengan web.py."
    try:
        obj = joblib.load(MODEL_PATH)
    except Exception as e:                                               # biasanya beda versi scikit-learn / xgboost / catboost
        return None, f"Model gagal dimuat ({type(e).__name__}: {e}). Samakan versi library dengan requirements.txt (scikit-learn==1.6.1)."
    if not isinstance(obj, dict) or not any(k in obj for k in KUNCI_MODEL.values()):
        return None, "Isi models.joblib tidak dikenali (diharapkan dict dengan kunci 'rf', 'xgb', 'catb')."
    return obj, None


@st.cache_data(show_spinner=False)
def kategori_form(_models) -> dict[str, list[str]]:
    """Daftar kategori tiap kolom teks. Prioritas: data asli (sama dengan astype('category') saat training), lalu pipeline Random Forest."""
    out: dict[str, list[str]] = {}
    d = data_bersih()
    if d is not None:
        for c in KOLOM_TEKS:
            out[c] = sorted(d[0][c].dropna().astype(str).unique())
        return out
    rf = (_models or {}).get("rf")
    if rf is not None:
        prep = rf.named_steps["prep"]
        blok = {n: cols for n, _, cols in prep.transformers_}
        out["Kecamatan"] = [str(x) for x in prep.named_transformers_["kec"].named_steps["te"].categories_[0]]
        ohe = prep.named_transformers_["teks"].named_steps["ohe"]
        for col, cats in zip(blok["teks"], ohe.categories_):
            out[col] = [str(x) for x in cats]
    return out


@st.cache_data(show_spinner="Menghitung evaluasi dari model ...")
def evaluasi_live(_models):
    """MAE/RMSE/R2 pada data uji + feature importance, dihitung dari model yang dimuat (bukan angka tempelan)."""
    d = data_bersih()
    if d is None or not _models:
        return None
    X, y, _ = d
    _, Xte, _, yte = train_test_split(X, y, test_size=0.1, random_state=42)      # split yang sama dengan Train.py
    kat = kategori_form(_models)
    pred = {n: _models[k].predict(siapkan(Xte, k, kat)) for n, k in KUNCI_MODEL.items() if k in _models}
    if "XGBoost" in pred and "CatBoost" in pred:
        pred[NAMA_MODEL[3]] = (pred["XGBoost"] + pred["CatBoost"]) / 2
    metrik = pd.DataFrame({n: {"MAE": mean_absolute_error(yte, p), "RMSE": float(np.sqrt(mean_squared_error(yte, p))), "R2": r2_score(yte, p)}
                           for n, p in pred.items()}).T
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
    fi = {n: (v / v.sum()).rename(index={"Rasio_Bangunan_Tanah": "Rasio Bangunan/Tanah"}) for n, v in fi.items()}
    return {"metrik": metrik, "fi": fi, "n_uji": len(yte), "n_data": len(X), "n_kec": int(X["Kecamatan"].nunique())}


@st.cache_data(show_spinner=False)
def data_kecamatan(_models) -> pd.DataFrame:
    """Harga tipikal per kecamatan: median harga pada dataset; bila CSV tidak ada, dari target encoding model Random Forest."""
    d = data_bersih()
    if d is not None:
        g = pd.DataFrame({"Kecamatan": d[0]["Kecamatan"].astype(str).str.lower(), "Harga": d[2].values})
        r = g.groupby("Kecamatan")["Harga"].agg(["median", "count", "mean"]).reset_index()
        r.columns = ["Kecamatan", "Harga", "Jumlah data", "Rata-rata"]
        r["Sumber"] = "Median harga pada dataset"
        return r
    rf = (_models or {}).get("rf")
    if rf is None:
        return pd.DataFrame(columns=["Kecamatan", "Harga", "Jumlah data", "Sumber"])
    te = rf.named_steps["prep"].named_transformers_["kec"].named_steps["te"]
    r = pd.DataFrame({"Kecamatan": [str(x) for x in te.categories_[0]], "Harga": np.expm1(te.encodings_[0])})
    r["Jumlah data"] = np.nan
    r["Rata-rata"] = np.nan
    r["Sumber"] = "Rata-rata log harga (target encoding model Random Forest)"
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


def bangun_input(v: dict) -> pd.DataFrame:
    baris = {c: v.get(c, np.nan) for c in FITUR if c != "Rasio_Bangunan_Tanah"}
    baris["Daya_hilang"] = 0
    baris["Rasio_Bangunan_Tanah"] = v["Luas Bangunan"] / v["Luas Tanah"]
    return pd.DataFrame([baris], columns=FITUR)


def siapkan(df: pd.DataFrame, kunci: str, kategori: dict) -> pd.DataFrame:
    """Format fitur persis seperti saat training tiap model (lihat notebook)."""
    d = df.copy()
    for c in FITUR:
        if c not in KOLOM_TEKS:
            d[c] = d[c].astype(float)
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
    """Prediksi (skala log) tiap model yang diminta; default semua model dasar."""
    hasil = {}
    for n in nama or list(KUNCI_MODEL):
        k = KUNCI_MODEL[n]
        if k in models:
            hasil[n] = float(models[k].predict(siapkan(df, k, kategori))[0])
    return hasil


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
PREDIKSI_MODEL = ["XGBoost", "CatBoost"]                                 # dua pilihan model pada tab Prediksi
ACUAN = {"Luas Tanah": 100.0, "Luas Bangunan": 120.0, "Kamar Tidur": 3, "Kamar Mandi": 2}
MIN_DATA_KEC = 30                                                         # di bawah ini, estimasi kecamatan diberi peringatan


def kartu_mini(judul: str, nilai: str, bantuan: str = "") -> str:
    return f'<div class="mini" title="{bantuan}"><div class="mt">{judul}</div><div class="mv">{nilai}</div></div>'


@st.cache_data(show_spinner=False)
def default_detail(_models) -> dict:
    """Nilai bawaan kolom detail: kategori terbanyak dan median numerik pada data (bukan angka karangan)."""
    out = {c: MODE_DEFAULT.get(c, NA) for c in KOLOM_TEKS[1:]}
    out.update({"Daya Listrik": 2200, "Jumlah Lantai": 2})
    d = data_bersih()
    if d is not None:
        X = d[0]
        for c in KOLOM_TEKS[1:]:
            m = X[c].mode(dropna=True)
            if len(m):
                out[c] = str(m.iloc[0])
        out["Daya Listrik"] = int(min(max(round(X["Daya Listrik"].median()), 450), 50000))
        out["Jumlah Lantai"] = int(min(max(round(X["Jumlah Lantai"].median()), 1), 10)) if X["Jumlah Lantai"].notna().any() else 2
    return out


def prediksi_batch(models: dict, nama: str, baris: list[dict], kategori: dict) -> np.ndarray:
    df = pd.concat([bangun_input(v) for v in baris], ignore_index=True)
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
    st.markdown('<div class="banner"><span class="pill">Model final</span>Estimasi dihitung oleh model <b>XGBoost</b> atau <b>CatBoost</b> hasil pelatihan '
                '(<code>Train.py</code>); pilih salah satu pada tab Prediksi. Perbandingan semua model ada di tab Performa Model.</div>', unsafe_allow_html=True)
    st.write("")


# ----------------------------------------------------------------------------- tab prediksi
def inisialisasi_form(kategori, kec_label, dflt, tersedia, ev):
    ss = st.session_state
    ss.setdefault("in_Kecamatan", next(iter(kec_label)))
    for k, v in {"in_Luas Tanah": ACUAN["Luas Tanah"], "in_Luas Bangunan": ACUAN["Luas Bangunan"], "in_Kamar Tidur": ACUAN["Kamar Tidur"],
                 "in_Kamar Mandi": ACUAN["Kamar Mandi"], "in_lantai_tahu": True, "in_Jumlah Lantai": dflt["Jumlah Lantai"],
                 "in_Daya Listrik": dflt["Daya Listrik"]}.items():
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

    def terapkan_contoh():
        c = CONTOH[st.session_state["contoh"]]
        if c is None:
            return
        for k, val in c.items():
            if k == "Baris":
                continue
            elif k == "Lantai_tahu":
                st.session_state["in_lantai_tahu"] = val
            elif k in KOLOM_TEKS:
                pilihan = list(kec_label) if k == "Kecamatan" else opsi(k)
                if val in pilihan:
                    st.session_state[f"in_{k}"] = val
            else:
                st.session_state[f"in_{k}"] = val

    kiri, kanan = st.columns([5, 6], gap="large")
    with kiri:
        with st.container(border=True):
            st.selectbox("Isi cepat dengan contoh dari dataset", list(CONTOH), key="contoh", on_change=terapkan_contoh)
            cnt = CONTOH.get(st.session_state.get("contoh"))
            d = data_bersih() if cnt and "Baris" in cnt else None
            if d is not None and cnt["Baris"] in d[2].index:
                aktual = float(d[2].loc[cnt["Baris"]])
                st.caption(f"Harga asli baris {cnt['Baris']} pada dataset: **{rp(aktual)}** ({rp_penuh(aktual)}), sebagai pembanding hasil prediksi.")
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
                 "Daya Listrik": daya, "Ruang Makan": nilai(makan), "Ruang Tamu": nilai(tamu), "Jumlah Lantai": lantai if lantai_tahu else np.nan,
                 "Hadap": nilai(hadap), "Terjangkau Internet": nilai(net), "Lebar Jalan": nilai(jalan), "Sumber Air": nilai(air), "Hook": nilai(hook),
                 "Kondisi Properti": nilai(kondisi)}
            df = bangun_input(v)
            try:
                st.session_state["hasil"] = {"df": df, "log": prediksi_log(models, df, kategori, tersedia), "utama": st.session_state["model_utama"],
                                             "kec": v["Kecamatan"], "lb": float(lb)}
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
    st.markdown(f'<div class="catatan">{rp_penuh(harga)}. Kisaran = estimasi ± 1 RMSE uji model pada skala log (indikatif, bukan selang kepercayaan statistik). '
                'Hasil merupakan estimasi berdasarkan pola pada data, bukan penetapan harga resmi.</div>', unsafe_allow_html=True)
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
        with st.expander("Bandingkan kedua model"):
            tab = pd.DataFrame({"Model": list(h["log"]), "Estimasi": [rp(float(np.expm1(x))) for x in h["log"].values()],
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
        st.error("Data kecamatan tidak tersedia (butuh CSV atau models.joblib dengan Random Forest).")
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
        st.info("Evaluasi dihitung dari CSV; Data_Harga_Rumah_Surabaya.csv tidak ditemukan di folder web.py.")
        return
    metrik = ev["metrik"]
    st.subheader("Perbandingan model")
    st.caption(f"Dihitung langsung dari models.joblib pada {_id(ev['n_uji'])} data uji (split sama dengan Train.py, random_state=42). "
               "MAE dan RMSE dalam skala log(1 + harga); makin kecil makin baik. R² makin besar makin baik.")
    c = st.columns(3)
    for kol, (jdl, kolm, fn) in zip(c, [("MAE terkecil", "MAE", "idxmin"), ("RMSE terkecil", "RMSE", "idxmin"), ("R² tertinggi", "R2", "idxmax")]):
        pilih = getattr(metrik[kolm], fn)()
        kol.markdown(kartu_mini(jdl, f"{metrik.loc[pilih, kolm]:.4f}".replace(".", ","), pilih), unsafe_allow_html=True)
    st.write("")
    tab = metrik.copy()
    tab["Perkiraan galat relatif (e^MAE - 1)"] = np.expm1(tab["MAE"]) * 100
    st.dataframe(tab, column_config={"MAE": st.column_config.NumberColumn(format="%.4f"), "RMSE": st.column_config.NumberColumn(format="%.4f"),
                                     "R2": st.column_config.NumberColumn("R²", format="%.4f"),
                                     "Perkiraan galat relatif (e^MAE - 1)": st.column_config.NumberColumn(format="%.1f%%")})
    panjang = metrik.reset_index().melt("Model", ["MAE", "RMSE"], var_name="Metrik", value_name="Nilai")
    st.altair_chart(alt.Chart(panjang).mark_bar().encode(
        x=alt.X("Model:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)), y="Nilai:Q", xOffset="Metrik:N",
        color=alt.Color("Metrik:N", scale=alt.Scale(range=["#93c5fd", "#1d4ed8"])), tooltip=["Model", "Metrik", alt.Tooltip("Nilai:Q", format=".4f")]).properties(height=300))
    st.subheader("Validasi silang 5-fold")
    st.dataframe(CV, column_config={k: st.column_config.NumberColumn(format="%.4f") for k in CV.columns})
    besar, kecil = CV["Selisih (gap)"].idxmax(), CV["Selisih (gap)"].idxmin()
    st.caption("Selisih (gap) = RMSE validasi silang − RMSE latih; gap besar menandakan model cenderung menghafal data latih. "
               f"{besar} gap terbesar ({CV.loc[besar, 'Selisih (gap)']:.4f}), {kecil} terkecil ({CV.loc[kecil, 'Selisih (gap)']:.4f}). "
               "Dihitung dengan kode Cross-val di Train.py (butuh pelatihan ulang, jadi tidak dapat dibaca dari models.joblib).")
    st.subheader("Tingkat kepentingan fitur")
    model = st.radio("Model", list(ev["fi"]), horizontal=True, key="fi_model")
    s = ev["fi"][model].sort_values(ascending=False)
    df = s.rename("Kontribusi").reset_index().rename(columns={"index": "Fitur"})
    st.altair_chart(alt.Chart(df).mark_bar(color=BIRU).encode(
        x=alt.X("Kontribusi:Q", axis=alt.Axis(format="%")), y=alt.Y("Fitur:N", sort="-x", title=None),
        tooltip=["Fitur", alt.Tooltip("Kontribusi:Q", format=".1%")]).properties(height=470))
    st.write("**Tiga fitur terpenting:** " + ", ".join(f"{r.Fitur} ({_id(r.Kontribusi * 100, 1)}%)" for r in df.head(3).itertuples()))
    st.caption("Dibaca langsung dari model dan dinormalkan agar jumlahnya 100%, sehingga urutan ketiga model dapat dibandingkan. "
               "Pada Random Forest, kolom one-hot dan penanda missing digabung kembali ke fitur aslinya.")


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
def tab_tentang():
    st.subheader("Tentang aplikasi")
    st.markdown("""
Aplikasi ini bagian dari penelitian Kelompok 7 tentang prediksi harga rumah di Kota Surabaya. Model yang dibandingkan: Random Forest, XGBoost, CatBoost,
dan ensemble XGBoost–CatBoost, dengan evaluasi MAE, RMSE, dan R². Pada tab Prediksi tersedia dua pilihan model: **XGBoost** atau **CatBoost**.

**Cara menggunakan**
1. Buka tab **Prediksi**, pilih model (XGBoost atau CatBoost), lalu isi kecamatan, luas tanah, luas bangunan, kamar tidur, dan kamar mandi.
2. Bila perlu, buka **Detail tambahan** untuk sertifikat, kondisi, hadap, dan fitur lain. Biarkan bawaan bila tidak tahu.
3. Tekan **Hitung estimasi**, lalu baca estimasi harga, kisaran, dan perbandingannya dengan median kecamatan.
4. Gunakan tab **Peta Harga**, **Performa Model**, dan **Eksplorasi Data** untuk memahami sebaran harga dan kualitas model.

**Data.** Surabaya Housing Dataset (Kaggle, hanselds): 8.980 baris dan 18 kolom dari 27 kecamatan. Target adalah harga (`Price`) yang dilatih pada skala log(1 + harga).
Kolom *Kondisi Perabotan* tidak dipakai; ditambahkan fitur *Daya_hilang* dan *Rasio Bangunan/Tanah*, sehingga model memakai 18 fitur.

**Model.** Random Forest (300 pohon, kedalaman maksimum 5; imputasi, one-hot, dan target encoding out-of-fold di dalam pipeline), XGBoost dan CatBoost
(2000 iterasi maksimum dengan early stopping), serta ensemble rata-rata XGBoost dan CatBoost. Pembagian data: 6.465 latih, 1.617 validasi, 898 uji.

**Tim.** Arya Satya, Owen Christian Loa, Fransiskus Xaverius Kenneth Lou, Marchello Laurensius Karundeng. Program Studi S1 Informatika, Fakultas Teknik,
Universitas Katolik Widya Mandala Surabaya (2026).

**Keterbatasan.**
- Estimasi bersifat indikatif dan bukan penetapan harga resmi.
- Nilai ekstrem (harga hingga Rp85 miliar) tidak dihapus, sehingga rumah dengan karakteristik tidak lazim dapat kurang akurat.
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
        st.error("Daftar kecamatan tidak dapat dibaca dari CSV maupun model (Random Forest tidak ada di models.joblib).")
        st.stop()
    tersedia = [m for m in PREDIKSI_MODEL if KUNCI_MODEL[m] in models]
    if not tersedia:
        st.error("models.joblib tidak berisi model XGBoost ('xgb') maupun CatBoost ('catb').")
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
        tab_tentang()


main()