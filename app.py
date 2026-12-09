from concurrent.futures import ThreadPoolExecutor
import difflib
import html
import io
import json
import os
import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from scipy.optimize import brentq
from scipy.stats import poisson

# ==========================================================
# SAYFA AYARLARI
# ==========================================================
st.set_page_config(
    page_title="QuantBet Pro | Value Bet & UEFA Analiz Terminali",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================================
# ÖZEL KOYU SPOR ANALİTİĞİ TEMASI (CSS)
# ==========================================================
CUSTOM_CSS = """
<style>
.stApp {
    background: radial-gradient(circle at top right, #111c33 0%, #090e1a 55%, #060911 100%);
    color: #e2e8f0;
}
[data-testid="stSidebar"] {
    background-color: #0b1222;
    border-right: 1px solid #1e293b;
}
[data-testid="stHeader"] {
    background-color: rgba(9, 14, 26, 0.75);
    backdrop-filter: blur(8px);
}
.hero-box {
    background: linear-gradient(135deg, #111c35 0%, #0f172a 65%, #0a2220 100%);
    border: 1px solid #1e3a5f;
    border-radius: 16px;
    padding: 22px 26px;
    margin-bottom: 18px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
}
.hero-title {
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    color: #f8fafc;
    margin: 0;
}
.hero-sub {
    color: #94a3b8;
    font-size: 0.92rem;
    margin-top: 6px;
    margin-bottom: 12px;
}
.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.pill {
    display: inline-block;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    border: 1px solid #334155;
    background: rgba(30, 41, 59, 0.7);
    color: #cbd5e1;
}
.pill-green { border-color: #10b981; background: rgba(16, 185, 129, 0.14); color: #34d399; }
.pill-gold  { border-color: #f59e0b; background: rgba(245, 158, 11, 0.14); color: #fbbf24; }
.pill-blue  { border-color: #3b82f6; background: rgba(59, 130, 246, 0.14); color: #60a5fa; }
.pill-warn  { border-color: #f97316; background: rgba(249, 115, 22, 0.16); color: #fdba74; }
.pill-red   { border-color: #ef4444; background: rgba(239, 68, 68, 0.16); color: #fca5a5; }

.kpi-card {
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 14px;
    padding: 15px 17px;
    text-align: left;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
}
.kpi-label { font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.6px; color: #94a3b8; font-weight: 600; }
.kpi-val { font-size: 1.55rem; font-weight: 800; color: #f8fafc; margin-top: 4px; }
.kpi-sub { font-size: 0.76rem; color: #94a3b8; margin-top: 2px; }
.kpi-val-green { color: #34d399; }

.form-badge {
    display: inline-block; width: 20px; height: 20px; line-height: 20px;
    text-align: center; border-radius: 5px; font-size: 0.72rem; font-weight: 800; margin-right: 3px;
}
.f-g { background: rgba(16, 185, 129, 0.22); color: #34d399; border: 1px solid #10b981; }
.f-b { background: rgba(148, 163, 184, 0.22); color: #cbd5e1; border: 1px solid #64748b; }
.f-m { background: rgba(239, 68, 68, 0.22); color: #f87171; border: 1px solid #ef4444; }

.bet-card {
    background: linear-gradient(180deg, #111b30 0%, #0d1526 100%);
    border: 1px solid #1e3a5f;
    border-left: 4px solid #10b981;
    border-radius: 14px;
    padding: 16px 18px;
    margin-bottom: 14px;
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.3);
}
.bet-card-uefa { border-left-color: #f59e0b; }
.bet-top {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 8px; font-size: 0.78rem; color: #94a3b8; flex-wrap: wrap; gap: 6px;
}
.bet-league { font-weight: 700; color: #e2e8f0; }
.bet-teams { font-size: 1.15rem; font-weight: 800; color: #ffffff; margin-bottom: 8px; }
.bet-meta { display: flex; gap: 12px; flex-wrap: wrap; font-size: 0.8rem; color: #94a3b8; margin-bottom: 8px; }
.score-chip {
    display: inline-block; background: rgba(59, 130, 246, 0.14);
    border: 1px solid rgba(59, 130, 246, 0.35); color: #93c5fd;
    padding: 2px 8px; border-radius: 6px; font-size: 0.74rem; font-weight: 700; margin-right: 5px;
}
.prob-bar-wrap {
    display: flex; height: 8px; border-radius: 6px; overflow: hidden;
    background: #1e293b; margin-bottom: 6px; margin-top: 8px;
}
.prob-1 { background: #3b82f6; }
.prob-x { background: #64748b; }
.prob-2 { background: #ef4444; }
.prob-labels { display: flex; justify-content: space-between; font-size: 0.74rem; color: #94a3b8; margin-bottom: 10px; }
.bet-action {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
    background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.35);
    border-radius: 10px; padding: 10px 14px;
}
.bet-pick { font-size: 1.0rem; font-weight: 800; color: #34d399; }
.bet-numbers { font-size: 0.82rem; color: #d1fae5; font-weight: 600; }

.stTabs [data-baseweb="tab-list"] {
    gap: 8px; background-color: #0f172a; padding: 6px; border-radius: 12px; border: 1px solid #1e293b;
}
.stTabs [data-baseweb="tab"] { border-radius: 8px; color: #94a3b8; font-weight: 600; padding: 8px 16px; }
.stTabs [aria-selected="true"] { background-color: #1d4ed8 !important; color: #ffffff !important; }

.decision-play {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(6, 78, 59, 0.35));
    border: 1px solid #10b981; border-radius: 14px; padding: 18px 20px; margin-top: 14px;
}
.decision-pass {
    background: rgba(51, 65, 85, 0.35); border: 1px solid #475569;
    border-radius: 14px; padding: 18px 20px; margin-top: 14px;
}
.market-box {
    background: #0f172a; border: 1px solid #1e293b; border-radius: 12px; padding: 14px 16px; margin-top: 12px;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==========================================================
# ÖĞRENİLEN PARAMETRELERİ (model_params.json) YÜKLE
# ==========================================================
def ogrenilen_parametreleri_yukle():
    varsayilan = {
        "son_guncelleme": "Varsayılan",
        "egitim_notu": "Hibrit Motor (Pi-Rating + Winsorization + Game-State + Temperature Scaling)",
        "ligler": {
            "T1": {"decay_gun": 0.0038, "xg_payi": 0.55, "piyasa_payi": 0.42, "rho": -0.07, "prior_mac": 7.0, "pi_payi": 0.18, "sicaklik": 1.00, "aktif": ["MS", "AU"]},
            "E0": {"decay_gun": 0.0035, "xg_payi": 0.55, "piyasa_payi": 0.55, "rho": -0.08, "prior_mac": 7.0, "pi_payi": 0.18, "sicaklik": 1.00, "aktif": ["MS", "AU"]},
            "D1": {"decay_gun": 0.0036, "xg_payi": 0.55, "piyasa_payi": 0.44, "rho": -0.06, "prior_mac": 7.0, "pi_payi": 0.18, "sicaklik": 1.00, "aktif": ["MS"]},
            "I1": {"decay_gun": 0.0034, "xg_payi": 0.55, "piyasa_payi": 0.55, "rho": -0.10, "prior_mac": 7.0, "pi_payi": 0.18, "sicaklik": 1.00, "aktif": ["AU"]},
        },
        "gecmis": [],
    }
    if os.path.exists("model_params.json"):
        try:
            with open("model_params.json", "r", encoding="utf-8") as f:
                veri = json.load(f)
            if "ligler" in veri:
                for k, v in varsayilan["ligler"].items():
                    if k in veri["ligler"]:
                        for pk, pv in v.items():
                            veri["ligler"][k].setdefault(pk, pv)
                    else:
                        veri["ligler"][k] = v
                return veri
        except Exception:
            pass
    return varsayilan


MODEL_PARAMS = ogrenilen_parametreleri_yukle()

ONAYLI_LIGLER = {
    "T1": {"ad": "Süper Lig", "ikon": "🇹🇷", "odds_api_key": "soccer_turkey_super_league", "tip": "lig", **MODEL_PARAMS["ligler"]["T1"]},
    "E0": {"ad": "Premier Lig", "ikon": "🏴󠁧󠁢󠁥󠁮󠁧󠁿", "odds_api_key": "soccer_epl", "tip": "lig", **MODEL_PARAMS["ligler"]["E0"]},
    "D1": {"ad": "Bundesliga", "ikon": "🇩🇪", "odds_api_key": "soccer_germany_bundesliga", "tip": "lig", **MODEL_PARAMS["ligler"]["D1"]},
    "I1": {"ad": "Serie A", "ikon": "🇮🇹", "odds_api_key": "soccer_italy_serie_a", "tip": "lig", **MODEL_PARAMS["ligler"]["I1"]},
}

UEFA_KUPALARI = {
    "UCL": {"ad": "Şampiyonlar Ligi", "ikon": "🏆", "piyasa_payi": 0.60, "rho": -0.08, "pi_payi": 0.16, "sicaklik": 1.00, "aktif": ["MS", "AU"], "odds_api_key": "soccer_uefa_champs_league", "tip": "uefa"},
    "UEL": {"ad": "Avrupa Ligi", "ikon": "🟠", "piyasa_payi": 0.58, "rho": -0.08, "pi_payi": 0.16, "sicaklik": 1.00, "aktif": ["MS", "AU"], "odds_api_key": "soccer_uefa_europa_league", "tip": "uefa"},
    "UECL": {"ad": "Konferans Ligi", "ikon": "🟢", "piyasa_payi": 0.58, "rho": -0.08, "pi_payi": 0.16, "sicaklik": 1.00, "aktif": ["MS", "AU"], "odds_api_key": "soccer_uefa_europa_conference_league", "tip": "uefa"},
}

TUM_ORGANIZASYONLAR = {**ONAYLI_LIGLER, **UEFA_KUPALARI}

UEFA_REFERANS_LIGLERI = {
    "SP1": "La Liga",
    "F1": "Ligue 1",
    "N1": "Eredivisie",
    "P1": "Liga Portugal",
    "B1": "Belçika Pro Lig",
    "SC0": "İskoçya Prem.",
    "G1": "Yunanistan Süper Lig",
}

TUM_VERI_LIGLERI = {
    **{k: v["ad"] for k, v in ONAYLI_LIGLER.items()},
    **UEFA_REFERANS_LIGLERI,
}

LIG_KALITE_CARPANI = {
    "E0": 1.12, "SP1": 1.08, "D1": 1.06, "I1": 1.06, "F1": 1.00,
    "P1": 0.94, "N1": 0.92, "B1": 0.89, "T1": 0.88, "SC0": 0.83, "G1": 0.83,
}

SEZONLAR = ["2324", "2425", "2526", "2627"]
HEADERS = {"User-Agent": "Mozilla/5.0"}

TAKIM_ESLEME = {
    "Manchester United": "Man United", "Manchester City": "Man City",
    "Newcastle United": "Newcastle", "Nottingham Forest": "Nott'm Forest",
    "Tottenham Hotspur": "Tottenham", "West Ham United": "West Ham",
    "Wolverhampton Wanderers": "Wolves", "Brighton and Hove Albion": "Brighton",
    "Leicester City": "Leicester", "Ipswich Town": "Ipswich",
    "Leeds United": "Leeds", "Aston Villa": "Aston Villa",
    "Bayern Munich": "Bayern Munich", "Borussia Dortmund": "Dortmund",
    "Bayer Leverkusen": "Leverkusen", "Borussia Monchengladbach": "M'gladbach",
    "Eintracht Frankfurt": "Ein Frankfurt", "VfB Stuttgart": "Stuttgart",
    "VfL Wolfsburg": "Wolfsburg", "SC Freiburg": "Freiburg",
    "TSG Hoffenheim": "Hoffenheim", "FSV Mainz 05": "Mainz",
    "FC Augsburg": "Augsburg", "SV Werder Bremen": "Werder Bremen",
    "1. FC Union Berlin": "Union Berlin", "1. FC Heidenheim": "Heidenheim",
    "RB Leipzig": "RB Leipzig", "AC Milan": "Milan", "Inter Milan": "Inter",
    "AS Roma": "Roma", "SS Lazio": "Lazio", "Hellas Verona": "Verona",
    "Atalanta BC": "Atalanta", "SSC Napoli": "Napoli",
    "ACF Fiorentina": "Fiorentina", "Bologna FC": "Bologna",
    "Fenerbahce SK": "Fenerbahce", "Galatasaray SK": "Galatasaray",
    "Besiktas JK": "Besiktas", "Trabzonspor": "Trabzonspor",
    "Istanbul Basaksehir": "Buyuksehyr", "Basaksehir": "Buyuksehyr",
    "Caykur Rizespor": "Rizespor", "Kasimpasa SK": "Kasimpasa",
    "Gaziantep FK": "Gaziantep", "Samsunspor": "Samsunspor",
    "FC Barcelona": "Barcelona", "Atletico Madrid": "Ath Madrid",
    "Athletic Bilbao": "Ath Bilbao", "Real Betis": "Betis",
    "Real Sociedad": "Sociedad", "Villarreal CF": "Villarreal",
    "Sevilla FC": "Sevilla", "Valencia CF": "Valencia",
    "Girona FC": "Girona", "Celta Vigo": "Celta", "Rayo Vallecano": "Vallecano",
    "Paris Saint Germain": "Paris SG", "Paris Saint-Germain": "Paris SG",
    "Olympique Marseille": "Marseille", "Olympique Lyonnais": "Lyon",
    "AS Monaco": "Monaco", "LOSC Lille": "Lille", "OGC Nice": "Nice",
    "RC Lens": "Lens", "Stade Brestois 29": "Brest", "Stade Rennais": "Rennes",
    "SL Benfica": "Benfica", "FC Porto": "Porto",
    "Sporting Lisbon": "Sp Lisbon", "Sporting CP": "Sp Lisbon",
    "SC Braga": "Sp Braga", "Vitoria Guimaraes": "Guimaraes",
    "AFC Ajax": "Ajax", "PSV Eindhoven": "PSV Eindhoven",
    "Feyenoord": "Feyenoord", "AZ Alkmaar": "AZ Alkmaar", "FC Twente": "Twente",
    "Club Brugge": "Club Brugge", "RSC Anderlecht": "Anderlecht",
    "Union Saint-Gilloise": "St. Gilloise", "KAA Gent": "Gent",
    "Celtic": "Celtic", "Rangers": "Rangers",
    "Olympiacos": "Olympiakos", "Olympiacos Piraeus": "Olympiakos",
    "PAOK": "PAOK", "Panathinaikos": "Panathinaikos",
    "AEK Athens": "AEK", "AEK": "AEK",
}


# ==========================================================
# MATEMATİKSEL ÇEKİRDEK (POWER DEVIG + WINSORIZATION + PI-RATING + TEMPERATURE)
# ==========================================================
def power_devig(oranlar):
    arr = np.array(oranlar, dtype=float)
    if np.any(np.isnan(arr)) or np.any(arr <= 1.0):
        return None
    inv = 1.0 / arr
    if np.sum(inv) <= 1.0:
        return inv / np.sum(inv)
    try:
        k = brentq(lambda x: np.sum(inv ** x) - 1.0, 0.5, 5.0, maxiter=50)
        probs = inv ** k
        return probs / np.sum(probs)
    except Exception:
        return inv / np.sum(inv)


def winsorize_gol(seri, tavan=3.0, asim_agirlik=0.50):
    arr = np.asarray(seri, dtype=float)
    return np.where(arr > tavan, tavan + (arr - tavan) * asim_agirlik, arr)


def sicaklik_kalibre_et(probs, sicaklik=1.0):
    arr = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0)
    t = float(np.clip(sicaklik, 0.65, 1.65))
    scaled = arr ** (1.0 / t)
    return scaled / np.sum(scaled)


def pi_rating_hesapla(df, lr=0.055, gamma=0.70):
    r_ev = {}
    r_dep = {}
    c_scale = 3.0

    for row in df.itertuples():
        ev, dep = row.HomeTeam, row.AwayTeam
        hg, ag = float(row.FTHG), float(row.FTAG)
        re = r_ev.get(ev, 0.0)
        rd = r_dep.get(dep, 0.0)

        bek_fark = (10.0 ** (abs(re) / c_scale) - 1.0) * (1.0 if re >= 0 else -1.0) - (
            (10.0 ** (abs(rd) / c_scale) - 1.0) * (1.0 if rd >= 0 else -1.0)
        )
        gercek_fark = float(np.clip(hg - ag, -4.0, 4.0))
        hata = gercek_fark - bek_fark
        psi = c_scale * np.log10(1.0 + abs(hata)) * (1.0 if hata >= 0 else -1.0)

        yeni_re = re + lr * psi
        r_ev[ev] = yeni_re
        r_dep[ev] = r_dep.get(ev, 0.0) + lr * gamma * (yeni_re - re)

        yeni_rd = rd - lr * psi
        r_dep[dep] = yeni_rd
        r_ev[dep] = r_ev.get(dep, 0.0) + lr * gamma * (yeni_rd - rd)

    takimlar = set(r_ev.keys()).union(set(r_dep.keys()))
    return {t: (float(r_ev.get(t, 0.0)), float(r_dep.get(t, 0.0))) for t in takimlar}


def pi_rating_olasilik(ev_rating, dep_rating, ev_avantaj=0.22):
    fark = (ev_rating - dep_rating) + ev_avantaj
    px = float(np.clip(0.29 * np.exp(-0.45 * (fark ** 2)), 0.14, 0.34))
    p_ev_kosullu = 1.0 / (1.0 + np.exp(-1.15 * fark))
    p1 = (1.0 - px) * p_ev_kosullu
    p2 = (1.0 - px) * (1.0 - p_ev_kosullu)
    return float(p1), float(px), float(p2)


# ==========================================================
# VERİ İNDİRME VE İTERATİF GÜÇ MOTORU
# ==========================================================
def _tek_lig_indir(lig_kodu):
    veri_listesi = []
    gerekli = [
        "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HTHG", "HTAG",
        "HS", "AS", "HST", "AST", "HC", "AC", "HR", "AR",
        "B365H", "B365D", "B365A", "AvgH", "AvgD", "AvgA",
        "PSH", "PSD", "PSA",
        "B365>2.5", "B365<2.5", "Avg>2.5", "Avg<2.5", "P>2.5", "P<2.5",
    ]
    for sezon in SEZONLAR:
        url = f"https://www.football-data.co.uk/mmz4281/{sezon}/{lig_kodu}.csv"
        try:
            r = requests.get(url, headers=HEADERS, timeout=10)
            if r.status_code == 200:
                df_raw = pd.read_csv(io.BytesIO(r.content), encoding="utf-8-sig")
                df_raw.columns = df_raw.columns.str.strip()
                mevcut = [c for c in gerekli if c in df_raw.columns]
                df_temp = df_raw[mevcut].copy()
                for col in gerekli:
                    if col not in df_temp.columns:
                        df_temp[col] = np.nan
                df_temp["Sezon"] = sezon
                df_temp = df_temp.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
                veri_listesi.append(df_temp)
        except Exception:
            pass

    if not veri_listesi:
        return lig_kodu, pd.DataFrame(), {}, {}

    df = pd.concat(veri_listesi, ignore_index=True).copy()
    df["Tarih"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Tarih"]).sort_values("Tarih").reset_index(drop=True)

    oran_df = pd.DataFrame({
        "O1": df["AvgH"].fillna(df["B365H"]),
        "OX": df["AvgD"].fillna(df["B365D"]),
        "O2": df["AvgA"].fillna(df["B365A"]),
        "OUst": df["Avg>2.5"].fillna(df["B365>2.5"]),
        "OAlt": df["Avg<2.5"].fillna(df["B365<2.5"]),
        "Sharp1": df["PSH"].fillna(df["AvgH"]).fillna(df["B365H"]),
        "SharpX": df["PSD"].fillna(df["AvgD"]).fillna(df["B365D"]),
        "Sharp2": df["PSA"].fillna(df["AvgA"]).fillna(df["B365A"]),
        "SharpUst": df["P>2.5"].fillna(df["Avg>2.5"]).fillna(df["B365>2.5"]),
        "SharpAlt": df["P<2.5"].fillna(df["Avg<2.5"]).fillna(df["B365<2.5"]),
    })
    df = pd.concat([df, oran_df], axis=1)

    son_mac = {}
    form_kayit = {}
    for row in df.itertuples():
        t = row.Tarih
        ev, dep = row.HomeTeam, row.AwayTeam
        hg, ag = float(row.FTHG), float(row.FTAG)
        son_mac[ev] = t
        son_mac[dep] = t
        ev_s, dep_s = ("G", "M") if hg > ag else (("B", "B") if hg == ag else ("M", "G"))
        form_kayit.setdefault(ev, []).append(ev_s)
        form_kayit.setdefault(dep, []).append(dep_s)

    son5_form = {k: v[-5:] for k, v in form_kayit.items()}
    return lig_kodu, df, son_mac, son5_form


@st.cache_data(ttl=21600, show_spinner=False)
def tum_avrupa_verilerini_yukle():
    lig_verileri = {}
    son_mac_haritasi = {}
    son5_form_haritasi = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        sonuclar = list(ex.map(_tek_lig_indir, list(TUM_VERI_LIGLERI.keys())))
    for kod, df_l, sm, sf in sonuclar:
        if not df_l.empty:
            lig_verileri[kod] = df_l
            son_mac_haritasi[kod] = sm
            son5_form_haritasi[kod] = sf
    return lig_verileri, son_mac_haritasi, son5_form_haritasi


def lig_katsayilarini_hesapla(df, decay_gun=0.0036, prior_mac=7.0, xg_payi=0.55, iterasyon=16):
    fthg = df["FTHG"].to_numpy(dtype=float)
    ftag = df["FTAG"].to_numpy(dtype=float)
    hthg = df["HTHG"].to_numpy(dtype=float) if "HTHG" in df.columns else np.full(len(df), np.nan)
    htag = df["HTAG"].to_numpy(dtype=float) if "HTAG" in df.columns else np.full(len(df), np.nan)
    hs = df["HS"].to_numpy(dtype=float)
    as_ = df["AS"].to_numpy(dtype=float)
    hst = df["HST"].to_numpy(dtype=float)
    ast = df["AST"].to_numpy(dtype=float)
    hc = df["HC"].to_numpy(dtype=float)
    ac = df["AC"].to_numpy(dtype=float)
    hr = df["HR"].fillna(0).to_numpy(dtype=float)
    ar = df["AR"].fillna(0).to_numpy(dtype=float)

    has_stats = (
        ~np.isnan(hst) & ~np.isnan(hs) & ~np.isnan(hc)
        & ~np.isnan(ast) & ~np.isnan(as_) & ~np.isnan(ac)
    )
    raw_ev = 0.72 * hst + 0.18 * np.maximum(hs - hst, 0) + 0.10 * hc
    raw_dep = 0.72 * ast + 0.18 * np.maximum(as_ - ast, 0) + 0.10 * ac

    if np.any(has_stats):
        ev_olcek = np.nanmean(fthg[has_stats]) / max(np.nanmean(raw_ev[has_stats]), 1e-6)
        dep_olcek = np.nanmean(ftag[has_stats]) / max(np.nanmean(raw_dep[has_stats]), 1e-6)
        xg_ev_seri = np.where(has_stats, raw_ev * ev_olcek, fthg)
        xg_dep_seri = np.where(has_stats, raw_dep * dep_olcek, ftag)
    else:
        xg_ev_seri, xg_dep_seri = fthg, ftag

    # Ilk yari Game-State duzeltmesi + Uc skor kirpmasi (Winsorization)
    has_ht = ~np.isnan(hthg) & ~np.isnan(htag)
    kopuk_mac = has_ht & (np.abs(hthg - htag) >= 2.0)
    ef_xg_payi = np.where(kopuk_mac, xg_payi * 0.50, xg_payi)

    ef_ev = winsorize_gol((1.0 - ef_xg_payi) * fthg + ef_xg_payi * xg_ev_seri)
    ef_dep = winsorize_gol((1.0 - ef_xg_payi) * ftag + ef_xg_payi * xg_dep_seri)

    son_tarih = df["Tarih"].max()
    gun_farki = (son_tarih - df["Tarih"]).dt.days.to_numpy(dtype=float)
    w = np.exp(-decay_gun * np.maximum(gun_farki, 0.0))
    w = np.where((hr + ar) > 0, w * 0.50, w)

    w_sum = max(np.sum(w), 1e-9)
    ort_ev = np.sum(ef_ev * w) / w_sum
    ort_dep = np.sum(ef_dep * w) / w_sum

    h_series = df["HomeTeam"].to_numpy()
    a_series = df["AwayTeam"].to_numpy()
    takimlar = sorted(set(h_series).union(set(a_series)))
    t_idx = {t: i for i, t in enumerate(takimlar)}
    h_i = np.array([t_idx[t] for t in h_series])
    a_i = np.array([t_idx[t] for t in a_series])
    n_t = len(takimlar)

    ev_h, ev_s, dep_h, dep_s = np.ones(n_t), np.ones(n_t), np.ones(n_t), np.ones(n_t)

    for _ in range(iterasyon):
        y_ev_h, y_ev_s, y_dep_h, y_dep_s = np.ones(n_t), np.ones(n_t), np.ones(n_t), np.ones(n_t)
        for i in range(n_t):
            m_ev = (h_i == i)
            m_dep = (a_i == i)
            we = np.sum(w[m_ev])
            wd = np.sum(w[m_dep])

            if we > 0:
                bek_ev_h = np.sum(w[m_ev] * ort_ev * dep_s[a_i[m_ev]])
                bek_ev_s = np.sum(w[m_ev] * ort_dep * dep_h[a_i[m_ev]])
                y_ev_h[i] = (np.sum(w[m_ev] * ef_ev[m_ev]) + prior_mac * ort_ev) / (bek_ev_h + prior_mac * ort_ev)
                y_ev_s[i] = (np.sum(w[m_ev] * ef_dep[m_ev]) + prior_mac * ort_dep) / (bek_ev_s + prior_mac * ort_dep)
            if wd > 0:
                bek_dep_h = np.sum(w[m_dep] * ort_dep * ev_s[h_i[m_dep]])
                bek_dep_s = np.sum(w[m_dep] * ort_ev * ev_h[h_i[m_dep]])
                y_dep_h[i] = (np.sum(w[m_dep] * ef_dep[m_dep]) + prior_mac * ort_dep) / (bek_dep_h + prior_mac * ort_dep)
                y_dep_s[i] = (np.sum(w[m_dep] * ef_ev[m_dep]) + prior_mac * ort_ev) / (bek_dep_s + prior_mac * ort_ev)

        ev_h = np.clip(y_ev_h / np.mean(y_ev_h), 0.40, 2.50)
        ev_s = np.clip(y_ev_s / np.mean(y_ev_s), 0.40, 2.50)
        dep_h = np.clip(y_dep_h / np.mean(y_dep_h), 0.40, 2.50)
        dep_s = np.clip(y_dep_s / np.mean(y_dep_s), 0.40, 2.50)

    katsayilar = {
        t: (float(ev_h[i]), float(ev_s[i]), float(dep_h[i]), float(dep_s[i]))
        for t, i in t_idx.items()
    }
    return float(ort_ev), float(ort_dep), katsayilar


def takim_eslestir(api_adi, mevcut_takimlar):
    if api_adi in mevcut_takimlar:
        return api_adi, True
    if api_adi in TAKIM_ESLEME and TAKIM_ESLEME[api_adi] in mevcut_takimlar:
        return TAKIM_ESLEME[api_adi], True
    eslesme = difflib.get_close_matches(api_adi, list(mevcut_takimlar), n=1, cutoff=0.62)
    if eslesme:
        return eslesme[0], True
    return api_adi, False


def oran_al(df_src, idx, birincil, yedek):
    val = df_src.at[idx, birincil] if birincil in df_src.columns else np.nan
    if pd.isna(val) and yedek in df_src.columns:
        val = df_src.at[idx, yedek]
    return val


@st.cache_data(ttl=1800, show_spinner=False)
def fikstur_cek_football_data():
    maclar = []
    hata = None
    try:
        r = requests.get("https://www.football-data.co.uk/fixtures.csv", headers=HEADERS, timeout=12)
        if r.status_code == 200:
            df_fix = pd.read_csv(io.BytesIO(r.content), encoding="utf-8-sig")
            df_fix.columns = df_fix.columns.str.strip()
            if "Div" in df_fix.columns:
                df_fix = df_fix[df_fix["Div"].isin(ONAYLI_LIGLER.keys())].copy()
                for idx, row in df_fix.iterrows():
                    o1 = oran_al(df_fix, idx, "AvgH", "B365H")
                    ox = oran_al(df_fix, idx, "AvgD", "B365D")
                    o2 = oran_al(df_fix, idx, "AvgA", "B365A")
                    s1 = oran_al(df_fix, idx, "PSH", "AvgH")
                    sx = oran_al(df_fix, idx, "PSD", "AvgD")
                    s2 = oran_al(df_fix, idx, "PSA", "AvgA")
                    oust = oran_al(df_fix, idx, "Avg>2.5", "B365>2.5")
                    oalt = oran_al(df_fix, idx, "Avg<2.5", "B365<2.5")
                    sust = oran_al(df_fix, idx, "P>2.5", "Avg>2.5")
                    salt = oran_al(df_fix, idx, "P<2.5", "Avg<2.5")
                    if not pd.isna(o1) and not pd.isna(ox) and not pd.isna(o2):
                        maclar.append({
                            "org": row["Div"],
                            "tarih": pd.to_datetime(row["Date"], dayfirst=True, errors="coerce"),
                            "ev": str(row["HomeTeam"]).strip(),
                            "dep": str(row["AwayTeam"]).strip(),
                            "ev_eslesti": True, "dep_eslesti": True,
                            "o1": float(o1), "ox": float(ox), "o2": float(o2),
                            "sharp_o1": float(s1) if not pd.isna(s1) else float(o1),
                            "sharp_ox": float(sx) if not pd.isna(sx) else float(ox),
                            "sharp_o2": float(s2) if not pd.isna(s2) else float(o2),
                            "sharp_kaynak": "Pinnacle" if ("PSH" in df_fix.columns and not pd.isna(df_fix.at[idx, "PSH"])) else "Ortalama",
                            "oust": float(oust) if not pd.isna(oust) else np.nan,
                            "oalt": float(oalt) if not pd.isna(oalt) else np.nan,
                            "sharp_oust": float(sust) if not pd.isna(sust) else (float(oust) if not pd.isna(oust) else np.nan),
                            "sharp_oalt": float(salt) if not pd.isna(salt) else (float(oalt) if not pd.isna(oalt) else np.nan),
                            "belirsizlik": 0.0,
                            "buro_sayisi": 1,
                        })
        else:
            hata = f"HTTP {r.status_code}"
    except Exception as e:
        hata = str(e)
    return maclar, hata


@st.cache_data(ttl=1800, show_spinner=False)
def fikstur_cek_odds_api(api_key, secili_orglar, lig_takimlari_haritasi, avrupa_havuzu):
    """Pinnacle cipalama + burolar arasi fikir ayriligi (dispersion) olcumu."""
    maclar = []
    hatalar = []
    kalan_kota = None

    for kod in secili_orglar:
        ayar = TUM_ORGANIZASYONLAR[kod]
        sport_key = ayar["odds_api_key"]
        url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds"
        params = {
            "apiKey": api_key,
            "regions": "eu",
            "markets": "h2h,totals",
            "oddsFormat": "decimal",
        }
        try:
            r = requests.get(url, params=params, timeout=12)
            kalan_kota = r.headers.get("x-requests-remaining", kalan_kota)
            if r.status_code != 200:
                hatalar.append(f"{ayar['ad']}: HTTP {r.status_code}")
                continue

            havuz = avrupa_havuzu if ayar["tip"] == "uefa" else lig_takimlari_haritasi.get(kod, set())
            for event in r.json():
                ev_raw = event.get("home_team", "")
                dep_raw = event.get("away_team", "")
                tarih = pd.to_datetime(event.get("commence_time"), errors="coerce")
                if pd.notna(tarih) and tarih.tzinfo is not None:
                    tarih = tarih.tz_localize(None)

                h_oranlar, d_oranlar, a_oranlar = [], [], []
                ust_oranlar, alt_oranlar = [], []
                buro_p1_list, buro_px_list, buro_p2_list = [], [], []
                sharp_ms = None
                sharp_ms_marj = 99.0
                sharp_ms_ad = "Ortalama"
                sharp_au = None
                sharp_au_marj = 99.0

                for bm in event.get("bookmakers", []):
                    bm_key = str(bm.get("key", "")).lower()
                    bm_title = bm.get("title", bm_key)
                    for mkt in bm.get("markets", []):
                        if mkt.get("key") == "h2h":
                            b_h, b_d, b_a = None, None, None
                            for out in mkt.get("outcomes", []):
                                name = out.get("name")
                                price = out.get("price")
                                if name == ev_raw:
                                    b_h = price
                                    h_oranlar.append(price)
                                elif name == dep_raw:
                                    b_a = price
                                    a_oranlar.append(price)
                                elif name == "Draw":
                                    b_d = price
                                    d_oranlar.append(price)
                            if b_h and b_d and b_a and b_h > 1 and b_d > 1 and b_a > 1:
                                marj = (1 / b_h) + (1 / b_d) + (1 / b_a)
                                buro_p1_list.append((1 / b_h) / marj)
                                buro_px_list.append((1 / b_d) / marj)
                                buro_p2_list.append((1 / b_a) / marj)
                                if bm_key == "pinnacle":
                                    sharp_ms = (b_h, b_d, b_a)
                                    sharp_ms_marj = 0.0
                                    sharp_ms_ad = "Pinnacle"
                                elif marj < sharp_ms_marj:
                                    sharp_ms = (b_h, b_d, b_a)
                                    sharp_ms_marj = marj
                                    sharp_ms_ad = bm_title

                        elif mkt.get("key") == "totals":
                            b_u, b_l = None, None
                            for out in mkt.get("outcomes", []):
                                if out.get("point") == 2.5:
                                    if out.get("name") == "Over":
                                        b_u = out.get("price")
                                        ust_oranlar.append(b_u)
                                    elif out.get("name") == "Under":
                                        b_l = out.get("price")
                                        alt_oranlar.append(b_l)
                            if b_u and b_l and b_u > 1 and b_l > 1:
                                marj_au = (1 / b_u) + (1 / b_l)
                                if bm_key == "pinnacle":
                                    sharp_au = (b_u, b_l)
                                    sharp_au_marj = 0.0
                                elif marj_au < sharp_au_marj:
                                    sharp_au = (b_u, b_l)
                                    sharp_au_marj = marj_au

                if h_oranlar and d_oranlar and a_oranlar:
                    ev_ad, ev_ok = takim_eslestir(ev_raw, havuz)
                    dep_ad, dep_ok = takim_eslestir(dep_raw, havuz)
                    ort_o1 = float(np.mean(h_oranlar))
                    ort_ox = float(np.mean(d_oranlar))
                    ort_o2 = float(np.mean(a_oranlar))
                    ort_ust = float(np.mean(ust_oranlar)) if ust_oranlar else np.nan
                    ort_alt = float(np.mean(alt_oranlar)) if alt_oranlar else np.nan

                    # Burolar arasi olasilik standart sapmasi (yuzde puan cinsinden)
                    if len(buro_p1_list) >= 3:
                        belirsizlik = float(np.mean([
                            np.std(buro_p1_list),
                            np.std(buro_px_list),
                            np.std(buro_p2_list),
                        ])) * 100.0
                    else:
                        belirsizlik = 0.0

                    maclar.append({
                        "org": kod, "tarih": tarih,
                        "ev": ev_ad, "dep": dep_ad,
                        "ev_eslesti": ev_ok, "dep_eslesti": dep_ok,
                        "o1": ort_o1, "ox": ort_ox, "o2": ort_o2,
                        "sharp_o1": float(sharp_ms[0]) if sharp_ms else ort_o1,
                        "sharp_ox": float(sharp_ms[1]) if sharp_ms else ort_ox,
                        "sharp_o2": float(sharp_ms[2]) if sharp_ms else ort_o2,
                        "sharp_kaynak": sharp_ms_ad,
                        "oust": ort_ust, "oalt": ort_alt,
                        "sharp_oust": float(sharp_au[0]) if sharp_au else ort_ust,
                        "sharp_oalt": float(sharp_au[1]) if sharp_au else ort_alt,
                        "belirsizlik": round(belirsizlik, 2),
                        "buro_sayisi": len(buro_p1_list),
                    })
        except Exception as e:
            hatalar.append(f"{ayar['ad']}: {e}")

    return maclar, hatalar, kalan_kota


# ==========================================================
# HİBRİT TAHMİN MOTORU (POISSON + PI-RATING + POWER DEVIG + TEMPERATURE)
# ==========================================================
def hibrit_olasilik_hesapla(
    ev_xg, dep_xg, rho, piyasa_payi,
    sharp_o1, sharp_ox, sharp_o2, sharp_oust, sharp_oalt,
    ev_pi=0.0, dep_pi=0.0, pi_payi=0.18, sicaklik=1.00,
    okg_var=np.nan, okg_yok=np.nan
):
    max_gol = 7
    ev_p = [poisson.pmf(k, ev_xg) for k in range(max_gol)]
    dep_p = [poisson.pmf(k, dep_xg) for k in range(max_gol)]
    matris = np.outer(ev_p, dep_p)
    matris[0, 0] = max(0.0, matris[0, 0] * (1 - ev_xg * dep_xg * rho))
    matris[0, 1] = max(0.0, matris[0, 1] * (1 + ev_xg * rho))
    matris[1, 0] = max(0.0, matris[1, 0] * (1 + dep_xg * rho))
    matris[1, 1] = max(0.0, matris[1, 1] * (1 - rho))
    matris /= np.sum(matris)

    ms1 = np.sum(np.tril(matris, -1))
    msx = np.sum(np.diag(matris))
    ms2 = np.sum(np.triu(matris, 1))
    alt25 = sum(matris[r, c] for r in range(max_gol) for c in range(max_gol) if r + c < 3)
    ust25 = 1.0 - alt25
    kg_var_ham = sum(matris[r, c] for r in range(1, max_gol) for c in range(1, max_gol))
    kg_yok_ham = 1.0 - kg_var_ham

    skorlar = [
        (f"{r}-{c}", float(matris[r, c]) * 100.0)
        for r in range(max_gol) for c in range(max_gol)
    ]
    top3_skor = sorted(skorlar, key=lambda x: x[1], reverse=True)[:3]

    # Pi-Rating Hibrit Katmani
    pi1, pix, pi2 = pi_rating_olasilik(ev_pi, dep_pi)
    hib_1 = (1.0 - pi_payi) * ms1 + pi_payi * pi1
    hib_x = (1.0 - pi_payi) * msx + pi_payi * pix
    hib_2 = (1.0 - pi_payi) * ms2 + pi_payi * pi2

    # Power Devig ile Sharp Buro Cipalama
    pd_ms = power_devig([sharp_o1, sharp_ox, sharp_o2])
    if pd_ms is not None:
        p1 = (1.0 - piyasa_payi) * hib_1 + piyasa_payi * pd_ms[0]
        px = (1.0 - piyasa_payi) * hib_x + piyasa_payi * pd_ms[1]
        p2 = (1.0 - piyasa_payi) * hib_2 + piyasa_payi * pd_ms[2]
    else:
        p1, px, p2 = hib_1, hib_x, hib_2

    # Sicaklik Kalibrasyonu (Temperature Scaling)
    p1, px, p2 = sicaklik_kalibre_et([p1, px, p2], sicaklik=sicaklik)

    pust, palt = ust25, alt25
    if not pd.isna(sharp_oust) and not pd.isna(sharp_oalt) and sharp_oust > 1.0 and sharp_oalt > 1.0:
        pd_au = power_devig([sharp_oust, sharp_oalt])
        if pd_au is not None:
            pust = (1.0 - piyasa_payi) * ust25 + piyasa_payi * pd_au[0]
            palt = (1.0 - piyasa_payi) * alt25 + piyasa_payi * pd_au[1]
    pust, palt = sicaklik_kalibre_et([pust, palt], sicaklik=sicaklik)

    pkg_var, pkg_yok = kg_var_ham, kg_yok_ham
    if not pd.isna(okg_var) and not pd.isna(okg_yok) and okg_var > 1.0 and okg_yok > 1.0:
        pd_kg = power_devig([okg_var, okg_yok])
        if pd_kg is not None:
            pkg_var = (1.0 - piyasa_payi) * kg_var_ham + piyasa_payi * pd_kg[0]
            pkg_yok = (1.0 - piyasa_payi) * kg_yok_ham + piyasa_payi * pd_kg[1]

    return {
        "p1": float(p1), "px": float(px), "p2": float(p2),
        "pust": float(pust), "palt": float(palt),
        "pkg_var": float(pkg_var), "pkg_yok": float(pkg_yok),
        "cs_1x": float(p1 + px), "cs_x2": float(px + p2), "cs_12": float(p1 + p2),
        "top3_skor": top3_skor,
    }


def iskonto_uygula(oran, iskonto_pct):
    if pd.isna(oran) or oran <= 1.0 or iskonto_pct <= 0:
        return oran
    return max(1.01, oran * (1.0 - iskonto_pct / 100.0))


def mac_analiz_motoru(
    org_kod, ev_takim, dep_takim, tarih,
    o1, ox, o2, oust, oalt,
    lig_modelleri, lig_pi_haritasi, avrupa_takim_indeksi, son_mac_haritasi, son5_form_haritasi, kasa,
    sharp_o1=None, sharp_ox=None, sharp_o2=None, sharp_oust=None, sharp_oalt=None,
    sharp_kaynak="Piyasa",
    belirsizlik=0.0,
    okg_var=np.nan, okg_yok=np.nan,
    iddaa_iskonto_pct=0.0,
    ev_eslesti=True, dep_eslesti=True,
    eksik_veri_engelle=True,
):
    ayar = TUM_ORGANIZASYONLAR[org_kod]
    rho = ayar["rho"]
    pi_payi = ayar.get("pi_payi", 0.18)
    sicaklik = ayar.get("sicaklik", 1.00)
    yorgunluk_katsayi = 0.015
    veri_notu = f"Hibrit (Poisson+Pi) • {sharp_kaynak}"
    eksik_eslesme = not (ev_eslesti and dep_eslesti)

    ev_form, dep_form = [], []
    ev_pi, dep_pi = 0.0, 0.0

    if ayar["tip"] == "lig":
        ort_ev, ort_dep, kats = lig_modelleri[org_kod]
        pi_map = lig_pi_haritasi.get(org_kod, {})
        ev_pi = pi_map.get(ev_takim, (0.0, 0.0))[0]
        dep_pi = pi_map.get(dep_takim, (0.0, 0.0))[1]
        sm = son_mac_haritasi.get(org_kod, {})
        sf = son5_form_haritasi.get(org_kod, {})
        ev_form = sf.get(ev_takim, [])
        dep_form = sf.get(dep_takim, [])
        d_ev = float(np.clip((tarih - sm[ev_takim]).days, 3, 14)) if ev_takim in sm else 7.0
        d_dep = float(np.clip((tarih - sm[dep_takim]).days, 3, 14)) if dep_takim in sm else 7.0
        ev_h, ev_s, _, _ = kats.get(ev_takim, (1.0, 1.0, 1.0, 1.0))
        _, _, dep_h, dep_s = kats.get(dep_takim, (1.0, 1.0, 1.0, 1.0))
        dinlenme_fark = np.clip((d_ev - d_dep) * yorgunluk_katsayi, -0.06, 0.06)
        ev_xg = ev_h * dep_s * ort_ev * (1.0 + dinlenme_fark)
        dep_xg = dep_h * ev_s * ort_dep * (1.0 - dinlenme_fark)
        piyasa_payi = ayar["piyasa_payi"]
        if ev_takim not in kats or dep_takim not in kats:
            eksik_eslesme = True
            veri_notu = "⚠️ Eksik Takım Verisi"
    else:
        ev_bilgi = avrupa_takim_indeksi.get(ev_takim)
        dep_bilgi = avrupa_takim_indeksi.get(dep_takim)
        d_ev, d_dep = 7.0, 7.0
        if ev_bilgi:
            sm_ev = son_mac_haritasi.get(ev_bilgi["lig"], {})
            ev_form = son5_form_haritasi.get(ev_bilgi["lig"], {}).get(ev_takim, [])
            ev_pi = ev_bilgi.get("pi_ev", 0.0)
            if ev_takim in sm_ev:
                d_ev = float(np.clip((tarih - sm_ev[ev_takim]).days, 3, 14))
        if dep_bilgi:
            sm_dep = son_mac_haritasi.get(dep_bilgi["lig"], {})
            dep_form = son5_form_haritasi.get(dep_bilgi["lig"], {}).get(dep_takim, [])
            dep_pi = dep_bilgi.get("pi_dep", 0.0)
            if dep_takim in sm_dep:
                d_dep = float(np.clip((tarih - sm_dep[dep_takim]).days, 3, 14))

        ev_h, ev_s = (ev_bilgi["ev_h"], ev_bilgi["ev_s"]) if ev_bilgi else (1.0, 1.0)
        dep_h, dep_s = (dep_bilgi["dep_h"], dep_bilgi["dep_s"]) if dep_bilgi else (1.0, 1.0)
        q_ev = LIG_KALITE_CARPANI.get(ev_bilgi["lig"], 0.84) if ev_bilgi else 0.84
        q_dep = LIG_KALITE_CARPANI.get(dep_bilgi["lig"], 0.84) if dep_bilgi else 0.84

        # UEFA capraz lig Pi-Rating kalite duzeltmesi
        ev_pi = ev_pi + (q_ev - 1.0) * 1.6
        dep_pi = dep_pi + (q_dep - 1.0) * 1.6

        kalite_farki = (q_ev / q_dep) ** 0.75
        dinlenme_fark = np.clip((d_ev - d_dep) * yorgunluk_katsayi, -0.05, 0.05)

        ev_xg = np.clip(ev_h * dep_s * 1.56 * kalite_farki * (1.0 + dinlenme_fark), 0.35, 3.80)
        dep_xg = np.clip(dep_h * ev_s * 1.18 * (1.0 / kalite_farki) * (1.0 - dinlenme_fark), 0.25, 3.50)

        if ev_bilgi and dep_bilgi:
            piyasa_payi = ayar["piyasa_payi"]
            veri_notu = f"UEFA Hibrit ({ev_bilgi['lig']} vs {dep_bilgi['lig']}) • {sharp_kaynak}"
        elif ev_bilgi or dep_bilgi:
            piyasa_payi = 0.72
            eksik_eslesme = True
            veri_notu = "⚠️ Kısmi Veri (Piyasa %72)"
        else:
            piyasa_payi = 0.85
            eksik_eslesme = True
            veri_notu = "⚠️ Dış Lig (Piyasa %85)"

    s_o1 = sharp_o1 if sharp_o1 is not None else o1
    s_ox = sharp_ox if sharp_ox is not None else ox
    s_o2 = sharp_o2 if sharp_o2 is not None else o2
    s_oust = sharp_oust if sharp_oust is not None else oust
    s_oalt = sharp_oalt if sharp_oalt is not None else oalt

    ol = hibrit_olasilik_hesapla(
        ev_xg, dep_xg, rho, piyasa_payi,
        s_o1, s_ox, s_o2, s_oust, s_oalt,
        ev_pi=ev_pi, dep_pi=dep_pi, pi_payi=pi_payi, sicaklik=sicaklik,
        okg_var=okg_var, okg_yok=okg_yok,
    )

    # Burolar arasi fikir ayriligi yuksekse Kelly bahis tutarini otomatik kucult
    yuksek_belirsizlik = belirsizlik >= 1.80
    kelly_guven_carpani = 0.65 if yuksek_belirsizlik else (0.85 if belirsizlik >= 1.20 else 1.0)

    ef_o1 = iskonto_uygula(o1, iddaa_iskonto_pct)
    ef_ox = iskonto_uygula(ox, iddaa_iskonto_pct)
    ef_o2 = iskonto_uygula(o2, iddaa_iskonto_pct)
    ef_oust = iskonto_uygula(oust, iddaa_iskonto_pct)
    ef_oalt = iskonto_uygula(oalt, iddaa_iskonto_pct)
    ef_kg_var = iskonto_uygula(okg_var, iddaa_iskonto_pct)
    ef_kg_yok = iskonto_uygula(okg_yok, iddaa_iskonto_pct)

    oneriler = []
    if not (eksik_veri_engelle and eksik_eslesme):
        if "MS" in ayar["aktif"]:
            for etiket, olas, oran in [("MS 1", ol["p1"], ef_o1), ("MS X", ol["px"], ef_ox), ("MS 2", ol["p2"], ef_o2)]:
                deger = (olas * oran) - 1
                if 0.05 <= deger <= 0.22 and 1.45 <= oran <= 2.75:
                    kelly_tl = min(kasa * 0.025, max(10.0, kasa * 0.25 * (deger / (oran - 1)))) * kelly_guven_carpani
                    oneriler.append({
                        "secim": etiket, "oran": oran, "adil": 1 / olas,
                        "value": deger * 100, "bahis_tl": max(10.0, kelly_tl),
                    })

        if "AU" in ayar["aktif"] and not pd.isna(ef_oust) and not pd.isna(ef_oalt):
            for etiket, olas, oran in [("2.5 ÜST", ol["pust"], ef_oust), ("2.5 ALT", ol["palt"], ef_oalt)]:
                deger = (olas * oran) - 1
                if 0.04 <= deger <= 0.22 and 1.50 <= oran <= 2.50:
                    kelly_tl = min(kasa * 0.025, max(10.0, kasa * 0.25 * (deger / (oran - 1)))) * kelly_guven_carpani
                    oneriler.append({
                        "secim": etiket, "oran": oran, "adil": 1 / olas,
                        "value": deger * 100, "bahis_tl": max(10.0, kelly_tl),
                    })

        if not pd.isna(ef_kg_var) and not pd.isna(ef_kg_yok) and ef_kg_var > 1.01 and ef_kg_yok > 1.01:
            for etiket, olas, oran in [("KG VAR", ol["pkg_var"], ef_kg_var), ("KG YOK", ol["pkg_yok"], ef_kg_yok)]:
                deger = (olas * oran) - 1
                if 0.04 <= deger <= 0.22 and 1.50 <= oran <= 2.50:
                    kelly_tl = min(kasa * 0.025, max(10.0, kasa * 0.25 * (deger / (oran - 1)))) * kelly_guven_carpani
                    oneriler.append({
                        "secim": etiket, "oran": oran, "adil": 1 / olas,
                        "value": deger * 100, "bahis_tl": max(10.0, kelly_tl),
                    })

    karar = max(oneriler, key=lambda x: x["value"]) if oneriler else None
    return {
        "ev_xg": ev_xg, "dep_xg": dep_xg,
        "d_ev": d_ev, "d_dep": d_dep,
        "ev_form": ev_form, "dep_form": dep_form,
        "ev_pi": ev_pi, "dep_pi": dep_pi,
        "belirsizlik": belirsizlik,
        "yuksek_belirsizlik": yuksek_belirsizlik,
        "eksik_eslesme": eksik_eslesme,
        "karar": karar, "veri_notu": veri_notu,
        **ol,
    }


# ==========================================================
# WALK-FORWARD GEÇMİŞ KARNE SİMÜLATÖRÜ
# ==========================================================
@st.cache_data(ttl=21600, show_spinner=False)
def gecmis_karne_hesapla(lig_kodu, _df_lig, baslangic_kasa=1000.0, mac_sayisi=60):
    ayar = ONAYLI_LIGLER[lig_kodu]
    n = len(_df_lig)
    if n < mac_sayisi + 120:
        return [], {}

    basla = n - mac_sayisi
    df_egitim = _df_lig.iloc[:basla]
    ort_ev, ort_dep, kats = lig_katsayilarini_hesapla(
        df_egitim,
        decay_gun=ayar.get("decay_gun", 0.0036),
        prior_mac=ayar.get("prior_mac", 7.0),
        xg_payi=ayar.get("xg_payi", 0.55),
        iterasyon=14,
    )
    pi_map = pi_rating_hesapla(df_egitim)

    kasa_anlik = float(baslangic_kasa)
    kayitlar = []
    df_test = _df_lig.iloc[basla:]

    for row in df_test.itertuples():
        if pd.isna(row.O1) or pd.isna(row.OX) or pd.isna(row.O2):
            continue
        ev_h, ev_s, _, _ = kats.get(row.HomeTeam, (1.0, 1.0, 1.0, 1.0))
        _, _, dep_h, dep_s = kats.get(row.AwayTeam, (1.0, 1.0, 1.0, 1.0))
        ev_xg = float(np.clip(ev_h * dep_s * ort_ev, 0.25, 4.0))
        dep_xg = float(np.clip(dep_h * ev_s * ort_dep, 0.20, 3.8))
        ev_pi = pi_map.get(row.HomeTeam, (0.0, 0.0))[0]
        dep_pi = pi_map.get(row.AwayTeam, (0.0, 0.0))[1]

        ol = hibrit_olasilik_hesapla(
            ev_xg, dep_xg, ayar["rho"], ayar["piyasa_payi"],
            row.Sharp1, row.SharpX, row.Sharp2, row.SharpUst, row.SharpAlt,
            ev_pi=ev_pi, dep_pi=dep_pi,
            pi_payi=ayar.get("pi_payi", 0.18),
            sicaklik=ayar.get("sicaklik", 1.00),
        )

        oneriler = []
        if "MS" in ayar["aktif"]:
            for et, p, o in [("MS 1", ol["p1"], row.O1), ("MS X", ol["px"], row.OX), ("MS 2", ol["p2"], row.O2)]:
                deg = (p * o) - 1
                if 0.05 <= deg <= 0.22 and 1.45 <= o <= 2.75:
                    oneriler.append((et, float(o), deg))
        if "AU" in ayar["aktif"] and not pd.isna(row.OUst) and not pd.isna(row.OAlt):
            for et, p, o in [("2.5 ÜST", ol["pust"], row.OUst), ("2.5 ALT", ol["palt"], row.OAlt)]:
                deg = (p * o) - 1
                if 0.04 <= deg <= 0.22 and 1.50 <= o <= 2.50:
                    oneriler.append((et, float(o), deg))

        if not oneriler:
            continue

        secim, oran, deg = max(oneriler, key=lambda x: x[2])
        bahis = min(kasa_anlik * 0.025, max(10.0, kasa_anlik * 0.25 * (deg / (oran - 1))))
        hg, ag = int(row.FTHG), int(row.FTAG)

        tuttu = (
            (secim == "MS 1" and hg > ag)
            or (secim == "MS X" and hg == ag)
            or (secim == "MS 2" and hg < ag)
            or (secim == "2.5 ÜST" and (hg + ag) >= 3)
            or (secim == "2.5 ALT" and (hg + ag) <= 2)
        )
        net = bahis * (oran - 1.0) if tuttu else -bahis
        kasa_anlik += net

        kayitlar.append({
            "tarih": row.Tarih.strftime("%Y-%m-%d"),
            "lig": f"{ayar['ikon']} {ayar['ad']}",
            "mac": f"{row.HomeTeam} - {row.AwayTeam}",
            "skor": f"{hg}-{ag}",
            "secim": secim,
            "oran": round(oran, 2),
            "value": round(deg * 100, 1),
            "bahis": round(bahis, 1),
            "tuttu": bool(tuttu),
            "net": round(net, 1),
            "kasa": round(kasa_anlik, 1),
        })

    toplam = len(kayitlar)
    tutan = sum(1 for x in kayitlar if x["tuttu"])
    ozet = {
        "toplam": toplam, "tutan": tutan, "kayip": toplam - tutan,
        "isabet": round((tutan / toplam) * 100, 1) if toplam else 0.0,
        "son_kasa": round(kasa_anlik, 1),
        "net_kar": round(kasa_anlik - baslangic_kasa, 1),
    }
    return kayitlar, ozet


def animasyonlu_karne_bileseni(kayitlar, baslangic_kasa):
    veri_json = json.dumps(kayitlar, ensure_ascii=False)
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <style>
      * {{ box-sizing: border-box; font-family: 'Segoe UI', system-ui, sans-serif; }}
      body {{ margin: 0; padding: 6px; background: transparent; color: #e2e8f0; }}
      .wrap {{
        background: linear-gradient(180deg, #0f172a 0%, #090f1d 100%);
        border: 1px solid #1e3a5f; border-radius: 16px; padding: 18px;
        box-shadow: 0 12px 30px rgba(0,0,0,0.4);
      }}
      .top-bar {{
        display: flex; justify-content: space-between; align-items: center;
        flex-wrap: wrap; gap: 10px; margin-bottom: 14px;
      }}
      .title {{ font-size: 1.05rem; font-weight: 800; color: #f8fafc; }}
      .controls {{ display: flex; gap: 8px; align-items: center; }}
      .btn {{
        background: #1d4ed8; color: #fff; border: none; border-radius: 8px;
        padding: 7px 14px; font-weight: 700; font-size: 0.82rem; cursor: pointer;
        transition: transform 0.15s, background 0.2s;
      }}
      .btn:hover {{ background: #2563eb; transform: translateY(-1px); }}
      .btn-sec {{ background: #1e293b; border: 1px solid #334155; color: #cbd5e1; }}
      .btn-sec:hover {{ background: #334155; }}
      .stats-grid {{
        display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 14px;
      }}
      .stat {{
        background: #111c33; border: 1px solid #1e293b; border-radius: 12px; padding: 12px;
      }}
      .stat-lbl {{ font-size: 0.7rem; text-transform: uppercase; color: #94a3b8; font-weight: 700; }}
      .stat-val {{ font-size: 1.35rem; font-weight: 800; margin-top: 3px; transition: color 0.3s; }}
      .green {{ color: #34d399; }}
      .red {{ color: #f87171; }}
      .progress-outer {{
        height: 10px; background: #1e293b; border-radius: 999px; overflow: hidden; margin-bottom: 14px;
        display: flex;
      }}
      .bar-win {{ background: linear-gradient(90deg, #059669, #34d399); transition: width 0.35s ease; }}
      .bar-loss {{ background: linear-gradient(90deg, #dc2626, #f87171); transition: width 0.35s ease; }}
      .spark-wrap {{
        background: #0b1222; border: 1px solid #1e293b; border-radius: 12px;
        padding: 10px 12px; margin-bottom: 14px;
      }}
      .spark-title {{ font-size: 0.72rem; color: #94a3b8; font-weight: 700; margin-bottom: 6px; display:flex; justify-content:space-between; }}
      canvas {{ width: 100%; height: 90px; display: block; }}
      .feed {{
        max-height: 310px; overflow-y: auto; display: flex; flex-direction: column; gap: 8px;
        padding-right: 4px;
      }}
      .card {{
        display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
        padding: 10px 14px; border-radius: 10px; border: 1px solid #1e293b;
        background: #111b30; opacity: 0; transform: translateY(-10px) scale(0.98);
        animation: popIn 0.38s forwards ease-out;
      }}
      .card.win {{ border-left: 4px solid #10b981; box-shadow: 0 0 14px rgba(16, 185, 129, 0.14); }}
      .card.loss {{ border-left: 4px solid #ef4444; box-shadow: 0 0 14px rgba(239, 68, 68, 0.12); }}
      @keyframes popIn {{ to {{ opacity: 1; transform: translateY(0) scale(1); }} }}
      .badge {{ padding: 4px 10px; border-radius: 999px; font-size: 0.76rem; font-weight: 800; }}
      .badge-win {{ background: rgba(16,185,129,0.18); color: #34d399; border: 1px solid #10b981; }}
      .badge-loss {{ background: rgba(239,68,68,0.18); color: #f87171; border: 1px solid #ef4444; }}
      .m-left {{ display: flex; flex-direction: column; gap: 2px; }}
      .m-teams {{ font-weight: 800; font-size: 0.92rem; color: #f8fafc; }}
      .m-sub {{ font-size: 0.75rem; color: #94a3b8; }}
      .m-right {{ display: flex; align-items: center; gap: 10px; }}
      .net-txt {{ font-weight: 800; font-size: 0.88rem; min-width: 68px; text-align: right; }}
    </style>
    </head>
    <body>
    <div class="wrap">
      <div class="top-bar">
        <div class="title">🎬 Canlı Tahmin Sonuç Akışı &amp; Kasa Simülasyonu</div>
        <div class="controls">
          <button class="btn" onclick="startAnim()">▶ Tekrar Oynat</button>
          <button class="btn btn-sec" onclick="showAll()">⏭ Tümünü Göster</button>
        </div>
      </div>

      <div class="stats-grid">
        <div class="stat"><div class="stat-lbl">İşlenen Öneri</div><div class="stat-val" id="st-count">0 / 0</div></div>
        <div class="stat"><div class="stat-lbl">Tutan / Tutmaz</div><div class="stat-val"><span class="green" id="st-win">0</span> / <span class="red" id="st-loss">0</span></div></div>
        <div class="stat"><div class="stat-lbl">İsabet Oranı</div><div class="stat-val green" id="st-rate">%0.0</div></div>
        <div class="stat"><div class="stat-lbl">Canlı Kasa</div><div class="stat-val" id="st-kasa">{baslangic_kasa:.0f} ₺</div></div>
      </div>

      <div class="progress-outer">
        <div class="bar-win" id="bar-win" style="width:0%"></div>
        <div class="bar-loss" id="bar-loss" style="width:0%"></div>
      </div>

      <div class="spark-wrap">
        <div class="spark-title"><span>📈 Canlı Kasa Eğrisi</span><span id="st-pnl">Net: 0.0 ₺</span></div>
        <canvas id="kasaCanvas" width="900" height="90"></canvas>
      </div>

      <div class="feed" id="feed"></div>
    </div>

    <script>
      const DATA = {veri_json};
      const START_KASA = {float(baslangic_kasa)};
      let timer = null, idx = 0, wins = 0, losses = 0, kasaHistory = [START_KASA];

      function drawChart() {{
        const c = document.getElementById("kasaCanvas");
        const ctx = c.getContext("2d");
        const w = c.width, h = c.height;
        ctx.clearRect(0, 0, w, h);

        const minV = Math.min(...kasaHistory, START_KASA) * 0.985;
        const maxV = Math.max(...kasaHistory, START_KASA) * 1.015;
        const span = Math.max(maxV - minV, 1);

        const baseY = h - ((START_KASA - minV) / span) * (h - 16) - 8;
        ctx.strokeStyle = "rgba(148,163,184,0.35)";
        ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.moveTo(0, baseY); ctx.lineTo(w, baseY); ctx.stroke();
        ctx.setLineDash([]);

        if (kasaHistory.length < 2) return;
        const lastVal = kasaHistory[kasaHistory.length - 1];
        ctx.strokeStyle = lastVal >= START_KASA ? "#34d399" : "#f87171";
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        kasaHistory.forEach((v, i) => {{
          const x = (i / Math.max(DATA.length, 1)) * (w - 16) + 8;
          const y = h - ((v - minV) / span) * (h - 16) - 8;
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }});
        ctx.stroke();
      }}

      function appendItem(item) {{
        if (item.tuttu) wins++; else losses++;
        kasaHistory.push(item.kasa);

        const total = wins + losses;
        const rate = ((wins / total) * 100).toFixed(1);
        const pnl = (item.kasa - START_KASA).toFixed(1);

        document.getElementById("st-count").textContent = `${{total}} / ${{DATA.length}}`;
        document.getElementById("st-win").textContent = wins;
        document.getElementById("st-loss").textContent = losses;
        document.getElementById("st-rate").textContent = `%${{rate}}`;
        const kEl = document.getElementById("st-kasa");
        kEl.textContent = `${{item.kasa.toFixed(0)}} ₺`;
        kEl.className = "stat-val " + (item.kasa >= START_KASA ? "green" : "red");

        const pEl = document.getElementById("st-pnl");
        pEl.textContent = `Net: ${{pnl >= 0 ? "+" : ""}}${{pnl}} ₺`;
        pEl.style.color = pnl >= 0 ? "#34d399" : "#f87171";

        document.getElementById("bar-win").style.width = `${{(wins / Math.max(DATA.length, 1)) * 100}}%`;
        document.getElementById("bar-loss").style.width = `${{(losses / Math.max(DATA.length, 1)) * 100}}%`;

        const feed = document.getElementById("feed");
        const div = document.createElement("div");
        div.className = "card " + (item.tuttu ? "win" : "loss");
        const sign = item.net >= 0 ? "+" : "";
        div.innerHTML = `
          <div class="m-left">
            <div class="m-teams">${{item.mac}} <span style="color:#60a5fa;font-size:0.85rem;">(${{item.skor}})</span></div>
            <div class="m-sub">${{item.tarih}} • Öneri: <b>${{item.secim}} @${{item.oran}}</b> • Value: +%${{item.value}} • Bahis: ${{item.bahis}} ₺</div>
          </div>
          <div class="m-right">
            <span class="badge ${{item.tuttu ? 'badge-win' : 'badge-loss'}}">${{item.tuttu ? '✅ TUTTU' : '❌ TUTMADI'}}</span>
            <span class="net-txt ${{item.tuttu ? 'green' : 'red'}}">${{sign}}${{item.net}} ₺</span>
          </div>
        `;
        feed.prepend(div);
        drawChart();
      }}

      function resetState() {{
        if (timer) clearInterval(timer);
        idx = 0; wins = 0; losses = 0; kasaHistory = [START_KASA];
        document.getElementById("feed").innerHTML = "";
        document.getElementById("st-count").textContent = `0 / ${{DATA.length}}`;
        document.getElementById("st-win").textContent = "0";
        document.getElementById("st-loss").textContent = "0";
        document.getElementById("st-rate").textContent = "%0.0";
        document.getElementById("st-kasa").textContent = `${{START_KASA.toFixed(0)}} ₺`;
        document.getElementById("bar-win").style.width = "0%";
        document.getElementById("bar-loss").style.width = "0%";
        drawChart();
      }}

      function startAnim() {{
        resetState();
        if (!DATA.length) return;
        timer = setInterval(() => {{
          if (idx >= DATA.length) {{ clearInterval(timer); return; }}
          appendItem(DATA[idx]);
          idx++;
        }}, 480);
      }}

      function showAll() {{
        resetState();
        DATA.forEach(item => appendItem(item));
      }}

      startAnim();
    </script>
    </body>
    </html>
    """
    components.html(html_code, height=620, scrolling=False)


def form_html_uret(form_listesi):
    if not form_listesi:
        return '<span style="color:#64748b;font-size:0.74rem;">Veri yok</span>'
    parcalar = []
    for f in form_listesi:
        cls = "f-g" if f == "G" else ("f-b" if f == "B" else "f-m")
        parcalar.append(f'<span class="form-badge {cls}">{f}</span>')
    return "".join(parcalar)


def render_bet_card(item):
    is_uefa = item["tip"] == "uefa"
    card_cls = "bet-card bet-card-uefa" if is_uefa else "bet-card"
    lig_lbl = html.escape(f"{item['ikon']} {item['lig']}")
    mac_lbl = html.escape(item["mac"])
    not_lbl = html.escape(item["veri_notu"])
    k = item["karar"]
    p1_w = int(round(item["p1"] * 100))
    px_w = int(round(item["px"] * 100))
    p2_w = max(0, 100 - p1_w - px_w)

    skor_html = "".join(
        f'<span class="score-chip">{s} (%{p:.0f})</span>' for s, p in item["top3_skor"]
    )
    badges = ""
    if item["eksik_eslesme"]:
        badges += '<span class="pill pill-warn" style="padding:2px 8px;font-size:0.7rem;">⚠️ Eksik Eşleşme</span> '
    if item.get("yuksek_belirsizlik"):
        badges += f'<span class="pill pill-red" style="padding:2px 8px;font-size:0.7rem;">⚠️ Yüksek Piyasa Belirsizliği (±{item["belirsizlik"]:.1f}%)</span>'

    card_html = (
        f'<div class="{card_cls}">'
        f'<div class="bet-top">'
        f'<span class="bet-league">{lig_lbl} {badges}</span>'
        f'<span>📅 {item["tarih"]} &nbsp;|&nbsp; ⏱️ {item["dinlenme"]}</span>'
        f'</div>'
        f'<div class="bet-teams">{mac_lbl}</div>'
        f'<div class="bet-meta">'
        f'<span>🎯 xG: <b>{item["xg"]}</b></span>'
        f'<span>📈 2.5 Ü/A: <b>{item["au_pct"]}</b></span>'
        f'<span>⚽ KG Var: <b>%{item["pkg_var"]*100:.0f}</b></span>'
        f'<span>🛡️ 1X / X2: <b>%{item["cs_1x"]*100:.0f} / %{item["cs_x2"]*100:.0f}</b></span>'
        f'</div>'
        f'<div class="bet-meta">'
        f'<span>🔮 Olası Skorlar: {skor_html}</span>'
        f'<span>🧠 {not_lbl}</span>'
        f'</div>'
        f'<div class="prob-bar-wrap">'
        f'<div class="prob-1" style="width:{p1_w}%"></div>'
        f'<div class="prob-x" style="width:{px_w}%"></div>'
        f'<div class="prob-2" style="width:{p2_w}%"></div>'
        f'</div>'
        f'<div class="prob-labels">'
        f'<span>MS1 %{p1_w}</span><span>MSX %{px_w}</span><span>MS2 %{p2_w}</span>'
        f'</div>'
        f'<div class="bet-action">'
        f'<span class="bet-pick">✅ {k["secim"]} @{k["oran"]:.2f}</span>'
        f'<span class="bet-numbers">Adil: {k["adil"]:.2f} &nbsp;|&nbsp; Value: +%{k["value"]:.1f} &nbsp;|&nbsp; Kelly: {k["bahis_tl"]:.0f} ₺</span>'
        f'</div>'
        f'</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)


# ==========================================================
# VERİLERİ YÜKLE VE AVRUPA TAKIM İNDEKSİNİ OLUŞTUR
# ==========================================================
with st.spinner("Avrupa ligleri, Pi-Rating ve İteratif Güç motoru yükleniyor..."):
    lig_verileri, son_mac_haritasi, son5_form_haritasi = tum_avrupa_verilerini_yukle()
    lig_modelleri = {}
    lig_pi_haritasi = {}
    lig_takimlari = {}
    avrupa_takim_indeksi = {}
    toplam_mac_sayisi = 0

    for kod, df_l in lig_verileri.items():
        toplam_mac_sayisi += len(df_l)
        lig_p = MODEL_PARAMS["ligler"].get(kod, {})
        ort_ev, ort_dep, kats = lig_katsayilarini_hesapla(
            df_l,
            decay_gun=lig_p.get("decay_gun", 0.0036),
            prior_mac=lig_p.get("prior_mac", 7.0),
            xg_payi=lig_p.get("xg_payi", 0.55),
            iterasyon=16,
        )
        pi_map = pi_rating_hesapla(df_l)
        lig_modelleri[kod] = (ort_ev, ort_dep, kats)
        lig_pi_haritasi[kod] = pi_map
        lig_takimlari[kod] = set(df_l["HomeTeam"]).union(set(df_l["AwayTeam"]))

        son_sezon = df_l["Sezon"].max()
        aktif_takimlar = set(df_l[df_l["Sezon"] == son_sezon]["HomeTeam"]).union(
            set(df_l[df_l["Sezon"] == son_sezon]["AwayTeam"])
        )
        for t in aktif_takimlar:
            ev_h, ev_s, dep_h, dep_s = kats.get(t, (1.0, 1.0, 1.0, 1.0))
            pi_ev, pi_dep = pi_map.get(t, (0.0, 0.0))
            avrupa_takim_indeksi[t] = {
                "lig": kod, "lig_ad": TUM_VERI_LIGLERI[kod],
                "ev_h": ev_h, "ev_s": ev_s, "dep_h": dep_h, "dep_s": dep_s,
                "pi_ev": pi_ev, "pi_dep": pi_dep,
            }

avrupa_havuzu = set(avrupa_takim_indeksi.keys())

# ==========================================================
# ÜST HERO BAŞLIK
# ==========================================================
hero_html = (
    '<div class="hero-box">'
    '<div class="hero-title">⚽ QuantBet Pro — Value Bet &amp; UEFA Analiz Terminali</div>'
    '<div class="hero-sub">Hibrit (Poisson + Pi-Rating) • Uç Skor Kırpması • İlk Yarı Game-State • Sıcaklık Kalibrasyonu • Büro Belirsizlik Radarı</div>'
    '<div class="pill-row">'
    f'<span class="pill pill-green">● Motor Aktif ({toplam_mac_sayisi:,} Maç)</span>'
    '<span class="pill pill-blue">4 Onaylı Lig + 3 UEFA Kupası</span>'
    f'<span class="pill pill-gold">🧠 Son Kalibrasyon: {html.escape(str(MODEL_PARAMS.get("son_guncelleme", "-")))}</span>'
    f'<span class="pill">11 Avrupa Ligi Havuzu ({len(avrupa_havuzu)} Takım)</span>'
    '</div>'
    '</div>'
)
st.markdown(hero_html, unsafe_allow_html=True)

# ==========================================================
# SOL KONTROL PANELİ (SIDEBAR)
# ==========================================================
with st.sidebar:
    st.markdown("### ⚙️ Kontrol Paneli")
    kasa = st.number_input("💰 Güncel Kasa (₺)", min_value=100.0, value=1000.0, step=100.0)

    iddaa_iskonto = st.slider(
        "📉 İddaa Oran İskontosu (%)",
        min_value=0, max_value=15, value=0, step=1,
        help="Avrupa büro oranları İddaa'ya göre ortalama %5-%8 yüksektir. Canlı bültende İddaa'ya göre süzmek için %5-%7 yapabilirsiniz.",
    )
    eksik_veri_engelle = st.toggle(
        "🛡️ Eksik Eşleşmeli Maçları Engelle",
        value=True,
        help="Veritabanında karşılığı bulunmayan UEFA/dış lig takımlarına yanlışlıkla 'OYNA' sinyali üretilmesini önler.",
    )

    st.divider()
    veri_kaynagi = st.radio(
        "📡 Fikstür & Oran Kaynağı",
        ["The Odds API (Canlı + UEFA)", "Football-Data (Ücretsiz Ligler)"],
    )

    varsayilan_api_key = ""
    try:
        varsayilan_api_key = st.secrets.get("ODDS_API_KEY", "")
    except Exception:
        pass

    odds_api_key = ""
    secili_api_orglar = list(TUM_ORGANIZASYONLAR.keys())
    if veri_kaynagi == "The Odds API (Canlı + UEFA)":
        odds_api_key = st.text_input(
            "🔑 The Odds API Anahtarı",
            value=varsayilan_api_key,
            type="password",
            help="Secrets kısmına kaydettiyseniz otomatik dolu gelir.",
        )
        secili_api_orglar = st.multiselect(
            "🎯 Taranacak Organizasyonlar",
            options=list(TUM_ORGANIZASYONLAR.keys()),
            default=list(TUM_ORGANIZASYONLAR.keys()),
            format_func=lambda k: f"{TUM_ORGANIZASYONLAR[k]['ikon']} {TUM_ORGANIZASYONLAR[k]['ad']}",
        )

    if st.button("🔄 Verileri Şimdi Yenile", width="stretch"):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.markdown("**📌 Onaylı Ligler (Auto-ML)**")
    for kod, ayar in ONAYLI_LIGLER.items():
        st.caption(
            f"{ayar['ikon']} **{ayar['ad']}** — {', '.join(ayar['aktif'])} "
            f"(Piyasa %{int(ayar['piyasa_payi']*100)} | Pi %{int(ayar.get('pi_payi',0.18)*100)})"
        )

    st.markdown("**🏆 UEFA Kupaları (Çapraz-Lig)**")
    for kod, ayar in UEFA_KUPALARI.items():
        st.caption(f"{ayar['ikon']} **{ayar['ad']}** — {', '.join(ayar['aktif'])}")


# ==========================================================
# ANA SEKMELER
# ==========================================================
sekme1, sekme2, sekme3, sekme4 = st.tabs([
    "🔥 Canlı Bülten & Fırsatlar",
    "🧮 Manuel İddaa Hesaplayıcı",
    "🎬 Tahmin Karnesi & Animasyon",
    "📊 Güç Endeksi & Auto-ML",
])

# ----------------------------------------------------------
# SEKME 1: CANLI BÜLTEN & VALUE FIRSATLARI
# ----------------------------------------------------------
with sekme1:
    mac_listesi = []
    if veri_kaynagi == "Football-Data (Ücretsiz Ligler)":
        mac_listesi, hata = fikstur_cek_football_data()
        if hata:
            st.warning(f"Fikstür uyarısı: {hata}")
        st.caption("ℹ️ Not: UEFA Kupaları fikstürü için sol menüden **The Odds API** seçin.")
    else:
        if not odds_api_key:
            st.info("🔑 Canlı lig ve UEFA oranlarını çekmek için sol menüden **The Odds API** anahtarınızı girin.")
        elif not secili_api_orglar:
            st.warning("Lütfen sol menüden en az bir lig veya UEFA kupası seçin.")
        else:
            mac_listesi, hatalar, kalan_kota = fikstur_cek_odds_api(
                odds_api_key, secili_api_orglar, lig_takimlari, avrupa_havuzu
            )
            if kalan_kota is not None:
                st.caption(f"📡 The Odds API kalan aylık istek hakkı: **{kalan_kota}**")
            for h in hatalar:
                st.warning(h)

    if iddaa_iskonto > 0:
        st.info(f"📉 **İddaa Marjı Filtresi Aktif:** Bülten oranlarına **-%{iddaa_iskonto}** iskonto uygulanarak Value hesabı yapılıyor.")

    if not mac_listesi:
        st.info(
            "Seçili kaynakta şu an yaklaşan maç bulunamadı. "
            "Hemen analiz yapmak için **🧮 Manuel İddaa Hesaplayıcı** veya **🎬 Tahmin Karnesi & Animasyon** sekmelerini inceleyebilirsiniz."
        )
    else:
        tum_analizler = []
        for m in mac_listesi:
            kod = m["org"]
            ayar = TUM_ORGANIZASYONLAR[kod]
            tarih = m["tarih"] if pd.notna(m["tarih"]) else pd.Timestamp.today()

            res = mac_analiz_motoru(
                kod, m["ev"], m["dep"], tarih,
                m["o1"], m["ox"], m["o2"], m["oust"], m["oalt"],
                lig_modelleri, lig_pi_haritasi, avrupa_takim_indeksi, son_mac_haritasi, son5_form_haritasi, kasa,
                sharp_o1=m.get("sharp_o1"), sharp_ox=m.get("sharp_ox"), sharp_o2=m.get("sharp_o2"),
                sharp_oust=m.get("sharp_oust"), sharp_oalt=m.get("sharp_oalt"),
                sharp_kaynak=m.get("sharp_kaynak", "Piyasa"),
                belirsizlik=m.get("belirsizlik", 0.0),
                iddaa_iskonto_pct=iddaa_iskonto,
                ev_eslesti=m.get("ev_eslesti", True),
                dep_eslesti=m.get("dep_eslesti", True),
                eksik_veri_engelle=eksik_veri_engelle,
            )
            karar = res["karar"]
            top_skor_str = " | ".join(f"{s} (%{p:.0f})" for s, p in res["top3_skor"])
            bel_str = (
                f"⚠️ ±{res['belirsizlik']:.1f}%"
                if res["yuksek_belirsizlik"]
                else (f"±{res['belirsizlik']:.1f}%" if res["belirsizlik"] > 0 else "Net")
            )
            tum_analizler.append({
                "kod": kod, "tip": ayar["tip"], "ikon": ayar["ikon"], "lig": ayar["ad"],
                "tarih": tarih.strftime("%Y-%m-%d"),
                "mac": f"{m['ev']} - {m['dep']}",
                "dinlenme": f"{int(res['d_ev'])}g vs {int(res['d_dep'])}g",
                "xg": f"{res['ev_xg']:.2f} - {res['dep_xg']:.2f}",
                "p1": res["p1"], "px": res["px"], "p2": res["p2"],
                "pkg_var": res["pkg_var"], "cs_1x": res["cs_1x"], "cs_x2": res["cs_x2"],
                "top3_skor": res["top3_skor"], "top_skor_str": top_skor_str,
                "ms_pct": f"{res['p1']*100:.0f}/{res['px']*100:.0f}/{res['p2']*100:.0f}",
                "au_pct": f"{res['pust']*100:.0f}/{res['palt']*100:.0f}",
                "kg_pct": f"%{res['pkg_var']*100:.0f} (Adil {1/max(res['pkg_var'],1e-4):.2f})",
                "cs_pct": f"1X %{res['cs_1x']*100:.0f} | X2 %{res['cs_x2']*100:.0f}",
                "belirsizlik": res["belirsizlik"],
                "yuksek_belirsizlik": res["yuksek_belirsizlik"],
                "belirsizlik_str": bel_str,
                "durum": "OYNA" if karar else "PAS",
                "karar": karar,
                "karar_metni": (
                    f"✅ {karar['secim']} @{karar['oran']:.2f} (Adil: {karar['adil']:.2f} | +%{karar['value']:.1f} | {karar['bahis_tl']:.0f}₺)"
                    if karar else ("🛡️ PAS (Eksik Eşleşme)" if (eksik_veri_engelle and res["eksik_eslesme"]) else "PAS")
                ),
                "bahis_tl": round(karar["bahis_tl"], 0) if karar else 0.0,
                "value": karar["value"] if karar else 0.0,
                "veri_notu": res["veri_notu"],
                "eksik_eslesme": res["eksik_eslesme"],
            })

        f_col1, f_col2 = st.columns([2, 1])
        filtre_grup = f_col1.radio(
            "Görünüm Filtresi",
            ["Tümü", "🏆 Sadece UEFA Kupaları", "🏟️ Sadece Ligler"],
            horizontal=True, label_visibility="collapsed",
        )
        sadece_oyna = f_col2.toggle("Sadece OYNA Fırsatları", value=False)

        filtrelenmis = tum_analizler
        if filtre_grup == "🏆 Sadece UEFA Kupaları":
            filtrelenmis = [x for x in filtrelenmis if x["tip"] == "uefa"]
        elif filtre_grup == "🏟️ Sadece Ligler":
            filtrelenmis = [x for x in filtrelenmis if x["tip"] == "lig"]

        oyna_listesi = sorted(
            [x for x in filtrelenmis if x["durum"] == "OYNA"],
            key=lambda x: x["value"], reverse=True,
        )
        eksik_sayisi = sum(1 for x in filtrelenmis if x["eksik_eslesme"])
        belirsiz_sayisi = sum(1 for x in filtrelenmis if x["yuksek_belirsizlik"])

        toplam_bahis = sum(x["bahis_tl"] for x in oyna_listesi)
        ort_val = np.mean([x["value"] for x in oyna_listesi]) if oyna_listesi else 0.0
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Taranan Maç</div><div class="kpi-val">{len(filtrelenmis)}</div><div class="kpi-sub">Eksik: {eksik_sayisi} | Belirsiz: {belirsiz_sayisi}</div></div>',
            unsafe_allow_html=True,
        )
        k2.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Value Fırsat (OYNA)</div><div class="kpi-val kpi-val-green">{len(oyna_listesi)}</div><div class="kpi-sub">İskonto: -%{iddaa_iskonto}</div></div>',
            unsafe_allow_html=True,
        )
        k3.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Toplam Kelly Bahsi</div><div class="kpi-val">{toplam_bahis:.0f} ₺</div><div class="kpi-sub">Belirsizlik korumalı</div></div>',
            unsafe_allow_html=True,
        )
        k4.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Ort. Value Avantajı</div><div class="kpi-val kpi-val-green">+%{ort_val:.1f}</div><div class="kpi-sub">Poisson + Pi-Rating Hibrit</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)

        if oyna_listesi:
            st.markdown("#### 🎯 Öne Çıkan Value Fırsatları (OYNA)")
            col_a, col_b = st.columns(2)
            for idx, item in enumerate(oyna_listesi):
                with col_a if idx % 2 == 0 else col_b:
                    render_bet_card(item)
        else:
            st.info("Bu filtrede şu an eşik üstü (+%4/+%5) Value fırsatı yakalanmadı.")

        st.markdown("#### 📋 Tüm Bülten Detay Tablosu")
        tablo_kaynak = oyna_listesi if sadece_oyna else filtrelenmis
        if tablo_kaynak:
            df_goster = pd.DataFrame([
                {
                    "Organizasyon": f"{x['ikon']} {x['lig']}",
                    "Tarih": x["tarih"],
                    "Maç": x["mac"],
                    "xG": x["xg"],
                    "1/X/2 %": x["ms_pct"],
                    "2.5 Ü/A %": x["au_pct"],
                    "KG Var": x["kg_pct"],
                    "Çifte Şans": x["cs_pct"],
                    "Olası Skorlar": x["top_skor_str"],
                    "Piyasa Netliği": x["belirsizlik_str"],
                    "Model": x["veri_notu"],
                    "Sistem Kararı": x["karar_metni"],
                }
                for x in tablo_kaynak
            ])
            st.dataframe(df_goster, width="stretch", hide_index=True)


# ----------------------------------------------------------
# SEKME 2: MANUEL İDDAA HESAPLAYICI
# ----------------------------------------------------------
with sekme2:
    st.markdown("#### 🧮 Anlık İddaa / Büro Oranı Value Hesaplayıcı")
    st.caption("Hibrit (Poisson + Pi-Rating), Power Devig, sıcaklık kalibrasyonu, KG Var/Yok, Çifte Şans, form ve ilk 3 skor.")

    secili_org = st.selectbox(
        "Organizasyon Seçin",
        options=list(TUM_ORGANIZASYONLAR.keys()),
        format_func=lambda k: (
            f"{TUM_ORGANIZASYONLAR[k]['ikon']} {TUM_ORGANIZASYONLAR[k]['ad']} "
            f"— Aktif: {', '.join(TUM_ORGANIZASYONLAR[k]['aktif'])}"
        ),
    )

    ayar_m = TUM_ORGANIZASYONLAR[secili_org]
    if ayar_m["tip"] == "lig":
        df_secili = lig_verileri[secili_org]
        son_sez = df_secili["Sezon"].max()
        secim_takimlari = sorted(
            set(df_secili[df_secili["Sezon"] == son_sez]["HomeTeam"]).union(
                set(df_secili[df_secili["Sezon"] == son_sez]["AwayTeam"])
            )
        )
        etiket_fn = lambda t: t
    else:
        secim_takimlari = sorted(avrupa_havuzu)
        etiket_fn = lambda t: f"{t} ({avrupa_takim_indeksi[t]['lig_ad']})"

    col_ev, col_dep, col_tar = st.columns([2, 2, 1.3])
    ev_sec = col_ev.selectbox("🏠 Ev Sahibi", secim_takimlari, index=0, format_func=etiket_fn)
    dep_sec = col_dep.selectbox("✈️ Deplasman", secim_takimlari, index=min(1, len(secim_takimlari) - 1), format_func=etiket_fn)
    mac_tarihi = col_tar.date_input("📅 Maç Tarihi", value=pd.Timestamp.today().date())

    st.markdown("**Güncel İddaa Oranları** *(KG Var/Yok opsiyoneldir; 0 bırakılırsa sadece adil oran hesaplanır)*")
    o1_c, o2_c, o3_c, o4_c, o5_c, o6_c, o7_c = st.columns(7)
    o1_in = o1_c.number_input("MS 1", min_value=1.01, value=1.85, step=0.05)
    ox_in = o2_c.number_input("MS X", min_value=1.01, value=3.40, step=0.05)
    o2_in = o3_c.number_input("MS 2", min_value=1.01, value=3.80, step=0.05)
    oust_in = o4_c.number_input("2.5 ÜST", min_value=1.01, value=1.75, step=0.05)
    oalt_in = o5_c.number_input("2.5 ALT", min_value=1.01, value=1.95, step=0.05)
    okgv_in = o6_c.number_input("KG VAR", min_value=0.0, value=0.0, step=0.05)
    okgy_in = o7_c.number_input("KG YOK", min_value=0.0, value=0.0, step=0.05)

    if st.button("🔍 Maçı Analiz Et", type="primary", width="stretch"):
        if ev_sec == dep_sec:
            st.error("Ev sahibi ve deplasman takımı aynı olamaz.")
        else:
            kgv_arg = okgv_in if okgv_in > 1.01 else np.nan
            kgy_arg = okgy_in if okgy_in > 1.01 else np.nan

            res = mac_analiz_motoru(
                secili_org, ev_sec, dep_sec, pd.Timestamp(mac_tarihi),
                o1_in, ox_in, o2_in, oust_in, oalt_in,
                lig_modelleri, lig_pi_haritasi, avrupa_takim_indeksi, son_mac_haritasi, son5_form_haritasi, kasa,
                sharp_kaynak="Power Devig",
                okg_var=kgv_arg, okg_yok=kgy_arg,
                iddaa_iskonto_pct=0.0,
                eksik_veri_engelle=False,
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Beklenen Gol (xG)</div><div class="kpi-val">{res["ev_xg"]:.2f} - {res["dep_xg"]:.2f}</div><div class="kpi-sub">Pi-Rating: {res["ev_pi"]:+.2f} vs {res["dep_pi"]:+.2f}</div></div>',
                unsafe_allow_html=True,
            )
            m2.markdown(
                f'<div class="kpi-card"><div class="kpi-label">MS 1 / X / 2</div><div class="kpi-val">{res["p1"]*100:.0f} / {res["px"]*100:.0f} / {res["p2"]*100:.0f}%</div><div class="kpi-sub">Adil: {1/res["p1"]:.2f} / {1/res["px"]:.2f} / {1/res["p2"]:.2f}</div></div>',
                unsafe_allow_html=True,
            )
            m3.markdown(
                f'<div class="kpi-card"><div class="kpi-label">2.5 ÜST / ALT</div><div class="kpi-val">{res["pust"]*100:.0f} / {res["palt"]*100:.0f}%</div><div class="kpi-sub">Adil: {1/res["pust"]:.2f} / {1/res["palt"]:.2f}</div></div>',
                unsafe_allow_html=True,
            )
            m4.markdown(
                f'<div class="kpi-card"><div class="kpi-label">KG VAR / YOK</div><div class="kpi-val">{res["pkg_var"]*100:.0f} / {res["pkg_yok"]*100:.0f}%</div><div class="kpi-sub">Adil: {1/res["pkg_var"]:.2f} / {1/res["pkg_yok"]:.2f}</div></div>',
                unsafe_allow_html=True,
            )

            f_c1, f_c2 = st.columns(2)
            with f_c1:
                st.markdown(
                    f'<div class="market-box">'
                    f'<div style="font-size:0.82rem;color:#94a3b8;font-weight:700;margin-bottom:8px;">📈 SON 5 LİG MAÇI FORMU &amp; DİNLENME</div>'
                    f'<div style="margin-bottom:6px;"><b>{html.escape(ev_sec)}</b> ({int(res["d_ev"])}g): &nbsp; {form_html_uret(res["ev_form"])}</div>'
                    f'<div><b>{html.escape(dep_sec)}</b> ({int(res["d_dep"])}g): &nbsp; {form_html_uret(res["dep_form"])}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with f_c2:
                skor_rozet = "".join(
                    f'<span class="score-chip" style="font-size:0.85rem;padding:4px 10px;">{s} (%{p:.1f})</span>'
                    for s, p in res["top3_skor"]
                )
                st.markdown(
                    f'<div class="market-box">'
                    f'<div style="font-size:0.82rem;color:#94a3b8;font-weight:700;margin-bottom:8px;">🔮 EN OLASI 3 SKOR &amp; ÇİFTE ŞANS ADİL ORANLAR</div>'
                    f'<div style="margin-bottom:8px;">{skor_rozet}</div>'
                    f'<div style="font-size:0.84rem;color:#cbd5e1;">'
                    f'<b>1X:</b> %{res["cs_1x"]*100:.0f} (Adil {1/res["cs_1x"]:.2f}) &nbsp;|&nbsp; '
                    f'<b>X2:</b> %{res["cs_x2"]*100:.0f} (Adil {1/res["cs_x2"]:.2f}) &nbsp;|&nbsp; '
                    f'<b>12:</b> %{res["cs_12"]*100:.0f} (Adil {1/res["cs_12"]:.2f})'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )

            karar = res["karar"]
            if karar:
                st.markdown(
                    f'<div class="decision-play">'
                    f'<div style="font-size:1.2rem;font-weight:800;color:#34d399;">✅ OYNA: {karar["secim"]} @{karar["oran"]:.2f}</div>'
                    f'<div style="margin-top:6px;color:#e2e8f0;">'
                    f'Adil Oran: <b>{karar["adil"]:.2f}</b> &nbsp;|&nbsp; '
                    f'Value Avantajı: <b>+%{karar["value"]:.1f}</b> &nbsp;|&nbsp; '
                    f'Önerilen Çeyrek Kelly Bahsi: <b>{karar["bahis_tl"]:.0f} ₺</b> &nbsp;|&nbsp; '
                    f'Model: <i>{html.escape(res["veri_notu"])}</i>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="decision-pass">'
                    f'<div style="font-size:1.1rem;font-weight:800;color:#cbd5e1;">⛔ PAS — Değerli Oran Yok</div>'
                    f'<div style="margin-top:4px;color:#94a3b8;">'
                    f'Onaylı piyasalarda yeterli Value (+%4/+%5) veya güvenli oran aralığı oluşmadı. '
                    f'(Model: {html.escape(res["veri_notu"])})'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )


# ----------------------------------------------------------
# SEKME 3: ANİMASYONLU TAHMİN KARNESİ (TUTTU / TUTMADI)
# ----------------------------------------------------------
with sekme3:
    st.markdown("#### 🎬 Önerilen Maçların Gerçek Sonuç Karnesi (Walk-Forward Animasyon)")
    st.caption(
        "Hibrit model, seçili ligin en güncel maçlarını hiç görmeden tahmin eder, yalnızca 'OYNA' sinyali verdiği maçları "
        "gerçek skorlarla eşleştirip tutma durumunu ve kasa hareketini canlı animasyonla gösterir."
    )

    c_l, c_m = st.columns([2, 1])
    karne_lig = c_l.selectbox(
        "Karne Ligi Seçin",
        options=list(ONAYLI_LIGLER.keys()),
        format_func=lambda k: f"{ONAYLI_LIGLER[k]['ikon']} {ONAYLI_LIGLER[k]['ad']}",
    )
    karne_pencere = c_m.slider("Taranacak Son Maç Sayısı", min_value=30, max_value=120, value=60, step=10)

    if karne_lig in lig_verileri:
        kayitlar, ozet = gecmis_karne_hesapla(karne_lig, lig_verileri[karne_lig], baslangic_kasa=kasa, mac_sayisi=karne_pencere)
        if not kayitlar:
            st.info("Bu pencerede sistemin eşik üstü 'OYNA' önerisi verdiği maç bulunamadı. Maç sayısını artırmayı deneyin.")
        else:
            animasyonlu_karne_bileseni(kayitlar, kasa)
            with st.expander("📋 Tüm Karne Satırlarını Tablo Olarak Gör"):
                df_k = pd.DataFrame(kayitlar)
                df_k["Sonuç"] = df_k["tuttu"].map({True: "✅ TUTTU", False: "❌ TUTMADI"})
                st.dataframe(
                    df_k[["tarih", "mac", "skor", "secim", "oran", "value", "bahis", "Sonuç", "net", "kasa"]],
                    width="stretch",
                    hide_index=True,
                )


# ----------------------------------------------------------
# SEKME 4: GÜÇ ENDEKSİ & AUTO-ML KALİBRASYON GEÇMİŞİ
# ----------------------------------------------------------
with sekme4:
    st.markdown("#### 📊 Avrupa Genel & Lig Bazlı Güç Endeksi (İteratif + Pi-Rating)")
    guc_secim = st.selectbox(
        "Sıralama Kapsamı",
        options=["AVRUPA_TOP"] + list(TUM_VERI_LIGLERI.keys()),
        format_func=lambda k: "🏆 Avrupa Genel Top 30 (UEFA Katsayı Düzeltmeli)" if k == "AVRUPA_TOP" else f"{TUM_VERI_LIGLERI[k]} ({k})",
    )

    if guc_secim == "AVRUPA_TOP":
        liste = []
        for t, info in avrupa_takim_indeksi.items():
            h_ort = (info["ev_h"] + info["dep_h"]) / 2
            s_ort = (info["ev_s"] + info["dep_s"]) / 2
            pi_ort = (info["pi_ev"] + info["pi_dep"]) / 2
            q = LIG_KALITE_CARPANI.get(info["lig"], 0.85)
            avrupa_puani = (h_ort / s_ort) * (q ** 1.5) * 100
            form_str = "".join(son5_form_haritasi.get(info["lig"], {}).get(t, [])) or "-"
            liste.append({
                "Takım": t, "Lig": info["lig_ad"], "Son 5": form_str,
                "Hücum": round(h_ort, 2), "Savunma (Düşük İyi)": round(s_ort, 2),
                "Pi-Rating": round(pi_ort, 2),
                "Avrupa Güç Endeksi": round(avrupa_puani, 1),
            })
        df_guc = pd.DataFrame(liste).sort_values("Avrupa Güç Endeksi", ascending=False).head(30)
        st.dataframe(df_guc, width="stretch", hide_index=True)
        st.bar_chart(df_guc.head(15).set_index("Takım")["Avrupa Güç Endeksi"])
    else:
        df_g = lig_verileri[guc_secim]
        son_sez = df_g["Sezon"].max()
        aktif_t = sorted(
            set(df_g[df_g["Sezon"] == son_sez]["HomeTeam"]).union(
                set(df_g[df_g["Sezon"] == son_sez]["AwayTeam"])
            )
        )
        _, _, kats = lig_modelleri[guc_secim]
        pi_map = lig_pi_haritasi.get(guc_secim, {})
        guc_list = []
        for t in aktif_t:
            ev_h, ev_s, dep_h, dep_s = kats.get(t, (1.0, 1.0, 1.0, 1.0))
            pi_e, pi_d = pi_map.get(t, (0.0, 0.0))
            h_ort = (ev_h + dep_h) / 2
            s_ort = (ev_s + dep_s) / 2
            form_str = "".join(son5_form_haritasi.get(guc_secim, {}).get(t, [])) or "-"
            guc_list.append({
                "Takım": t, "Son 5": form_str,
                "Hücum Katsayısı": round(h_ort, 2), "Savunma (Düşük İyi)": round(s_ort, 2),
                "Pi-Rating (Ev/Dep)": f"{pi_e:+.2f} / {pi_d:+.2f}",
                "Net Güç Endeksi": round((h_ort / s_ort) * 100, 1),
            })
        df_guc = pd.DataFrame(guc_list).sort_values("Net Güç Endeksi", ascending=False)
        st.dataframe(df_guc, width="stretch", hide_index=True)
        st.bar_chart(df_guc.set_index("Takım")["Net Güç Endeksi"])

    st.divider()
    st.markdown("#### 🧠 Auto-ML Haftalık Kalibrasyon Durumu")
    st.caption(f"Son Güncelleme: **{MODEL_PARAMS.get('son_guncelleme', '-')}** — {MODEL_PARAMS.get('egitim_notu', '')}")

    param_tablo = []
    for k, v in MODEL_PARAMS.get("ligler", {}).items():
        param_tablo.append({
            "Lig": f"{ONAYLI_LIGLER[k]['ikon']} {ONAYLI_LIGLER[k]['ad']}",
            "Gün Decay": v.get("decay_gun"),
            "xG Payı": v.get("xg_payi"),
            "Piyasa Payı": v.get("piyasa_payi"),
            "Pi-Rating Payı": v.get("pi_payi", 0.18),
            "Sıcaklık (T)": v.get("sicaklik", 1.00),
            "Dixon-Coles Rho": v.get("rho"),
            "Son Log-Loss": v.get("son_logloss") if v.get("son_logloss") is not None else "İlk eğitimi bekliyor",
            "Son Brier": v.get("son_brier") if v.get("son_brier") is not None else "-",
        })
    st.dataframe(pd.DataFrame(param_tablo), width="stretch", hide_index=True)

    gecmis = MODEL_PARAMS.get("gecmis", [])
    if gecmis:
        st.markdown("**Haftalık Öğrenme Geçmişi**")
        st.json(gecmis[-5:])
