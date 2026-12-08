from concurrent.futures import ThreadPoolExecutor
import difflib
import html
import io
import numpy as np
import pandas as pd
import requests
import streamlit as st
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
/* Ana Arka Plan ve Yazı Tipi */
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

/* Üst Hero Başlık */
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
.pill-green {
    border-color: #10b981;
    background: rgba(16, 185, 129, 0.14);
    color: #34d399;
}
.pill-gold {
    border-color: #f59e0b;
    background: rgba(245, 158, 11, 0.14);
    color: #fbbf24;
}
.pill-blue {
    border-color: #3b82f6;
    background: rgba(59, 130, 246, 0.14);
    color: #60a5fa;
}

/* KPI Özet Kartları */
.kpi-card {
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 14px;
    padding: 16px 18px;
    text-align: left;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
}
.kpi-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: #94a3b8;
    font-weight: 600;
}
.kpi-val {
    font-size: 1.65rem;
    font-weight: 800;
    color: #f8fafc;
    margin-top: 4px;
}
.kpi-val-green {
    color: #34d399;
}

/* Value Bet (OYNA) Maç Kartı */
.bet-card {
    background: linear-gradient(180deg, #111b30 0%, #0d1526 100%);
    border: 1px solid #1e3a5f;
    border-left: 4px solid #10b981;
    border-radius: 14px;
    padding: 16px 18px;
    margin-bottom: 14px;
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.3);
}
.bet-card-uefa {
    border-left-color: #f59e0b;
}
.bet-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
    font-size: 0.78rem;
    color: #94a3b8;
}
.bet-league {
    font-weight: 700;
    color: #e2e8f0;
}
.bet-teams {
    font-size: 1.15rem;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 8px;
}
.bet-meta {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
    font-size: 0.8rem;
    color: #94a3b8;
    margin-bottom: 10px;
}
.prob-bar-wrap {
    display: flex;
    height: 8px;
    border-radius: 6px;
    overflow: hidden;
    background: #1e293b;
    margin-bottom: 6px;
}
.prob-1 { background: #3b82f6; }
.prob-x { background: #64748b; }
.prob-2 { background: #ef4444; }
.prob-labels {
    display: flex;
    justify-content: space-between;
    font-size: 0.74rem;
    color: #94a3b8;
    margin-bottom: 12px;
}
.bet-action {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.35);
    border-radius: 10px;
    padding: 10px 14px;
}
.bet-pick {
    font-size: 1.0rem;
    font-weight: 800;
    color: #34d399;
}
.bet-numbers {
    font-size: 0.82rem;
    color: #d1fae5;
    font-weight: 600;
}

/* Sekme Stilleri */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background-color: #0f172a;
    padding: 6px;
    border-radius: 12px;
    border: 1px solid #1e293b;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: #94a3b8;
    font-weight: 600;
    padding: 8px 16px;
}
.stTabs [aria-selected="true"] {
    background-color: #1d4ed8 !important;
    color: #ffffff !important;
}

/* Manuel Karar Kutuları */
.decision-play {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(6, 78, 59, 0.35));
    border: 1px solid #10b981;
    border-radius: 14px;
    padding: 18px 20px;
    margin-top: 14px;
}
.decision-pass {
    background: rgba(51, 65, 85, 0.35);
    border: 1px solid #475569;
    border-radius: 14px;
    padding: 18px 20px;
    margin-top: 14px;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ==========================================================
# SABİTLER, ONAYLI LİGLER & UEFA ORGANİZASYONLARI
# ==========================================================
ONAYLI_LIGLER = {
    "T1": {
        "ad": "Süper Lig",
        "ikon": "🇹🇷",
        "piyasa_payi": 0.40,
        "rho": -0.07,
        "aktif": ["MS", "AU"],
        "odds_api_key": "soccer_turkey_super_league",
        "tip": "lig",
    },
    "E0": {
        "ad": "Premier Lig",
        "ikon": "🏴󠁧󠁢󠁥󠁮󠁧󠁿",
        "piyasa_payi": 0.55,
        "rho": -0.08,
        "aktif": ["MS", "AU"],
        "odds_api_key": "soccer_epl",
        "tip": "lig",
    },
    "D1": {
        "ad": "Bundesliga",
        "ikon": "🇩🇪",
        "piyasa_payi": 0.42,
        "rho": -0.06,
        "aktif": ["MS"],
        "odds_api_key": "soccer_germany_bundesliga",
        "tip": "lig",
    },
    "I1": {
        "ad": "Serie A",
        "ikon": "🇮🇹",
        "piyasa_payi": 0.55,
        "rho": -0.10,
        "aktif": ["AU"],
        "odds_api_key": "soccer_italy_serie_a",
        "tip": "lig",
    },
}

UEFA_KUPALARI = {
    "UCL": {
        "ad": "Şampiyonlar Ligi",
        "ikon": "🏆",
        "piyasa_payi": 0.60,
        "rho": -0.08,
        "aktif": ["MS", "AU"],
        "odds_api_key": "soccer_uefa_champs_league",
        "tip": "uefa",
    },
    "UEL": {
        "ad": "Avrupa Ligi",
        "ikon": "🟠",
        "piyasa_payi": 0.58,
        "rho": -0.08,
        "aktif": ["MS", "AU"],
        "odds_api_key": "soccer_uefa_europa_league",
        "tip": "uefa",
    },
    "UECL": {
        "ad": "Konferans Ligi",
        "ikon": "🟢",
        "piyasa_payi": 0.58,
        "rho": -0.08,
        "aktif": ["MS", "AU"],
        "odds_api_key": "soccer_uefa_europa_conference_league",
        "tip": "uefa",
    },
}

TUM_ORGANIZASYONLAR = {**ONAYLI_LIGLER, **UEFA_KUPALARI}

# UEFA maçlarında takım güçlerini besleyen ek Avrupa yerel ligleri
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

# Farklı liglerden gelen takımları UEFA'da dengelemek için lig kalite çarpanı
LIG_KALITE_CARPANI = {
    "E0": 1.12,
    "SP1": 1.08,
    "D1": 1.06,
    "I1": 1.06,
    "F1": 1.00,
    "P1": 0.94,
    "N1": 0.92,
    "B1": 0.89,
    "T1": 0.88,
    "SC0": 0.83,
    "G1": 0.83,
}

SEZONLAR = ["2324", "2425", "2526", "2627"]
HEADERS = {"User-Agent": "Mozilla/5.0"}

# The Odds API -> Football-Data.co.uk takım adı eşleştirme sözlüğü
TAKIM_ESLEME = {
    # Premier Lig
    "Manchester United": "Man United",
    "Manchester City": "Man City",
    "Newcastle United": "Newcastle",
    "Nottingham Forest": "Nott'm Forest",
    "Tottenham Hotspur": "Tottenham",
    "West Ham United": "West Ham",
    "Wolverhampton Wanderers": "Wolves",
    "Brighton and Hove Albion": "Brighton",
    "Leicester City": "Leicester",
    "Ipswich Town": "Ipswich",
    "Leeds United": "Leeds",
    "Aston Villa": "Aston Villa",
    # Bundesliga
    "Bayern Munich": "Bayern Munich",
    "Borussia Dortmund": "Dortmund",
    "Bayer Leverkusen": "Leverkusen",
    "Borussia Monchengladbach": "M'gladbach",
    "Eintracht Frankfurt": "Ein Frankfurt",
    "VfB Stuttgart": "Stuttgart",
    "VfL Wolfsburg": "Wolfsburg",
    "SC Freiburg": "Freiburg",
    "TSG Hoffenheim": "Hoffenheim",
    "FSV Mainz 05": "Mainz",
    "FC Augsburg": "Augsburg",
    "SV Werder Bremen": "Werder Bremen",
    "1. FC Union Berlin": "Union Berlin",
    "1. FC Heidenheim": "Heidenheim",
    "RB Leipzig": "RB Leipzig",
    # Serie A
    "AC Milan": "Milan",
    "Inter Milan": "Inter",
    "AS Roma": "Roma",
    "SS Lazio": "Lazio",
    "Hellas Verona": "Verona",
    "Atalanta BC": "Atalanta",
    "SSC Napoli": "Napoli",
    "ACF Fiorentina": "Fiorentina",
    "Bologna FC": "Bologna",
    # Süper Lig
    "Fenerbahce SK": "Fenerbahce",
    "Galatasaray SK": "Galatasaray",
    "Besiktas JK": "Besiktas",
    "Trabzonspor": "Trabzonspor",
    "Istanbul Basaksehir": "Buyuksehyr",
    "Basaksehir": "Buyuksehyr",
    "Caykur Rizespor": "Rizespor",
    "Kasimpasa SK": "Kasimpasa",
    "Gaziantep FK": "Gaziantep",
    "Samsunspor": "Samsunspor",
    # La Liga
    "FC Barcelona": "Barcelona",
    "Atletico Madrid": "Ath Madrid",
    "Athletic Bilbao": "Ath Bilbao",
    "Real Betis": "Betis",
    "Real Sociedad": "Sociedad",
    "Villarreal CF": "Villarreal",
    "Sevilla FC": "Sevilla",
    "Valencia CF": "Valencia",
    "Girona FC": "Girona",
    "Celta Vigo": "Celta",
    "Rayo Vallecano": "Vallecano",
    # Ligue 1
    "Paris Saint Germain": "Paris SG",
    "Paris Saint-Germain": "Paris SG",
    "Olympique Marseille": "Marseille",
    "Olympique Lyonnais": "Lyon",
    "AS Monaco": "Monaco",
    "LOSC Lille": "Lille",
    "OGC Nice": "Nice",
    "RC Lens": "Lens",
    "Stade Brestois 29": "Brest",
    "Stade Rennais": "Rennes",
    # Portekiz, Hollanda, Belçika, İskoçya, Yunanistan
    "SL Benfica": "Benfica",
    "FC Porto": "Porto",
    "Sporting Lisbon": "Sp Lisbon",
    "Sporting CP": "Sp Lisbon",
    "SC Braga": "Sp Braga",
    "Vitoria Guimaraes": "Guimaraes",
    "AFC Ajax": "Ajax",
    "PSV Eindhoven": "PSV Eindhoven",
    "Feyenoord": "Feyenoord",
    "AZ Alkmaar": "AZ Alkmaar",
    "FC Twente": "Twente",
    "Club Brugge": "Club Brugge",
    "RSC Anderlecht": "Anderlecht",
    "Union Saint-Gilloise": "St. Gilloise",
    "KAA Gent": "Gent",
    "Celtic": "Celtic",
    "Rangers": "Rangers",
    "Olympiacos": "Olympiakos",
    "Olympiacos Piraeus": "Olympiakos",
    "PAOK": "PAOK",
    "Panathinaikos": "Panathinaikos",
    "AEK Athens": "AEK",
}


# ==========================================================
# PARALEL VERİ ÇEKME & MODEL HAZIRLAMA
# ==========================================================
def _tek_lig_indir(lig_kodu):
    veri_listesi = []
    for sezon in SEZONLAR:
        url = f"https://www.football-data.co.uk/mmz4281/{sezon}/{lig_kodu}.csv"
        try:
            r = requests.get(url, headers=HEADERS, timeout=10)
            if r.status_code == 200:
                df_temp = pd.read_csv(io.BytesIO(r.content), encoding="utf-8-sig")
                df_temp.columns = df_temp.columns.str.strip()
                df_temp["Sezon"] = sezon
                gerekli = [
                    "HS", "AS", "HST", "AST", "HC", "AC",
                    "B365H", "B365D", "B365A", "AvgH", "AvgD", "AvgA",
                    "B365>2.5", "B365<2.5", "Avg>2.5", "Avg<2.5",
                ]
                for col in gerekli:
                    if col not in df_temp.columns:
                        df_temp[col] = np.nan
                df_temp = df_temp.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
                veri_listesi.append(df_temp)
        except Exception:
            pass

    if not veri_listesi:
        return lig_kodu, pd.DataFrame(), {}

    df = pd.concat(veri_listesi, ignore_index=True).copy()
    df["Tarih"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Tarih"]).sort_values("Tarih").reset_index(drop=True)

    oran_df = pd.DataFrame({
        "O1": df["AvgH"].fillna(df["B365H"]),
        "OX": df["AvgD"].fillna(df["B365D"]),
        "O2": df["AvgA"].fillna(df["B365A"]),
        "OUst": df["Avg>2.5"].fillna(df["B365>2.5"]),
        "OAlt": df["Avg<2.5"].fillna(df["B365<2.5"]),
    })
    df = pd.concat([df, oran_df], axis=1)

    son_mac = {}
    for row in df.itertuples():
        t = row.Tarih
        son_mac[row.HomeTeam] = t
        son_mac[row.AwayTeam] = t

    return lig_kodu, df, son_mac


@st.cache_data(ttl=21600, show_spinner=False)
def tum_avrupa_verilerini_yukle():
    lig_verileri = {}
    son_mac_haritasi = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        sonuclar = list(ex.map(_tek_lig_indir, list(TUM_VERI_LIGLERI.keys())))
    for kod, df_l, sm in sonuclar:
        if not df_l.empty:
            lig_verileri[kod] = df_l
            son_mac_haritasi[kod] = sm
    return lig_verileri, son_mac_haritasi


def lig_katsayilarini_hesapla(df, decay=0.0055, prior_mac=7.0, xg_payi=0.55):
    fthg = df["FTHG"].to_numpy(dtype=float)
    ftag = df["FTAG"].to_numpy(dtype=float)
    hs = df["HS"].to_numpy(dtype=float)
    as_ = df["AS"].to_numpy(dtype=float)
    hst = df["HST"].to_numpy(dtype=float)
    ast = df["AST"].to_numpy(dtype=float)
    hc = df["HC"].to_numpy(dtype=float)
    ac = df["AC"].to_numpy(dtype=float)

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

    ef_ev = (1 - xg_payi) * fthg + xg_payi * xg_ev_seri
    ef_dep = (1 - xg_payi) * ftag + xg_payi * xg_dep_seri

    n = len(df)
    w = np.exp(-decay * (n - 1 - np.arange(n)))
    w_sum = np.sum(w)
    ort_ev = np.sum(ef_ev * w) / w_sum
    ort_dep = np.sum(ef_dep * w) / w_sum

    h_series = df["HomeTeam"].to_numpy()
    a_series = df["AwayTeam"].to_numpy()
    takimlar = sorted(set(h_series).union(set(a_series)))

    katsayilar = {}
    for t in takimlar:
        m_ev = (h_series == t)
        m_dep = (a_series == t)
        we = np.sum(w[m_ev])
        wd = np.sum(w[m_dep])
        heh = (np.sum(ef_ev[m_ev] * w[m_ev]) / we / ort_ev) if we > 0 else 1.0
        hes = (np.sum(ef_dep[m_ev] * w[m_ev]) / we / ort_dep) if we > 0 else 1.0
        hdh = (np.sum(ef_dep[m_dep] * w[m_dep]) / wd / ort_dep) if wd > 0 else 1.0
        hds = (np.sum(ef_ev[m_dep] * w[m_dep]) / wd / ort_ev) if wd > 0 else 1.0
        katsayilar[t] = (
            (we * heh + prior_mac) / (we + prior_mac),
            (we * hes + prior_mac) / (we + prior_mac),
            (wd * hdh + prior_mac) / (wd + prior_mac),
            (wd * hds + prior_mac) / (wd + prior_mac),
        )
    return ort_ev, ort_dep, katsayilar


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
                    oust = oran_al(df_fix, idx, "Avg>2.5", "B365>2.5")
                    oalt = oran_al(df_fix, idx, "Avg<2.5", "B365<2.5")
                    if not pd.isna(o1) and not pd.isna(ox) and not pd.isna(o2):
                        maclar.append({
                            "org": row["Div"],
                            "tarih": pd.to_datetime(row["Date"], dayfirst=True, errors="coerce"),
                            "ev": str(row["HomeTeam"]).strip(),
                            "dep": str(row["AwayTeam"]).strip(),
                            "o1": float(o1),
                            "ox": float(ox),
                            "o2": float(o2),
                            "oust": float(oust) if not pd.isna(oust) else np.nan,
                            "oalt": float(oalt) if not pd.isna(oalt) else np.nan,
                        })
        else:
            hata = f"HTTP {r.status_code}"
    except Exception as e:
        hata = str(e)
    return maclar, hata


@st.cache_data(ttl=1800, show_spinner=False)
def fikstur_cek_odds_api(api_key, secili_orglar, lig_takimlari_haritasi, avrupa_havuzu):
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

                for bm in event.get("bookmakers", []):
                    for mkt in bm.get("markets", []):
                        if mkt.get("key") == "h2h":
                            for out in mkt.get("outcomes", []):
                                name = out.get("name")
                                price = out.get("price")
                                if name == ev_raw:
                                    h_oranlar.append(price)
                                elif name == dep_raw:
                                    a_oranlar.append(price)
                                elif name == "Draw":
                                    d_oranlar.append(price)
                        elif mkt.get("key") == "totals":
                            for out in mkt.get("outcomes", []):
                                if out.get("point") == 2.5:
                                    if out.get("name") == "Over":
                                        ust_oranlar.append(out.get("price"))
                                    elif out.get("name") == "Under":
                                        alt_oranlar.append(out.get("price"))

                if h_oranlar and d_oranlar and a_oranlar:
                    ev_ad, _ = takim_eslestir(ev_raw, havuz)
                    dep_ad, _ = takim_eslestir(dep_raw, havuz)
                    maclar.append({
                        "org": kod,
                        "tarih": tarih,
                        "ev": ev_ad,
                        "dep": dep_ad,
                        "o1": float(np.mean(h_oranlar)),
                        "ox": float(np.mean(d_oranlar)),
                        "o2": float(np.mean(a_oranlar)),
                        "oust": float(np.mean(ust_oranlar)) if ust_oranlar else np.nan,
                        "oalt": float(np.mean(alt_oranlar)) if alt_oranlar else np.nan,
                    })
        except Exception as e:
            hatalar.append(f"{ayar['ad']}: {e}")

    return maclar, hatalar, kalan_kota


# ==========================================================
# TAHMİN VE ÇAPRAZ-LİG UEFA MOTORU
# ==========================================================
def poisson_dixon_coles(ev_xg, dep_xg, rho, piyasa_payi, o1, ox, o2, oust, oalt):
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

    marj_ms = (1 / o1) + (1 / ox) + (1 / o2)
    p1 = (1 - piyasa_payi) * ms1 + piyasa_payi * ((1 / o1) / marj_ms)
    px = (1 - piyasa_payi) * msx + piyasa_payi * ((1 / ox) / marj_ms)
    p2 = (1 - piyasa_payi) * ms2 + piyasa_payi * ((1 / o2) / marj_ms)

    pust, palt = ust25, alt25
    if not pd.isna(oust) and not pd.isna(oalt) and oust > 1.0 and oalt > 1.0:
        marj_au = (1 / oust) + (1 / oalt)
        pust = (1 - piyasa_payi) * ust25 + piyasa_payi * ((1 / oust) / marj_au)
        palt = (1 - piyasa_payi) * alt25 + piyasa_payi * ((1 / oalt) / marj_au)

    return p1, px, p2, pust, palt


def mac_analiz_motoru(
    org_kod, ev_takim, dep_takim, tarih, o1, ox, o2, oust, oalt,
    lig_modelleri, avrupa_takim_indeksi, son_mac_haritasi, kasa
):
    ayar = TUM_ORGANIZASYONLAR[org_kod]
    rho = ayar["rho"]
    yorgunluk_katsayi = 0.015
    veri_notu = "Tam Model"

    if ayar["tip"] == "lig":
        ort_ev, ort_dep, kats = lig_modelleri[org_kod]
        sm = son_mac_haritasi.get(org_kod, {})
        d_ev = float(np.clip((tarih - sm[ev_takim]).days, 3, 14)) if ev_takim in sm else 7.0
        d_dep = float(np.clip((tarih - sm[dep_takim]).days, 3, 14)) if dep_takim in sm else 7.0
        ev_h, ev_s, _, _ = kats.get(ev_takim, (1.0, 1.0, 1.0, 1.0))
        _, _, dep_h, dep_s = kats.get(dep_takim, (1.0, 1.0, 1.0, 1.0))
        dinlenme_fark = np.clip((d_ev - d_dep) * yorgunluk_katsayi, -0.06, 0.06)
        ev_xg = ev_h * dep_s * ort_ev * (1.0 + dinlenme_fark)
        dep_xg = dep_h * ev_s * ort_dep * (1.0 - dinlenme_fark)
        piyasa_payi = ayar["piyasa_payi"]
    else:
        # UEFA Çapraz-Lig Modeli
        ev_bilgi = avrupa_takim_indeksi.get(ev_takim)
        dep_bilgi = avrupa_takim_indeksi.get(dep_takim)

        d_ev, d_dep = 7.0, 7.0
        if ev_bilgi:
            sm_ev = son_mac_haritasi.get(ev_bilgi["lig"], {})
            if ev_takim in sm_ev:
                d_ev = float(np.clip((tarih - sm_ev[ev_takim]).days, 3, 14))
        if dep_bilgi:
            sm_dep = son_mac_haritasi.get(dep_bilgi["lig"], {})
            if dep_takim in sm_dep:
                d_dep = float(np.clip((tarih - sm_dep[dep_takim]).days, 3, 14))

        ev_h, ev_s = (ev_bilgi["ev_h"], ev_bilgi["ev_s"]) if ev_bilgi else (1.0, 1.0)
        dep_h, dep_s = (dep_bilgi["dep_h"], dep_bilgi["dep_s"]) if dep_bilgi else (1.0, 1.0)
        q_ev = LIG_KALITE_CARPANI.get(ev_bilgi["lig"], 0.84) if ev_bilgi else 0.84
        q_dep = LIG_KALITE_CARPANI.get(dep_bilgi["lig"], 0.84) if dep_bilgi else 0.84

        kalite_farki = (q_ev / q_dep) ** 0.75
        dinlenme_fark = np.clip((d_ev - d_dep) * yorgunluk_katsayi, -0.05, 0.05)

        # Avrupa kupaları baz gol beklentisi (ev 1.56, deplasman 1.18)
        ev_xg = np.clip(ev_h * dep_s * 1.56 * kalite_farki * (1.0 + dinlenme_fark), 0.35, 3.80)
        dep_xg = np.clip(dep_h * ev_s * 1.18 * (1.0 / kalite_farki) * (1.0 - dinlenme_fark), 0.25, 3.50)

        if ev_bilgi and dep_bilgi:
            piyasa_payi = ayar["piyasa_payi"]
            veri_notu = f"UEFA Çapraz ({ev_bilgi['lig']} vs {dep_bilgi['lig']})"
        elif ev_bilgi or dep_bilgi:
            piyasa_payi = 0.72
            veri_notu = "Kısmi Veri (Piyasa %72)"
        else:
            piyasa_payi = 0.85
            veri_notu = "Dış Lig (Piyasa %85)"

    p1, px, p2, pust, palt = poisson_dixon_coles(
        ev_xg, dep_xg, rho, piyasa_payi, o1, ox, o2, oust, oalt
    )

    oneriler = []
    if "MS" in ayar["aktif"]:
        for etiket, olas, oran in [("MS 1", p1, o1), ("MS X", px, ox), ("MS 2", p2, o2)]:
            deger = (olas * oran) - 1
            if 0.05 <= deger <= 0.22 and 1.45 <= oran <= 2.75:
                kelly_tl = min(kasa * 0.025, max(10.0, kasa * 0.25 * (deger / (oran - 1))))
                oneriler.append({
                    "secim": etiket,
                    "oran": oran,
                    "adil": 1 / olas,
                    "value": deger * 100,
                    "bahis_tl": kelly_tl,
                })

    if "AU" in ayar["aktif"] and not pd.isna(oust) and not pd.isna(oalt):
        for etiket, olas, oran in [("2.5 ÜST", pust, oust), ("2.5 ALT", palt, oalt)]:
            deger = (olas * oran) - 1
            if 0.04 <= deger <= 0.22 and 1.50 <= oran <= 2.50:
                kelly_tl = min(kasa * 0.025, max(10.0, kasa * 0.25 * (deger / (oran - 1))))
                oneriler.append({
                    "secim": etiket,
                    "oran": oran,
                    "adil": 1 / olas,
                    "value": deger * 100,
                    "bahis_tl": kelly_tl,
                })

    karar = max(oneriler, key=lambda x: x["value"]) if oneriler else None
    return {
        "ev_xg": ev_xg,
        "dep_xg": dep_xg,
        "d_ev": d_ev,
        "d_dep": d_dep,
        "p1": p1,
        "px": px,
        "p2": p2,
        "pust": pust,
        "palt": palt,
        "karar": karar,
        "veri_notu": veri_notu,
    }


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

    card_html = (
        f'<div class="{card_cls}">'
        f'<div class="bet-top">'
        f'<span class="bet-league">{lig_lbl}</span>'
        f'<span>📅 {item["tarih"]} &nbsp;|&nbsp; ⏱️ {item["dinlenme"]}</span>'
        f'</div>'
        f'<div class="bet-teams">{mac_lbl}</div>'
        f'<div class="bet-meta">'
        f'<span>🎯 xG: <b>{item["xg"]}</b></span>'
        f'<span>📈 2.5 Ü/A: <b>{item["au_pct"]}</b></span>'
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
with st.spinner("Avrupa ligleri ve 4 sezonluk istatistik veritabanı yükleniyor..."):
    lig_verileri, son_mac_haritasi = tum_avrupa_verilerini_yukle()
    lig_modelleri = {}
    lig_takimlari = {}
    avrupa_takim_indeksi = {}
    toplam_mac_sayisi = 0

    for kod, df_l in lig_verileri.items():
        toplam_mac_sayisi += len(df_l)
        ort_ev, ort_dep, kats = lig_katsayilarini_hesapla(df_l)
        lig_modelleri[kod] = (ort_ev, ort_dep, kats)
        lig_takimlari[kod] = set(df_l["HomeTeam"]).union(set(df_l["AwayTeam"]))

        son_sezon = df_l["Sezon"].max()
        aktif_takimlar = set(df_l[df_l["Sezon"] == son_sezon]["HomeTeam"]).union(
            set(df_l[df_l["Sezon"] == son_sezon]["AwayTeam"])
        )
        for t in aktif_takimlar:
            ev_h, ev_s, dep_h, dep_s = kats.get(t, (1.0, 1.0, 1.0, 1.0))
            avrupa_takim_indeksi[t] = {
                "lig": kod,
                "lig_ad": TUM_VERI_LIGLERI[kod],
                "ev_h": ev_h,
                "ev_s": ev_s,
                "dep_h": dep_h,
                "dep_s": dep_s,
            }

avrupa_havuzu = set(avrupa_takim_indeksi.keys())

# ==========================================================
# ÜST HERO BAŞLIK
# ==========================================================
hero_html = (
    '<div class="hero-box">'
    '<div class="hero-title">⚽ QuantBet Pro — Value Bet &amp; UEFA Analiz Terminali</div>'
    '<div class="hero-sub">Yapay xG v2 • Dixon-Coles • Dinlenme Faktörü • Piyasa Çıpalama • Çeyrek Kelly Kasa Yönetimi</div>'
    '<div class="pill-row">'
    f'<span class="pill pill-green">● Motor Aktif ({toplam_mac_sayisi:,} Maç Verisi)</span>'
    '<span class="pill pill-blue">4 Onaylı Lig (T1 • E0 • D1 • I1)</span>'
    '<span class="pill pill-gold">🏆 UEFA: Şampiyonlar • Avrupa • Konferans Ligi</span>'
    f'<span class="pill">11 Avrupa Ligi Referans Havuzu ({len(avrupa_havuzu)} Takım)</span>'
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
            help="Kota tasarrufu için sadece ilgilendiğiniz lig/kupaları seçebilirsiniz.",
        )

    if st.button("🔄 Verileri Şimdi Yenile", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.markdown("**📌 Onaylı Ligler**")
    for kod, ayar in ONAYLI_LIGLER.items():
        st.caption(f"{ayar['ikon']} **{ayar['ad']}** — {', '.join(ayar['aktif'])}")

    st.markdown("**🏆 UEFA Kupaları (Çapraz-Lig)**")
    for kod, ayar in UEFA_KUPALARI.items():
        st.caption(f"{ayar['ikon']} **{ayar['ad']}** — {', '.join(ayar['aktif'])}")


# ==========================================================
# ANA SEKMELER
# ==========================================================
sekme1, sekme2, sekme3 = st.tabs([
    "🔥 Canlı Bülten & Fırsatlar",
    "🧮 Manuel İddaa Hesaplayıcı",
    "📊 Avrupa & Lig Güç Endeksi",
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
        st.caption("ℹ️ Not: UEFA Kupaları (Şampiyonlar, Avrupa, Konferans Ligi) fikstürü için sol menüden **The Odds API** seçin.")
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

    if not mac_listesi:
        st.info(
            "Seçili kaynakta şu an yaklaşan maç bulunamadı. "
            "Hemen analiz yapmak için **🧮 Manuel İddaa Hesaplayıcı** sekmesini kullanabilirsiniz (UEFA maçları dahil)."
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
                lig_modelleri, avrupa_takim_indeksi, son_mac_haritasi, kasa,
            )
            karar = res["karar"]
            tum_analizler.append({
                "kod": kod,
                "tip": ayar["tip"],
                "ikon": ayar["ikon"],
                "lig": ayar["ad"],
                "tarih": tarih.strftime("%Y-%m-%d"),
                "mac": f"{m['ev']} - {m['dep']}",
                "dinlenme": f"{int(res['d_ev'])}g vs {int(res['d_dep'])}g",
                "xg": f"{res['ev_xg']:.2f} - {res['dep_xg']:.2f}",
                "p1": res["p1"],
                "px": res["px"],
                "p2": res["p2"],
                "ms_pct": f"{res['p1']*100:.0f}/{res['px']*100:.0f}/{res['p2']*100:.0f}",
                "au_pct": f"{res['pust']*100:.0f}/{res['palt']*100:.0f}",
                "durum": "OYNA" if karar else "PAS",
                "karar": karar,
                "karar_metni": (
                    f"✅ {karar['secim']} @{karar['oran']:.2f} (Adil: {karar['adil']:.2f} | +%{karar['value']:.1f} | {karar['bahis_tl']:.0f}₺)"
                    if karar else "PAS"
                ),
                "bahis_tl": round(karar["bahis_tl"], 0) if karar else 0.0,
                "value": karar["value"] if karar else 0.0,
                "veri_notu": res["veri_notu"],
            })

        # Filtre Çubuğu
        f_col1, f_col2 = st.columns([2, 1])
        filtre_grup = f_col1.radio(
            "Görünüm Filtresi",
            ["Tümü", "🏆 Sadece UEFA Kupaları", "🏟️ Sadece Ligler"],
            horizontal=True,
            label_visibility="collapsed",
        )
        sadece_oyna = f_col2.toggle("Sadece OYNA Fırsatları", value=False)

        filtrelenmis = tum_analizler
        if filtre_grup == "🏆 Sadece UEFA Kupaları":
            filtrelenmis = [x for x in filtrelenmis if x["tip"] == "uefa"]
        elif filtre_grup == "🏟️ Sadece Ligler":
            filtrelenmis = [x for x in filtrelenmis if x["tip"] == "lig"]

        oyna_listesi = sorted(
            [x for x in filtrelenmis if x["durum"] == "OYNA"],
            key=lambda x: x["value"],
            reverse=True,
        )

        # KPI Özet Satırı
        toplam_bahis = sum(x["bahis_tl"] for x in oyna_listesi)
        ort_val = np.mean([x["value"] for x in oyna_listesi]) if oyna_listesi else 0.0
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Taranan Maç</div><div class="kpi-val">{len(filtrelenmis)}</div></div>',
            unsafe_allow_html=True,
        )
        k2.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Value Fırsat (OYNA)</div><div class="kpi-val kpi-val-green">{len(oyna_listesi)}</div></div>',
            unsafe_allow_html=True,
        )
        k3.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Toplam Kelly Bahsi</div><div class="kpi-val">{toplam_bahis:.0f} ₺</div></div>',
            unsafe_allow_html=True,
        )
        k4.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Ort. Value Avantajı</div><div class="kpi-val kpi-val-green">+%{ort_val:.1f}</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)

        # Öne Çıkan OYNA Kartları
        if oyna_listesi:
            st.markdown("#### 🎯 Öne Çıkan Value Fırsatları (OYNA)")
            col_a, col_b = st.columns(2)
            for idx, item in enumerate(oyna_listesi):
                with col_a if idx % 2 == 0 else col_b:
                    render_bet_card(item)
        else:
            st.info("Bu filtrede şu an eşik üstü (+%4/+%5) Value fırsatı yakalanmadı.")

        # Tüm Maçlar Tablosu
        st.markdown("#### 📋 Tüm Bülten Detay Tablosu")
        tablo_kaynak = oyna_listesi if sadece_oyna else filtrelenmis
        if tablo_kaynak:
            df_goster = pd.DataFrame([
                {
                    "Organizasyon": f"{x['ikon']} {x['lig']}",
                    "Tarih": x["tarih"],
                    "Maç": x["mac"],
                    "Dinlenme": x["dinlenme"],
                    "xG": x["xg"],
                    "1/X/2 %": x["ms_pct"],
                    "2.5 Ü/A %": x["au_pct"],
                    "Model": x["veri_notu"],
                    "Sistem Kararı": x["karar_metni"],
                }
                for x in tablo_kaynak
            ])
            st.dataframe(df_goster, use_container_width=True, hide_index=True)


# ----------------------------------------------------------
# SEKME 2: MANUEL İDDAA HESAPLAYICI (LİG + UEFA)
# ----------------------------------------------------------
with sekme2:
    st.markdown("#### 🧮 Anlık İddaa / Büro Oranı Value Hesaplayıcı")
    st.caption("Hem onaylı 4 ligde hem de Şampiyonlar, Avrupa ve Konferans Ligi maçlarında anlık oran testi yapın.")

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

    st.markdown("**Güncel İddaa / Büro Oranları**")
    o1_c, o2_c, o3_c, o4_c, o5_c = st.columns(5)
    o1_in = o1_c.number_input("MS 1", min_value=1.01, value=1.85, step=0.05)
    ox_in = o2_c.number_input("MS X", min_value=1.01, value=3.40, step=0.05)
    o2_in = o3_c.number_input("MS 2", min_value=1.01, value=3.80, step=0.05)
    oust_in = o4_c.number_input("2.5 ÜST", min_value=1.01, value=1.75, step=0.05)
    oalt_in = o5_c.number_input("2.5 ALT", min_value=1.01, value=1.95, step=0.05)

    if st.button("🔍 Maçı Analiz Et", type="primary", use_container_width=True):
        if ev_sec == dep_sec:
            st.error("Ev sahibi ve deplasman takımı aynı olamaz.")
        else:
            res = mac_analiz_motoru(
                secili_org, ev_sec, dep_sec, pd.Timestamp(mac_tarihi),
                o1_in, ox_in, o2_in, oust_in, oalt_in,
                lig_modelleri, avrupa_takim_indeksi, son_mac_haritasi, kasa,
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Beklenen Gol (xG)</div><div class="kpi-val">{res["ev_xg"]:.2f} - {res["dep_xg"]:.2f}</div></div>',
                unsafe_allow_html=True,
            )
            m2.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Dinlenme Süresi</div><div class="kpi-val">{int(res["d_ev"])}g vs {int(res["d_dep"])}g</div></div>',
                unsafe_allow_html=True,
            )
            m3.markdown(
                f'<div class="kpi-card"><div class="kpi-label">MS 1 / X / 2</div><div class="kpi-val">{res["p1"]*100:.0f} / {res["px"]*100:.0f} / {res["p2"]*100:.0f}%</div></div>',
                unsafe_allow_html=True,
            )
            m4.markdown(
                f'<div class="kpi-card"><div class="kpi-label">2.5 ÜST / ALT</div><div class="kpi-val">{res["pust"]*100:.0f} / {res["palt"]*100:.0f}%</div></div>',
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
# SEKME 3: AVRUPA & LİG GÜÇ ENDEKSİ (POWER RANKINGS)
# ----------------------------------------------------------
with sekme3:
    st.markdown("#### 📊 Avrupa Genel & Lig Bazlı Güç Endeksi")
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
            q = LIG_KALITE_CARPANI.get(info["lig"], 0.85)
            avrupa_puani = (h_ort / s_ort) * (q ** 1.5) * 100
            liste.append({
                "Takım": t,
                "Lig": info["lig_ad"],
                "Hücum": round(h_ort, 2),
                "Savunma (Düşük İyi)": round(s_ort, 2),
                "Avrupa Güç Endeksi": round(avrupa_puani, 1),
            })
        df_guc = pd.DataFrame(liste).sort_values("Avrupa Güç Endeksi", ascending=False).head(30)
        st.dataframe(df_guc, use_container_width=True, hide_index=True)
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
        guc_list = []
        for t in aktif_t:
            ev_h, ev_s, dep_h, dep_s = kats.get(t, (1.0, 1.0, 1.0, 1.0))
            h_ort = (ev_h + dep_h) / 2
            s_ort = (ev_s + dep_s) / 2
            guc_list.append({
                "Takım": t,
                "Hücum Katsayısı": round(h_ort, 2),
                "Savunma (Düşük İyi)": round(s_ort, 2),
                "Net Güç Endeksi": round((h_ort / s_ort) * 100, 1),
            })
        df_guc = pd.DataFrame(guc_list).sort_values("Net Güç Endeksi", ascending=False)
        st.dataframe(df_guc, use_container_width=True, hide_index=True)
        st.bar_chart(df_guc.set_index("Takım")["Net Güç Endeksi"])
