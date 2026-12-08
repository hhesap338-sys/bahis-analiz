import difflib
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
    page_title="Value Bet Analiz Motoru v2.1",
    page_icon="⚽",
    layout="wide",
)

# ==========================================================
# SABİTLER VE ONAYLI LİG-PİYASA PORTFÖYÜ
# ==========================================================
ONAYLI_PORTFOY = {
    "T1": {
        "ad": "Süper Lig",
        "piyasa_payi": 0.40,
        "rho": -0.07,
        "aktif": ["MS", "AU"],
        "odds_api_key": "soccer_turkey_super_league",
    },
    "E0": {
        "ad": "Premier Lig",
        "piyasa_payi": 0.55,
        "rho": -0.08,
        "aktif": ["MS", "AU"],
        "odds_api_key": "soccer_epl",
    },
    "D1": {
        "ad": "Bundesliga",
        "piyasa_payi": 0.42,
        "rho": -0.06,
        "aktif": ["MS"],
        "odds_api_key": "soccer_germany_bundesliga",
    },
    "I1": {
        "ad": "Serie A",
        "piyasa_payi": 0.55,
        "rho": -0.10,
        "aktif": ["AU"],
        "odds_api_key": "soccer_italy_serie_a",
    },
}

SEZONLAR = ["2324", "2425", "2526", "2627"]
HEADERS = {"User-Agent": "Mozilla/5.0"}

# The Odds API -> Football-Data.co.uk yaygın takım ismi eşleştirmeleri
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
    "VfL Bochum": "Bochum",
    "FC St. Pauli": "St Pauli",
    "Holstein Kiel": "Holstein Kiel",
    # Serie A
    "AC Milan": "Milan",
    "Inter Milan": "Inter",
    "AS Roma": "Roma",
    "SS Lazio": "Lazio",
    "Hellas Verona": "Verona",
    "Atalanta BC": "Atalanta",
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
    "Eyupspor": "Eyupspor",
    "Goztepe": "Goztepe",
    "Samsunspor": "Samsunspor",
}


# ==========================================================
# VERİ ÇEKME VE ÖNBELLEKLEME
# ==========================================================
@st.cache_data(ttl=21600, show_spinner=False)
def lig_verisi_yukle(lig_kodu):
    veri_listesi = []
    for sezon in SEZONLAR:
        url = f"https://www.football-data.co.uk/mmz4281/{sezon}/{lig_kodu}.csv"
        try:
            r = requests.get(url, headers=HEADERS, timeout=12)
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
        return pd.DataFrame(), {}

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
    ev_dinlenme, dep_dinlenme = [], []
    for row in df.itertuples():
        t = row.Tarih
        d_ev = (t - son_mac[row.HomeTeam]).days if row.HomeTeam in son_mac else 7
        d_dep = (t - son_mac[row.AwayTeam]).days if row.AwayTeam in son_mac else 7
        ev_dinlenme.append(np.clip(d_ev, 3, 14))
        dep_dinlenme.append(np.clip(d_dep, 3, 14))
        son_mac[row.HomeTeam] = t
        son_mac[row.AwayTeam] = t

    df["DinlenmeEv"] = ev_dinlenme
    df["DinlenmeDep"] = dep_dinlenme
    return df, son_mac


@st.cache_data(ttl=21600, show_spinner=False)
def tum_ligleri_yukle():
    lig_verileri = {}
    son_mac_haritasi = {}
    for kod in ONAYLI_PORTFOY:
        df_l, sm = lig_verisi_yukle(kod)
        lig_verileri[kod] = df_l
        son_mac_haritasi[kod] = sm
    return lig_verileri, son_mac_haritasi


def takim_eslestir(api_adi, mevcut_takimlar):
    if api_adi in mevcut_takimlar:
        return api_adi
    if api_adi in TAKIM_ESLEME and TAKIM_ESLEME[api_adi] in mevcut_takimlar:
        return TAKIM_ESLEME[api_adi]
    eslesme = difflib.get_close_matches(api_adi, list(mevcut_takimlar), n=1, cutoff=0.55)
    return eslesme[0] if eslesme else api_adi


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
                df_fix = df_fix[df_fix["Div"].isin(ONAYLI_PORTFOY.keys())].copy()
                for idx, row in df_fix.iterrows():
                    o1 = oran_al(df_fix, idx, "AvgH", "B365H")
                    ox = oran_al(df_fix, idx, "AvgD", "B365D")
                    o2 = oran_al(df_fix, idx, "AvgA", "B365A")
                    oust = oran_al(df_fix, idx, "Avg>2.5", "B365>2.5")
                    oalt = oran_al(df_fix, idx, "Avg<2.5", "B365<2.5")
                    if not pd.isna(o1) and not pd.isna(ox) and not pd.isna(o2):
                        maclar.append({
                            "lig": row["Div"],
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
def fikstur_cek_odds_api(api_key, lig_takimlari_haritasi):
    maclar = []
    hatalar = []
    kalan_kota = None

    for kod, ayar in ONAYLI_PORTFOY.items():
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

            mevcut_takimlar = lig_takimlari_haritasi.get(kod, set())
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
                    maclar.append({
                        "lig": kod,
                        "tarih": tarih,
                        "ev": takim_eslestir(ev_raw, mevcut_takimlar),
                        "dep": takim_eslestir(dep_raw, mevcut_takimlar),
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
# ÇEKİRDEK ANALİZ MOTORU (v2.0.2)
# ==========================================================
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


def mac_tahmin_et(ort_ev, ort_dep, katsayilar, ev_takim, dep_takim, ayar, o1, ox, o2, oust=np.nan, oalt=np.nan, d_ev=7.0, d_dep=7.0, yorgunluk_katsayi=0.015):
    piyasa_payi = ayar["piyasa_payi"]
    rho = ayar["rho"]

    ev_h, ev_s, _, _ = katsayilar.get(ev_takim, (1.0, 1.0, 1.0, 1.0))
    _, _, dep_h, dep_s = katsayilar.get(dep_takim, (1.0, 1.0, 1.0, 1.0))

    dinlenme_fark = np.clip((d_ev - d_dep) * yorgunluk_katsayi, -0.06, 0.06)
    ev_xg = ev_h * dep_s * ort_ev * (1.0 + dinlenme_fark)
    dep_xg = dep_h * ev_s * ort_dep * (1.0 - dinlenme_fark)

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

    return ev_xg, dep_xg, p1, px, p2, pust, palt


def karar_uret(ayar, p1, px, p2, pust, palt, o1, ox, o2, oust, oalt, kasa):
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

    if not oneriler:
        return None
    return max(oneriler, key=lambda x: x["value"])


# ==========================================================
# ARAYÜZ (SIDEBAR & ANA EKRAN)
# ==========================================================
st.title("⚽ Value Bet Analiz Motoru (v2.1)")
st.caption("Yapay xG v2 + Dixon-Coles + Dinlenme Faktörü + Piyasa Çıpalama + Çeyrek Kelly")

with st.sidebar:
    st.header("⚙️ Kontrol Paneli")
    kasa = st.number_input("Güncel Kasa (₺)", min_value=100.0, value=1000.0, step=100.0)

    veri_kaynagi = st.radio(
        "Fikstür & Oran Kaynağı",
        ["Football-Data (Ücretsiz Otomatik)", "The Odds API (Canlı Oranlar)"],
    )

    varsayilan_api_key = ""
    try:
        varsayilan_api_key = st.secrets.get("ODDS_API_KEY", "")
    except Exception:
        pass

    odds_api_key = ""
    if veri_kaynagi == "The Odds API (Canlı Oranlar)":
        odds_api_key = st.text_input(
            "The Odds API Anahtarı",
            value=varsayilan_api_key,
            type="password",
            help="the-odds-api.com adresinden ücretsiz alabilirsiniz (aylık 500 istek).",
        )

    if st.button("🔄 Verileri Şimdi Yenile", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.subheader("Onaylı Portföy")
    for kod, ayar in ONAYLI_PORTFOY.items():
        st.markdown(f"- **{ayar['ad']} ({kod}):** {', '.join(ayar['aktif'])}")

with st.spinner("4 sezonluk geçmiş maç verileri yükleniyor..."):
    lig_verileri, son_mac_haritasi = tum_ligleri_yukle()
    lig_modelleri = {}
    lig_takimlari = {}
    for kod, df_l in lig_verileri.items():
        if not df_l.empty:
            lig_modelleri[kod] = lig_katsayilarini_hesapla(df_l)
            lig_takimlari[kod] = set(df_l["HomeTeam"]).union(set(df_l["AwayTeam"]))

sekme1, sekme2, sekme3 = st.tabs([
    "📋 Haftalık Otomatik Bülten",
    "🧮 Manuel İddaa Hesaplayıcı",
    "📊 Lig Güç Endeksi",
])

# ----------------------------------------------------------
# SEKME 1: HAFTALIK OTOMATİK BÜLTEN
# ----------------------------------------------------------
with sekme1:
    mac_listesi = []
    if veri_kaynagi == "Football-Data (Ücretsiz Otomatik)":
        mac_listesi, hata = fikstur_cek_football_data()
        if hata:
            st.warning(f"Fikstür çekilirken uyarı: {hata}")
    else:
        if not odds_api_key:
            st.info("Canlı oranları çekmek için sol menüden **The Odds API** anahtarınızı girin.")
        else:
            mac_listesi, hatalar, kalan_kota = fikstur_cek_odds_api(odds_api_key, lig_takimlari)
            if kalan_kota is not None:
                st.caption(f"The Odds API kalan aylık istek hakkı: **{kalan_kota}**")
            for h in hatalar:
                st.warning(h)

    if not mac_listesi:
        st.info(
            "Şu an seçili kaynakta aktif maç bulunamadı (Football-Data bülteni genellikle hafta sonuna yakın güncellenir). "
            "Hemen analiz yapmak için **Manuel İddaa Hesaplayıcı** sekmesini kullanabilir veya **The Odds API** seçebilirsiniz."
        )
    else:
        satirlar = []
        value_firsatlari = []
        for m in mac_listesi:
            kod = m["lig"]
            if kod not in lig_modelleri:
                continue
            ayar = ONAYLI_PORTFOY[kod]
            ort_ev, ort_dep, katsayilar = lig_modelleri[kod]
            sm = son_mac_haritasi[kod]

            tarih = m["tarih"] if pd.notna(m["tarih"]) else pd.Timestamp.today()
            ev, dep = m["ev"], m["dep"]
            d_ev = float(np.clip((tarih - sm[ev]).days, 3, 14)) if ev in sm else 7.0
            d_dep = float(np.clip((tarih - sm[dep]).days, 3, 14)) if dep in sm else 7.0

            exg, dxg, p1, px, p2, pust, palt = mac_tahmin_et(
                ort_ev, ort_dep, katsayilar, ev, dep, ayar,
                m["o1"], m["ox"], m["o2"], m["oust"], m["oalt"], d_ev, d_dep
            )
            karar = karar_uret(
                ayar, p1, px, p2, pust, palt,
                m["o1"], m["ox"], m["o2"], m["oust"], m["oalt"], kasa
            )

            durum = "OYNA" if karar else "PAS"
            karar_metni = (
                f"✅ {karar['secim']} @{karar['oran']:.2f} (Adil: {karar['adil']:.2f} | +%{karar['value']:.1f} | {karar['bahis_tl']:.0f}₺)"
                if karar else "PAS"
            )
            satir = {
                "Durum": durum,
                "Lig": ayar["ad"],
                "Tarih": tarih.strftime("%Y-%m-%d"),
                "Maç": f"{ev} - {dep}",
                "Dinlenme": f"{int(d_ev)}g vs {int(d_dep)}g",
                "xG": f"{exg:.2f}-{dxg:.2f}",
                "1/X/2 %": f"{p1*100:.0f}/{px*100:.0f}/{p2*100:.0f}",
                "2.5 Ü/A %": f"{pust*100:.0f}/{palt*100:.0f}",
                "Sistem Kararı": karar_metni,
                "Bahis (₺)": round(karar["bahis_tl"], 0) if karar else 0.0,
            }
            satirlar.append(satir)
            if karar:
                value_firsatlari.append(satir)

        df_sonuc = pd.DataFrame(satirlar)
        c1, c2, c3 = st.columns(3)
        c1.metric("Taranan Maç", len(df_sonuc))
        c2.metric("Value Fırsat (OYNA)", len(value_firsatlari))
        c3.metric("Toplam Önerilen Bahis", f"{df_sonuc['Bahis (₺)'].sum():.0f} ₺")

        sadece_oyna = st.checkbox("Sadece 'OYNA' fırsatlarını göster", value=False)
        gosterilecek = df_sonuc[df_sonuc["Durum"] == "OYNA"] if sadece_oyna else df_sonuc
        st.dataframe(
            gosterilecek.drop(columns=["Durum", "Bahis (₺)"]),
            use_container_width=True,
            hide_index=True,
        )

# ----------------------------------------------------------
# SEKME 2: MANUEL İDDAA HESAPLAYICI
# ----------------------------------------------------------
with sekme2:
    st.subheader("İddaa / Büro Oranı Anlık Value Kontrolü")
    secili_kod = st.selectbox(
        "Lig Seçin",
        options=list(ONAYLI_PORTFOY.keys()),
        format_func=lambda k: f"{ONAYLI_PORTFOY[k]['ad']} ({k}) — Aktif: {', '.join(ONAYLI_PORTFOY[k]['aktif'])}",
    )

    df_secili = lig_verileri[secili_kod]
    son_sezon = df_secili["Sezon"].max()
    aktif_takimlar = sorted(
        set(df_secili[df_secili["Sezon"] == son_sezon]["HomeTeam"]).union(
            set(df_secili[df_secili["Sezon"] == son_sezon]["AwayTeam"])
        )
    )

    col_ev, col_dep, col_tar = st.columns([2, 2, 1.5])
    ev_sec = col_ev.selectbox("Ev Sahibi", aktif_takimlar, index=0)
    dep_sec = col_dep.selectbox("Deplasman", aktif_takimlar, index=min(1, len(aktif_takimlar) - 1))
    mac_tarihi = col_tar.date_input("Maç Tarihi", value=pd.Timestamp.today().date())

    st.markdown("**Güncel İddaa / Büro Oranları**")
    o_c1, o_c2, o_c3, o_c4, o_c5 = st.columns(5)
    o1_in = o_c1.number_input("MS 1", min_value=1.01, value=1.85, step=0.05)
    ox_in = o_c2.number_input("MS X", min_value=1.01, value=3.40, step=0.05)
    o2_in = o_c3.number_input("MS 2", min_value=1.01, value=3.80, step=0.05)
    oust_in = o_c4.number_input("2.5 ÜST", min_value=1.01, value=1.75, step=0.05)
    oalt_in = o_c5.number_input("2.5 ALT", min_value=1.01, value=1.95, step=0.05)

    if st.button("🔍 Maçı Analiz Et", type="primary"):
        if ev_sec == dep_sec:
            st.error("Ev sahibi ve deplasman takımı aynı olamaz.")
        else:
            ayar = ONAYLI_PORTFOY[secili_kod]
            ort_ev, ort_dep, katsayilar = lig_modelleri[secili_kod]
            sm = son_mac_haritasi[secili_kod]
            t_ts = pd.Timestamp(mac_tarihi)
            d_ev = float(np.clip((t_ts - sm[ev_sec]).days, 3, 14)) if ev_sec in sm else 7.0
            d_dep = float(np.clip((t_ts - sm[dep_sec]).days, 3, 14)) if dep_sec in sm else 7.0

            exg, dxg, p1, px, p2, pust, palt = mac_tahmin_et(
                ort_ev, ort_dep, katsayilar, ev_sec, dep_sec, ayar,
                o1_in, ox_in, o2_in, oust_in, oalt_in, d_ev, d_dep
            )
            karar = karar_uret(
                ayar, p1, px, p2, pust, palt,
                o1_in, ox_in, o2_in, oust_in, oalt_in, kasa
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Beklenen Gol (xG)", f"{exg:.2f} - {dxg:.2f}")
            m2.metric("Dinlenme", f"{int(d_ev)}g vs {int(d_dep)}g")
            m3.metric("MS 1 / X / 2", f"%{p1*100:.0f} / %{px*100:.0f} / %{p2*100:.0f}")
            m4.metric("2.5 ÜST / ALT", f"%{pust*100:.0f} / %{palt*100:.0f}")

            if karar:
                st.success(
                    f"**OYNA:** {karar['secim']} @{karar['oran']:.2f} | "
                    f"Adil Oran: {karar['adil']:.2f} | Value: +%{karar['value']:.1f} | "
                    f"Önerilen Bahis (Çeyrek Kelly): **{karar['bahis_tl']:.0f} ₺**"
                )
            else:
                st.warning("**PAS:** Onaylı piyasalarda yeterli Value (+%4/+%5) veya uygun oran aralığı yok.")

# ----------------------------------------------------------
# SEKME 3: LİG GÜÇ ENDEKSİ (POWER RANKINGS)
# ----------------------------------------------------------
with sekme3:
    st.subheader("Aktif Sezon Takım Güç Endeksi")
    guc_kod = st.selectbox(
        "Lig",
        options=list(ONAYLI_PORTFOY.keys()),
        format_func=lambda k: ONAYLI_PORTFOY[k]["ad"],
        key="guc_lig",
    )
    df_g = lig_verileri[guc_kod]
    son_sez = df_g["Sezon"].max()
    aktif_t = sorted(
        set(df_g[df_g["Sezon"] == son_sez]["HomeTeam"]).union(
            set(df_g[df_g["Sezon"] == son_sez]["AwayTeam"])
        )
    )
    _, _, kats = lig_modelleri[guc_kod]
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
