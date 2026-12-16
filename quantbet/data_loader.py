"""Dayanıklı HTTP istemcisi, Football-Data ve The Odds API veri yükleyicileri."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import logging
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from quantbet.config import HEADERS, dinamik_sezonlar, takim_eslestir

logger = logging.getLogger(__name__)

GEREKLI_SUTUNLAR: list[str] = [
    "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HTHG", "HTAG",
    "Referee", "HS", "AS", "HST", "AST", "HF", "AF", "HC", "AC", "HY", "AY", "HR", "AR",
    "B365H", "B365D", "B365A", "AvgH", "AvgD", "AvgA",
    "PSH", "PSD", "PSA",
    "B365>2.5", "B365<2.5", "Avg>2.5", "Avg<2.5", "P>2.5", "P<2.5",
    "AHh", "PAHH", "PAHA", "AvgAHH", "AvgAHA", "B365AHH", "B365AHA",
]


def http_oturumu_olustur(toplam_deneme: int = 3, backoff: float = 0.5) -> requests.Session:
    """Retry ve connection-pooling destekli requests.Session üretir."""
    session = requests.Session()
    session.headers.update(HEADERS)
    retry = Retry(
        total=toplam_deneme,
        connect=toplam_deneme,
        read=toplam_deneme,
        backoff_factor=backoff,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def tek_lig_indir(
    lig_kodu: str,
    sezonlar: list[str] | None = None,
    timeout: int = 12,
) -> tuple[str, pd.DataFrame, dict[str, pd.Timestamp], dict[str, list[str]]]:
    """Tek bir lig için son sezonların CSV dosyalarını indirir, birleştirir ve form/tarih haritası üretir."""
    sezon_listesi = sezonlar or dinamik_sezonlar(4)
    veri_listesi: list[pd.DataFrame] = []

    with http_oturumu_olustur() as session:
        for sezon in sezon_listesi:
            url = f"https://www.football-data.co.uk/mmz4281/{sezon}/{lig_kodu}.csv"
            try:
                r = session.get(url, timeout=timeout)
                if r.status_code == 200 and r.content:
                    df_raw = pd.read_csv(io.BytesIO(r.content), encoding="utf-8-sig")
                    df_raw.columns = df_raw.columns.str.strip()
                    mevcut = [c for c in GEREKLI_SUTUNLAR if c in df_raw.columns]
                    df_temp = df_raw[mevcut].copy()
                    for col in GEREKLI_SUTUNLAR:
                        if col not in df_temp.columns:
                            df_temp[col] = np.nan
                    df_temp["Sezon"] = sezon
                    df_temp = df_temp.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
                    if not df_temp.empty:
                        veri_listesi.append(df_temp)
                elif r.status_code != 404:
                    logger.warning("%s (%s) HTTP %s döndü.", lig_kodu, sezon, r.status_code)
            except (requests.RequestException, pd.errors.ParserError, ValueError) as exc:
                logger.warning("%s (%s) indirilirken hata: %s", lig_kodu, sezon, exc)

    if not veri_listesi:
        return lig_kodu, pd.DataFrame(), {}, {}

    df = pd.concat(veri_listesi, ignore_index=True).copy()
    df["HomeTeam"] = df["HomeTeam"].astype(str).str.strip()
    df["AwayTeam"] = df["AwayTeam"].astype(str).str.strip()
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
        "SharpAHh": df["AHh"],
        "SharpAHH": df["PAHH"].fillna(df["AvgAHH"]).fillna(df["B365AHH"]),
        "SharpAHA": df["PAHA"].fillna(df["AvgAHA"]).fillna(df["B365AHA"]),
    })
    df = pd.concat([df, oran_df], axis=1)

    son_mac: dict[str, pd.Timestamp] = {}
    form_kayit: dict[str, list[str]] = {}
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


def tum_avrupa_verilerini_indir(
    lig_kodlari: list[str],
    max_workers: int = 8,
) -> tuple[
    dict[str, pd.DataFrame],
    dict[str, dict[str, pd.Timestamp]],
    dict[str, dict[str, list[str]]],
    list[str],
]:
    """Tüm Avrupa liglerini paralel indirir; indirilemeyen ligleri ayrı raporlar."""
    lig_verileri: dict[str, pd.DataFrame] = {}
    son_mac_haritasi: dict[str, dict[str, pd.Timestamp]] = {}
    son5_form_haritasi: dict[str, dict[str, list[str]]] = {}
    eksik_ligler: list[str] = []

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        sonuclar = list(ex.map(tek_lig_indir, lig_kodlari))

    for kod, df_l, sm, sf in sonuclar:
        if not df_l.empty:
            lig_verileri[kod] = df_l
            son_mac_haritasi[kod] = sm
            son5_form_haritasi[kod] = sf
        else:
            eksik_ligler.append(kod)
    return lig_verileri, son_mac_haritasi, son5_form_haritasi, eksik_ligler


def _oran_al(df_src: pd.DataFrame, idx: Any, birincil: str, yedek: str) -> Any:
    val = df_src.at[idx, birincil] if birincil in df_src.columns else np.nan
    if pd.isna(val) and yedek in df_src.columns:
        val = df_src.at[idx, yedek]
    return val


def fikstur_cek_football_data(onayli_lig_kodlari: set[str] | list[str]) -> tuple[list[dict[str, Any]], str | None]:
    """Football-Data.co.uk üzerinden güncel fikstür ve oranları çeker."""
    maclar: list[dict[str, Any]] = []
    hata: str | None = None
    izinli = set(onayli_lig_kodlari)

    try:
        with http_oturumu_olustur() as session:
            r = session.get("https://www.football-data.co.uk/fixtures.csv", timeout=15)
        if r.status_code == 200 and r.content:
            df_fix = pd.read_csv(io.BytesIO(r.content), encoding="utf-8-sig")
            df_fix.columns = df_fix.columns.str.strip()
            if "Div" in df_fix.columns:
                df_fix = df_fix[df_fix["Div"].isin(izinli)].copy()
                for idx, row in df_fix.iterrows():
                    o1 = _oran_al(df_fix, idx, "AvgH", "B365H")
                    ox = _oran_al(df_fix, idx, "AvgD", "B365D")
                    o2 = _oran_al(df_fix, idx, "AvgA", "B365A")
                    s1 = _oran_al(df_fix, idx, "PSH", "AvgH")
                    sx = _oran_al(df_fix, idx, "PSD", "AvgD")
                    s2 = _oran_al(df_fix, idx, "PSA", "AvgA")
                    oust = _oran_al(df_fix, idx, "Avg>2.5", "B365>2.5")
                    oalt = _oran_al(df_fix, idx, "Avg<2.5", "B365<2.5")
                    sust = _oran_al(df_fix, idx, "P>2.5", "Avg>2.5")
                    salt = _oran_al(df_fix, idx, "P<2.5", "Avg<2.5")
                    if not pd.isna(o1) and not pd.isna(ox) and not pd.isna(o2):
                        maclar.append({
                            "org": row["Div"],
                            "tarih": pd.to_datetime(row["Date"], dayfirst=True, errors="coerce"),
                            "ev": str(row["HomeTeam"]).strip(),
                            "dep": str(row["AwayTeam"]).strip(),
                            "ev_eslesti": True,
                            "dep_eslesti": True,
                            "o1": float(o1),
                            "ox": float(ox),
                            "o2": float(o2),
                            "sharp_o1": float(s1) if not pd.isna(s1) else float(o1),
                            "sharp_ox": float(sx) if not pd.isna(sx) else float(ox),
                            "sharp_o2": float(s2) if not pd.isna(s2) else float(o2),
                            "sharp_kaynak": (
                                "Pinnacle"
                                if ("PSH" in df_fix.columns and not pd.isna(df_fix.at[idx, "PSH"]))
                                else "Ortalama"
                            ),
                            "oust": float(oust) if not pd.isna(oust) else np.nan,
                            "oalt": float(oalt) if not pd.isna(oalt) else np.nan,
                            "sharp_oust": float(sust) if not pd.isna(sust) else (float(oust) if not pd.isna(oust) else np.nan),
                            "sharp_oalt": float(salt) if not pd.isna(salt) else (float(oalt) if not pd.isna(oalt) else np.nan),
                            "belirsizlik": 0.0,
                            "buro_sayisi": 1,
                        })
        else:
            hata = f"HTTP {r.status_code}"
    except (requests.RequestException, pd.errors.ParserError, ValueError) as exc:
        hata = str(exc)
        logger.warning("Football-Data fikstür hatası: %s", exc)
    return maclar, hata


def fikstur_cek_odds_api(
    api_key: str,
    secili_orglar: list[str],
    tum_organizasyonlar: dict[str, dict[str, Any]],
    lig_takimlari_haritasi: dict[str, set[str]],
    avrupa_havuzu: set[str],
) -> tuple[list[dict[str, Any]], list[str], str | None]:
    """The Odds API üzerinden canlı oranları, Pinnacle çıpasını ve büro belirsizliğini çeker."""
    maclar: list[dict[str, Any]] = []
    hatalar: list[str] = []
    kalan_kota: str | None = None

    with http_oturumu_olustur(toplam_deneme=2) as session:
        for kod in secili_orglar:
            if kod not in tum_organizasyonlar:
                continue
            ayar = tum_organizasyonlar[kod]
            sport_key = ayar["odds_api_key"]
            url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds"
            params = {
                "apiKey": api_key,
                "regions": "eu",
                "markets": "h2h,totals",
                "oddsFormat": "decimal",
            }
            try:
                r = session.get(url, params=params, timeout=12)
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

                    h_oranlar: list[float] = []
                    d_oranlar: list[float] = []
                    a_oranlar: list[float] = []
                    ust_oranlar: list[float] = []
                    alt_oranlar: list[float] = []
                    buro_p1_list: list[float] = []
                    buro_px_list: list[float] = []
                    buro_p2_list: list[float] = []
                    sharp_ms: tuple[float, float, float] | None = None
                    sharp_ms_marj = 99.0
                    sharp_ms_ad = "Ortalama"
                    sharp_au: tuple[float, float] | None = None
                    sharp_au_marj = 99.0

                    for bm in event.get("bookmakers", []):
                        bm_key = str(bm.get("key", "")).lower()
                        bm_title = bm.get("title", bm_key)
                        for mkt in bm.get("markets", []):
                            if mkt.get("key") == "h2h":
                                b_h = b_d = b_a = None
                                for out in mkt.get("outcomes", []):
                                    name = out.get("name")
                                    price = out.get("price")
                                    if name == ev_raw:
                                        b_h = price
                                        if price and price > 1.0:
                                            h_oranlar.append(float(price))
                                    elif name == dep_raw:
                                        b_a = price
                                        if price and price > 1.0:
                                            a_oranlar.append(float(price))
                                    elif name == "Draw":
                                        b_d = price
                                        if price and price > 1.0:
                                            d_oranlar.append(float(price))
                                if b_h and b_d and b_a and b_h > 1.0 and b_d > 1.0 and b_a > 1.0:
                                    marj = (1.0 / b_h) + (1.0 / b_d) + (1.0 / b_a)
                                    buro_p1_list.append((1.0 / b_h) / marj)
                                    buro_px_list.append((1.0 / b_d) / marj)
                                    buro_p2_list.append((1.0 / b_a) / marj)
                                    if bm_key == "pinnacle":
                                        sharp_ms = (float(b_h), float(b_d), float(b_a))
                                        sharp_ms_marj = 0.0
                                        sharp_ms_ad = "Pinnacle"
                                    elif marj < sharp_ms_marj:
                                        sharp_ms = (float(b_h), float(b_d), float(b_a))
                                        sharp_ms_marj = marj
                                        sharp_ms_ad = bm_title

                            elif mkt.get("key") == "totals":
                                b_u = b_l = None
                                for out in mkt.get("outcomes", []):
                                    if out.get("point") == 2.5:
                                        if out.get("name") == "Over":
                                            b_u = out.get("price")
                                            if b_u and b_u > 1.0:
                                                ust_oranlar.append(float(b_u))
                                        elif out.get("name") == "Under":
                                            b_l = out.get("price")
                                            if b_l and b_l > 1.0:
                                                alt_oranlar.append(float(b_l))
                                if b_u and b_l and b_u > 1.0 and b_l > 1.0:
                                    marj_au = (1.0 / b_u) + (1.0 / b_l)
                                    if bm_key == "pinnacle":
                                        sharp_au = (float(b_u), float(b_l))
                                        sharp_au_marj = 0.0
                                    elif marj_au < sharp_au_marj:
                                        sharp_au = (float(b_u), float(b_l))
                                        sharp_au_marj = marj_au

                    if h_oranlar and d_oranlar and a_oranlar:
                        ev_ad, ev_ok = takim_eslestir(ev_raw, havuz)
                        dep_ad, dep_ok = takim_eslestir(dep_raw, havuz)
                        ort_o1 = float(np.mean(h_oranlar))
                        ort_ox = float(np.mean(d_oranlar))
                        ort_o2 = float(np.mean(a_oranlar))
                        ort_ust = float(np.mean(ust_oranlar)) if ust_oranlar else np.nan
                        ort_alt = float(np.mean(alt_oranlar)) if alt_oranlar else np.nan

                        if len(buro_p1_list) >= 3:
                            belirsizlik = float(np.mean([
                                np.std(buro_p1_list),
                                np.std(buro_px_list),
                                np.std(buro_p2_list),
                            ])) * 100.0
                        else:
                            belirsizlik = 0.0

                        maclar.append({
                            "org": kod,
                            "tarih": tarih,
                            "ev": ev_ad,
                            "dep": dep_ad,
                            "ev_eslesti": ev_ok,
                            "dep_eslesti": dep_ok,
                            "o1": ort_o1,
                            "ox": ort_ox,
                            "o2": ort_o2,
                            "sharp_o1": sharp_ms[0] if sharp_ms else ort_o1,
                            "sharp_ox": sharp_ms[1] if sharp_ms else ort_ox,
                            "sharp_o2": sharp_ms[2] if sharp_ms else ort_o2,
                            "sharp_kaynak": sharp_ms_ad,
                            "oust": ort_ust,
                            "oalt": ort_alt,
                            "sharp_oust": sharp_au[0] if sharp_au else ort_ust,
                            "sharp_oalt": sharp_au[1] if sharp_au else ort_alt,
                            "belirsizlik": round(belirsizlik, 2),
                            "buro_sayisi": len(buro_p1_list),
                        })
            except (requests.RequestException, ValueError, KeyError) as exc:
                hatalar.append(f"{ayar['ad']}: {exc}")
                logger.warning("Odds API hatası (%s): %s", ayar["ad"], exc)

    return maclar, hatalar, kalan_kota
