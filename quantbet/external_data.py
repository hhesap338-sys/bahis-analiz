"""Ücretsiz dış spor veri kaynakları: ClubElo, Understat (gerçek NPxG) ve API-Football (sakatlık/ilk 11)."""

from __future__ import annotations

import codecs
from concurrent.futures import ThreadPoolExecutor
import datetime
import io
import json
import logging
import re
from typing import Any

import numpy as np
import pandas as pd
import requests

from quantbet.config import LIG_KALITE_CARPANI, isim_normalize_et, takim_eslestir
from quantbet.data_loader import http_oturumu_olustur

logger = logging.getLogger(__name__)

# ClubElo ülke kodundan yerel lig koduna eşleme (Level == 1)
CLUBELO_ULKE_LIG: dict[str, str] = {
    "ENG": "E0",
    "ESP": "SP1",
    "GER": "D1",
    "ITA": "I1",
    "FRA": "F1",
    "POR": "P1",
    "NED": "N1",
    "BEL": "B1",
    "TUR": "T1",
    "SCO": "SC0",
    "GRE": "G1",
}

# Understat destekli Top-5 Avrupa ligleri
UNDERSTAT_LIGLER: dict[str, str] = {
    "E0": "EPL",
    "D1": "Bundesliga",
    "I1": "Serie_A",
    "SP1": "La_liga",
    "F1": "Ligue_1",
}

# API-Football v3 lig ID'leri
API_FOOTBALL_LIG_ID: dict[str, int] = {
    "T1": 203,
    "E0": 39,
    "D1": 78,
    "I1": 135,
    "UCL": 2,
    "UEL": 3,
    "UECL": 848,
}

# ClubElo <-> Football-Data sık görülen kısa ad eşlemeleri
CLUBELO_ESLEME: dict[str, str] = {
    "Man City": "Man City",
    "Man United": "Man United",
    "Nott'm Forest": "Forest",
    "Ein Frankfurt": "Frankfurt",
    "M'gladbach": "Gladbach",
    "Paris SG": "Paris SG",
    "Ath Madrid": "Atletico",
    "Ath Bilbao": "Bilbao",
    "Sp Lisbon": "Sporting",
    "Sp Braga": "Braga",
    "Buyuksehyr": "Basaksehir",
    "St. Gilloise": "Union SG",
}


# ==========================================================
# 1. CLUBELO CANLI AVRUPA GÜÇ ENDEKSİ (ÜCRETSİZ, ANAHTARSIZ)
# ==========================================================
def clubelo_csv_ayristir(csv_metin: str) -> tuple[dict[str, float], dict[str, float]]:
    """
    ClubElo CSV metninden (1) takım -> Elo haritası ve
    (2) lig kodu -> dinamik kalite çarpanı sözlüğü üretir.
    """
    if not csv_metin or "Elo" not in csv_metin:
        return {}, dict(LIG_KALITE_CARPANI)

    try:
        df = pd.read_csv(io.StringIO(csv_metin))
    except (pd.errors.ParserError, ValueError):
        return {}, dict(LIG_KALITE_CARPANI)

    if not {"Club", "Country", "Level", "Elo"}.issubset(df.columns):
        return {}, dict(LIG_KALITE_CARPANI)

    df["Elo"] = pd.to_numeric(df["Elo"], errors="coerce")
    df["Level"] = pd.to_numeric(df["Level"], errors="coerce")
    df = df.dropna(subset=["Club", "Elo"])

    elo_harita: dict[str, float] = {}
    for row in df.itertuples():
        kulup = str(row.Club).strip()
        if kulup:
            elo_harita[kulup] = float(row.Elo)

    # Ülke 1. lig ortalama Elo'sundan dinamik kalite çarpanı üret (Fransa/Ligue 1 ~ 1.00 referans)
    dinamik_kalite = dict(LIG_KALITE_CARPANI)
    l1 = df[df["Level"] == 1]
    lig_ort_elo: dict[str, float] = {}
    for ulke, lig_kod in CLUBELO_ULKE_LIG.items():
        alt = l1[l1["Country"] == ulke]["Elo"]
        if len(alt) >= 6:
            lig_ort_elo[lig_kod] = float(alt.mean())

    if lig_ort_elo:
        ref_elo = lig_ort_elo.get("F1", float(np.median(list(lig_ort_elo.values()))))
        for lig_kod, ort in lig_ort_elo.items():
            # Her 250 Elo farkı yaklaşık %12 kalite çarpanı farkına karşılık gelir
            carpan = float(np.clip(1.0 + (ort - ref_elo) / 2100.0, 0.78, 1.22))
            dinamik_kalite[lig_kod] = round(carpan, 3)

    return elo_harita, dinamik_kalite


def clubelo_verisi_cek(
    referans_tarih: datetime.date | None = None,
    timeout: int = 8,
) -> tuple[dict[str, float], dict[str, float], bool]:
    """ClubElo API'sinden güncel Avrupa kulüp Elo puanlarını çeker."""
    tarih = (referans_tarih or datetime.date.today()).isoformat()
    aday_urller = [
        f"http://api.clubelo.com/{tarih}",
        f"https://api.clubelo.com/{tarih}",
    ]
    with http_oturumu_olustur(toplam_deneme=1) as session:
        for url in aday_urller:
            try:
                r = session.get(url, timeout=timeout)
                if r.status_code == 200 and r.text and "Elo" in r.text[:120]:
                    elo_harita, dinamik_kalite = clubelo_csv_ayristir(r.text)
                    if elo_harita:
                        return elo_harita, dinamik_kalite, True
            except requests.RequestException as exc:
                logger.info("ClubElo (%s) erişilemedi: %s", url, exc)

    return {}, dict(LIG_KALITE_CARPANI), False


def clubelo_takim_bul(takim_adi: str, clubelo_harita: dict[str, float]) -> float | None:
    """Yerel takım adını ClubElo haritasında güvenli şekilde eşleştirip Elo puanını döndürür."""
    if not clubelo_harita or not takim_adi:
        return None
    if takim_adi in clubelo_harita:
        return clubelo_harita[takim_adi]
    if takim_adi in CLUBELO_ESLEME and CLUBELO_ESLEME[takim_adi] in clubelo_harita:
        return clubelo_harita[CLUBELO_ESLEME[takim_adi]]

    eslesen, ok = takim_eslestir(takim_adi, set(clubelo_harita.keys()))
    if ok and eslesen in clubelo_harita:
        return clubelo_harita[eslesen]
    return None


def elo_mac_olasilik(ev_elo: float, dep_elo: float, ev_avantaj: float = 65.0) -> tuple[float, float, float]:
    """ClubElo puan farkından 1-X-2 olasılık dağılımı üretir (UEFA çapraz-lig için yüksek doğruluk)."""
    fark = (ev_elo - dep_elo) + ev_avantaj
    p_ev_beklenen = 1.0 / (1.0 + 10.0 ** (-fark / 400.0))
    px = float(np.clip(0.28 * np.exp(-((fark / 260.0) ** 2)), 0.13, 0.33))
    p1 = (1.0 - px) * p_ev_beklenen
    p2 = (1.0 - px) * (1.0 - p_ev_beklenen)
    toplam = p1 + px + p2
    return float(p1 / toplam), float(px / toplam), float(p2 / toplam)


# ==========================================================
# 2. UNDERSTAT GERÇEK NPxG VERİSİ (ÜCRETSİZ, TOP 5 LİG)
# ==========================================================
def understat_teams_json_ayristir(html_veya_json: str) -> dict[str, dict[str, float]]:
    """
    Understat sayfa HTML'indeki `teamsData = JSON.parse('...')` bloğundan veya
    doğrudan JSON çıktısından takım bazlı üstel ağırlıklı gerçek NPxG metrikleri üretir.
    """
    if not html_veya_json:
        return {}

    teams_raw: dict[str, Any] | None = None
    temiz = html_veya_json.strip()

    # Önce doğrudan JSON (getLeagueData yanıtı) kontrolü
    if temiz.startswith("{"):
        try:
            parsed = json.loads(temiz)
            if isinstance(parsed, dict):
                teams_raw = parsed.get("teams", parsed)
        except json.JSONDecodeError:
            teams_raw = None

    # HTML içindeki `var teamsData = JSON.parse('...')` bloğunu ayıkla
    if teams_raw is None:
        m = re.search(
            r"teamsData\s*=\s*JSON\.parse\(\s*['\"](.*?)['\"]\s*\)",
            html_veya_json,
            flags=re.DOTALL,
        )
        if not m:
            return {}
        try:
            cozulmus = codecs.decode(m.group(1), "unicode_escape")
            teams_raw = json.loads(cozulmus)
        except (ValueError, json.JSONDecodeError):
            return {}

    if not isinstance(teams_raw, dict):
        return {}

    sonuc: dict[str, dict[str, float]] = {}
    for _, t_obj in teams_raw.items():
        if not isinstance(t_obj, dict):
            continue
        baslik = str(t_obj.get("title", "")).strip()
        gecmis = t_obj.get("history", [])
        if not baslik or not isinstance(gecmis, list) or not gecmis:
            continue

        n = len(gecmis)
        # Son maçlara daha yüksek ağırlık (son 12 maç ağırlıklı)
        agirliklar = np.exp(-0.08 * np.arange(n - 1, -1, -1, dtype=float))
        npxg_att = np.array([float(m.get("npxG", m.get("xG", 0.0))) for m in gecmis], dtype=float)
        npxg_con = np.array([float(m.get("npxGA", m.get("xGA", 0.0))) for m in gecmis], dtype=float)
        gol_att = np.array([float(m.get("scored", 0.0)) for m in gecmis], dtype=float)
        gol_con = np.array([float(m.get("missed", 0.0)) for m in gecmis], dtype=float)
        h_a = [str(m.get("h_a", "")) for m in gecmis]

        w_sum = max(float(np.sum(agirliklar)), 1e-9)
        ev_mask = np.array([x == "h" for x in h_a], dtype=bool)
        dep_mask = np.array([x == "a" for x in h_a], dtype=bool)

        ort_att = float(np.sum(npxg_att * agirliklar) / w_sum)
        ort_con = float(np.sum(npxg_con * agirliklar) / w_sum)

        ev_att = float(np.sum(npxg_att[ev_mask] * agirliklar[ev_mask]) / np.sum(agirliklar[ev_mask])) if np.any(ev_mask) else ort_att
        ev_con = float(np.sum(npxg_con[ev_mask] * agirliklar[ev_mask]) / np.sum(agirliklar[ev_mask])) if np.any(ev_mask) else ort_con
        dep_att = float(np.sum(npxg_att[dep_mask] * agirliklar[dep_mask]) / np.sum(agirliklar[dep_mask])) if np.any(dep_mask) else ort_att
        dep_con = float(np.sum(npxg_con[dep_mask] * agirliklar[dep_mask]) / np.sum(agirliklar[dep_mask])) if np.any(dep_mask) else ort_con

        # Şans / regresyon göstergesi: Pozitif -> beklenenden çok gol atmış (düşüş riski)
        son10_gol_fark = float(np.sum(gol_att[-10:] - npxg_att[-10:]))
        son10_sav_fark = float(np.sum(npxg_con[-10:] - gol_con[-10:]))

        sonuc[baslik] = {
            "ev_npxg_att": round(ev_att, 3),
            "ev_npxg_con": round(ev_con, 3),
            "dep_npxg_att": round(dep_att, 3),
            "dep_npxg_con": round(dep_con, 3),
            "ort_npxg_att": round(ort_att, 3),
            "ort_npxg_con": round(ort_con, 3),
            "sans_hucum_10": round(son10_gol_fark, 2),
            "sans_savunma_10": round(son10_sav_fark, 2),
            "mac_sayisi": float(n),
        }
    return sonuc


def _understat_tek_lig_cek(
    lig_kodu: str,
    sezon_yili: int | None = None,
    timeout: int = 10,
) -> tuple[str, dict[str, dict[str, float]]]:
    if lig_kodu not in UNDERSTAT_LIGLER:
        return lig_kodu, {}

    bugun = datetime.date.today()
    yil = sezon_yili if sezon_yili is not None else (bugun.year if bugun.month >= 8 else bugun.year - 1)
    u_lig = UNDERSTAT_LIGLER[lig_kodu]

    urller = [
        f"https://understat.com/league/{u_lig}/{yil}",
        f"https://understat.com/league/{u_lig}/{yil - 1}",
    ]
    with http_oturumu_olustur(toplam_deneme=1) as session:
        session.headers.update({"X-Requested-With": "XMLHttpRequest"})
        for url in urller:
            try:
                r = session.get(url, timeout=timeout)
                if r.status_code == 200 and r.text:
                    veri = understat_teams_json_ayristir(r.text)
                    if veri:
                        return lig_kodu, veri
            except requests.RequestException as exc:
                logger.info("Understat (%s) erişilemedi: %s", url, exc)
    return lig_kodu, {}


def understat_tum_ligler_cek(
    lig_takimlari_haritasi: dict[str, set[str]],
    max_workers: int = 5,
) -> dict[str, dict[str, dict[str, float]]]:
    """
    Top-5 Avrupa ligi için Understat gerçek NPxG verisini paralel çeker
    ve takım isimlerini yerel veritabanı adlarıyla eşleştirir.
    """
    sonuclar: dict[str, dict[str, dict[str, float]]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        ham_liste = list(ex.map(_understat_tek_lig_cek, list(UNDERSTAT_LIGLER.keys())))

    for lig_kod, ham_dict in ham_liste:
        if not ham_dict:
            continue
        havuz = lig_takimlari_haritasi.get(lig_kod, set())
        eslesmis: dict[str, dict[str, float]] = {}
        for u_ad, metrik in ham_dict.items():
            yerel_ad, ok = takim_eslestir(u_ad, havuz) if havuz else (u_ad, True)
            hedef = yerel_ad if ok else u_ad
            eslesmis[hedef] = metrik
        sonuclar[lig_kod] = eslesmis
    return sonuclar


# ==========================================================
# 3. API-FOOTBALL ÜCRETSİZ KATMAN (SAKATLIK / CEZALI — 100 İSTEK/GÜN)
# ==========================================================
def sakatlik_etkisi_hesapla(sakat_sayisi: int) -> tuple[float, float]:
    """
    Eksik oyuncu sayısına göre sınırlı xG düzeltme çarpanı (hücum çarpanı, savunma zaaf çarpanı) döndürür.
    Gürültüyü önlemek için maksimum etki ±%8 ile sınırlandırılmıştır.
    """
    etkili = max(0, int(sakat_sayisi) - 1)  # 1 eksik normal kabul edilir
    hucum_carpan = max(0.92, 1.0 - 0.018 * etkili)
    savunma_carpan = min(1.08, 1.0 + 0.016 * etkili)
    return float(hucum_carpan), float(savunma_carpan)


def api_football_sakatlik_cek(
    api_key: str,
    org_kodlari: list[str],
    lig_takimlari_haritasi: dict[str, set[str]],
    avrupa_havuzu: set[str],
    hedef_tarih: datetime.date | None = None,
    timeout: int = 10,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """
    API-Football v3 (ücretsiz 100 istek/gün) üzerinden güncel sakat ve cezalı listesini çeker.
    Her takım için eksik sayısı ve oyuncu adlarını döndürür.
    """
    if not api_key or not api_key.strip():
        return {}, []

    tarih_str = (hedef_tarih or datetime.date.today()).isoformat()
    sakatlik_haritasi: dict[str, dict[str, Any]] = {}
    hatalar: list[str] = []

    with http_oturumu_olustur(toplam_deneme=1) as session:
        session.headers.update({"x-apisports-key": api_key.strip()})
        for kod in org_kodlari:
            lig_id = API_FOOTBALL_LIG_ID.get(kod)
            if lig_id is None:
                continue
            bugun = hedef_tarih or datetime.date.today()
            sezon = bugun.year if bugun.month >= 7 else bugun.year - 1
            url = "https://v3.football.api-sports.io/injuries"
            params = {"league": lig_id, "season": sezon, "date": tarih_str}
            try:
                r = session.get(url, params=params, timeout=timeout)
                if r.status_code != 200:
                    hatalar.append(f"API-Football ({kod}): HTTP {r.status_code}")
                    continue
                veri = r.json()
                havuz = avrupa_havuzu if kod in {"UCL", "UEL", "UECL"} else lig_takimlari_haritasi.get(kod, set())
                for item in veri.get("response", []):
                    takim_raw = str(item.get("team", {}).get("name", "")).strip()
                    oyuncu = str(item.get("player", {}).get("name", "")).strip()
                    sebep = str(item.get("player", {}).get("reason", "Sakat/Cezalı")).strip()
                    if not takim_raw or not oyuncu:
                        continue
                    yerel_ad, ok = takim_eslestir(takim_raw, havuz) if havuz else (takim_raw, True)
                    anahtar = yerel_ad if ok else isim_normalize_et(takim_raw)
                    kayit = sakatlik_haritasi.setdefault(anahtar, {"oyuncular": [], "sayisi": 0})
                    etiket = f"{oyuncu} ({sebep})"
                    if etiket not in kayit["oyuncular"]:
                        kayit["oyuncular"].append(etiket)
                        kayit["sayisi"] = len(kayit["oyuncular"])
            except (requests.RequestException, ValueError, KeyError) as exc:
                hatalar.append(f"API-Football ({kod}): {exc}")

    return sakatlik_haritasi, hatalar
