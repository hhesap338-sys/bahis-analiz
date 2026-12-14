"""Sabitler, dinamik sezon hesaplama, parametre yükleme ve takım eşleştirme."""

from __future__ import annotations

import datetime
import difflib
import json
import logging
import os
import re
import unicodedata
from typing import Any

logger = logging.getLogger(__name__)

HEADERS: dict[str, str] = {"User-Agent": "Mozilla/5.0 (compatible; QuantBetPro/2.0)"}
PARAMS_FILE: str = "model_params.json"
ONAYLI_LIG_KODLARI: list[str] = ["T1", "E0", "D1", "I1"]

LIG_META: dict[str, dict[str, str]] = {
    "T1": {"ad": "Süper Lig", "ikon": "🇹🇷", "odds_api_key": "soccer_turkey_super_league", "tip": "lig"},
    "E0": {"ad": "Premier Lig", "ikon": "🏴󠁧󠁢󠁥󠁮󠁧󠁿", "odds_api_key": "soccer_epl", "tip": "lig"},
    "D1": {"ad": "Bundesliga", "ikon": "🇩🇪", "odds_api_key": "soccer_germany_bundesliga", "tip": "lig"},
    "I1": {"ad": "Serie A", "ikon": "🇮🇹", "odds_api_key": "soccer_italy_serie_a", "tip": "lig"},
}

UEFA_KUPALARI: dict[str, dict[str, Any]] = {
    "UCL": {
        "ad": "Şampiyonlar Ligi",
        "ikon": "🏆",
        "piyasa_payi": 0.60,
        "rho": -0.08,
        "pi_payi": 0.16,
        "sicaklik": 1.00,
        "aktif": ["MS", "AU"],
        "odds_api_key": "soccer_uefa_champs_league",
        "tip": "uefa",
    },
    "UEL": {
        "ad": "Avrupa Ligi",
        "ikon": "🟠",
        "piyasa_payi": 0.58,
        "rho": -0.08,
        "pi_payi": 0.16,
        "sicaklik": 1.00,
        "aktif": ["MS", "AU"],
        "odds_api_key": "soccer_uefa_europa_league",
        "tip": "uefa",
    },
    "UECL": {
        "ad": "Konferans Ligi",
        "ikon": "🟢",
        "piyasa_payi": 0.58,
        "rho": -0.08,
        "pi_payi": 0.16,
        "sicaklik": 1.00,
        "aktif": ["MS", "AU"],
        "odds_api_key": "soccer_uefa_europa_conference_league",
        "tip": "uefa",
    },
}

UEFA_REFERANS_LIGLERI: dict[str, str] = {
    "SP1": "La Liga",
    "F1": "Ligue 1",
    "N1": "Eredivisie",
    "P1": "Liga Portugal",
    "B1": "Belçika Pro Lig",
    "SC0": "İskoçya Prem.",
    "G1": "Yunanistan Süper Lig",
}

LIG_KALITE_CARPANI: dict[str, float] = {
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

VARSAYILAN_MODEL_PARAMS: dict[str, Any] = {
    "son_guncelleme": "Varsayılan",
    "egitim_notu": "Hibrit Motor (Pi-Rating + Winsorization + Game-State + Temperature Scaling)",
    "ligler": {
        "T1": {
            "decay_gun": 0.0038,
            "xg_payi": 0.55,
            "piyasa_payi": 0.42,
            "rho": -0.07,
            "prior_mac": 7.0,
            "pi_payi": 0.18,
            "sicaklik": 1.00,
            "aktif": ["MS", "AU"],
        },
        "E0": {
            "decay_gun": 0.0035,
            "xg_payi": 0.55,
            "piyasa_payi": 0.55,
            "rho": -0.08,
            "prior_mac": 7.0,
            "pi_payi": 0.18,
            "sicaklik": 1.00,
            "aktif": ["MS", "AU"],
        },
        "D1": {
            "decay_gun": 0.0036,
            "xg_payi": 0.55,
            "piyasa_payi": 0.44,
            "rho": -0.06,
            "prior_mac": 7.0,
            "pi_payi": 0.18,
            "sicaklik": 1.00,
            "aktif": ["MS"],
        },
        "I1": {
            "decay_gun": 0.0034,
            "xg_payi": 0.55,
            "piyasa_payi": 0.55,
            "rho": -0.10,
            "prior_mac": 7.0,
            "pi_payi": 0.18,
            "sicaklik": 1.00,
            "aktif": ["AU"],
        },
    },
    "gecmis": [],
}

TAKIM_ESLEME: dict[str, str] = {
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
    "AC Milan": "Milan",
    "Inter Milan": "Inter",
    "AS Roma": "Roma",
    "SS Lazio": "Lazio",
    "Hellas Verona": "Verona",
    "Atalanta BC": "Atalanta",
    "SSC Napoli": "Napoli",
    "ACF Fiorentina": "Fiorentina",
    "Bologna FC": "Bologna",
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
    "AEK": "AEK",
}

_KULUP_EKLERI = {
    "fc", "sk", "fk", "jk", "sc", "ac", "as", "cf", "sv", "vfb", "vfl",
    "tsg", "fsv", "ssc", "acf", "afc", "rsc", "kaa", "losc", "ogc", "rc",
    "sl", "bc", "ss", "us", "ud", "cd", "sd", "1", "05", "29",
}

_TR_CEVIRI = str.maketrans({
    "ç": "c", "Ç": "c",
    "ğ": "g", "Ğ": "g",
    "ı": "i", "İ": "i",
    "ö": "o", "Ö": "o",
    "ş": "s", "Ş": "s",
    "ü": "u", "Ü": "u",
})


def dinamik_sezonlar(kac_sezon: int = 4, referans_tarih: datetime.date | None = None) -> list[str]:
    """
    Güncel tarihe göre football-data.co.uk sezon kodlarını (örn. '2324', '2425') üretir.
    Avrupa futbol sezonu Temmuz ayında başladığı için 7. ay ve sonrasında yeni sezon eklenir.
    """
    bugun = referans_tarih or datetime.date.today()
    aktif_baslangic_yili = bugun.year if bugun.month >= 7 else bugun.year - 1
    ilk_yil = aktif_baslangic_yili - kac_sezon + 1
    return [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(ilk_yil, aktif_baslangic_yili + 1)]


def ogrenilen_parametreleri_yukle(dosya_yolu: str = PARAMS_FILE) -> dict[str, Any]:
    """model_params.json dosyasını güvenli biçimde yükler, eksik alanları varsayılanla doldurur."""
    varsayilan = json.loads(json.dumps(VARSAYILAN_MODEL_PARAMS))
    if os.path.exists(dosya_yolu):
        try:
            with open(dosya_yolu, "r", encoding="utf-8") as f:
                veri = json.load(f)
            if isinstance(veri, dict) and isinstance(veri.get("ligler"), dict):
                for k, v in varsayilan["ligler"].items():
                    if k in veri["ligler"] and isinstance(veri["ligler"][k], dict):
                        for pk, pv in v.items():
                            veri["ligler"][k].setdefault(pk, pv)
                    else:
                        veri["ligler"][k] = dict(v)
                veri.setdefault("son_guncelleme", varsayilan["son_guncelleme"])
                veri.setdefault("egitim_notu", varsayilan["egitim_notu"])
                veri.setdefault("gecmis", [])
                return veri
        except (OSError, json.JSONDecodeError, TypeError) as exc:
            logger.warning("model_params.json okunamadı (%s), varsayılanlar kullanılıyor.", exc)
    return varsayilan


def organizasyonlari_olustur(
    model_params: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, str]]:
    """Onaylı ligler, tüm organizasyonlar ve tüm veri ligleri sözlüklerini oluşturur."""
    onayli_ligler: dict[str, dict[str, Any]] = {}
    for kod, meta in LIG_META.items():
        lig_ayar = model_params.get("ligler", {}).get(kod, VARSAYILAN_MODEL_PARAMS["ligler"][kod])
        onayli_ligler[kod] = {**meta, **lig_ayar}

    tum_organizasyonlar = {**onayli_ligler, **UEFA_KUPALARI}
    tum_veri_ligleri = {
        **{k: v["ad"] for k, v in onayli_ligler.items()},
        **UEFA_REFERANS_LIGLERI,
    }
    return onayli_ligler, tum_organizasyonlar, tum_veri_ligleri


def isim_normalize_et(isim: str) -> str:
    """Türkçe/aksanlı karakterleri ve yaygın kulüp ön/son eklerini temizler."""
    temiz = str(isim).strip().translate(_TR_CEVIRI)
    temiz = unicodedata.normalize("NFKD", temiz).encode("ascii", "ignore").decode("ascii")
    temiz = re.sub(r"[^a-zA-Z0-9\s]", " ", temiz).lower()
    parcalar = [p for p in temiz.split() if p and p not in _KULUP_EKLERI]
    return " ".join(parcalar) if parcalar else temiz.strip()


_NORMALIZE_ESLEME: dict[str, str] = {
    isim_normalize_et(k): v for k, v in TAKIM_ESLEME.items()
}


def takim_eslestir(api_adi: str, mevcut_takimlar: set[str] | list[str]) -> tuple[str, bool]:
    """
    Dış API'den gelen takım adını yerel veritabanı havuzuyla güvenli şekilde eşleştirir.
    Yanlış pozitifleri önlemek için önce birebir, sonra sözlük, sonra normalize, en son sıkı fuzzy eşleme yapar.
    """
    ham = str(api_adi).strip()
    havuz = set(mevcut_takimlar)
    if not ham or not havuz:
        return ham, False

    if ham in havuz:
        return ham, True

    if ham in TAKIM_ESLEME and TAKIM_ESLEME[ham] in havuz:
        return TAKIM_ESLEME[ham], True

    norm_hedef = isim_normalize_et(ham)
    if norm_hedef in _NORMALIZE_ESLEME and _NORMALIZE_ESLEME[norm_hedef] in havuz:
        return _NORMALIZE_ESLEME[norm_hedef], True

    norm_harita: dict[str, str] = {}
    for t in havuz:
        nt = isim_normalize_et(t)
        if nt and nt not in norm_harita:
            norm_harita[nt] = t

    if norm_hedef in norm_harita:
        return norm_harita[norm_hedef], True

    eslesme = difflib.get_close_matches(norm_hedef, list(norm_harita.keys()), n=1, cutoff=0.72)
    if eslesme:
        return norm_harita[eslesme[0]], True

    return ham, False
