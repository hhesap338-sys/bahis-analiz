"""Oran hareketi (Opening vs Latest / Sharp Steam) takip ve analiz modülü."""

from __future__ import annotations

import datetime
import json
import logging
import os
from typing import Any

import pandas as pd

from quantbet.math_engine import power_devig

logger = logging.getLogger(__name__)

ODDS_HISTORY_FILE = "odds_history.json"


def _mac_anahtari(org: str, tarih: Any, ev: str, dep: str) -> str:
    tar_str = tarih.strftime("%Y-%m-%d") if hasattr(tarih, "strftime") and pd.notna(tarih) else str(tarih)[:10]
    return f"{org}|{tar_str}|{ev}|{dep}"


def gecmis_oranlari_yukle(dosya_yolu: str = ODDS_HISTORY_FILE) -> dict[str, Any]:
    if os.path.exists(dosya_yolu):
        try:
            with open(dosya_yolu, "r", encoding="utf-8") as f:
                veri = json.load(f)
            if isinstance(veri, dict):
                return veri
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Oran geçmişi okunamadı (%s), sıfırdan başlatılıyor.", exc)
    return {}


def gecmis_oranlari_kaydet(kayitlar: dict[str, Any], dosya_yolu: str = ODDS_HISTORY_FILE) -> None:
    """14 günden eski maç kayıtlarını temizleyip diske yazar."""
    sinir = (datetime.date.today() - datetime.timedelta(days=14)).isoformat()
    temiz = {
        k: v for k, v in kayitlar.items()
        if isinstance(v, dict) and str(v.get("son_tarih", "9999-12-31")) >= sinir
    }
    try:
        with open(dosya_yolu, "w", encoding="utf-8") as f:
            json.dump(temiz, f, ensure_ascii=False, indent=2)
    except OSError as exc:
        logger.warning("Oran geçmişi kaydedilemedi: %s", exc)


def oran_hareketi_guncelle_ve_analiz(
    mac_listesi: list[dict[str, Any]],
    dosya_yolu: str = ODDS_HISTORY_FILE,
    kaydet: bool = True,
) -> dict[str, dict[str, Any]]:
    """
    Gelen fikstürün anlık Sharp olasılıklarını ilk gözlenen (açılış) olasılıklarla kıyaslar.
    Sharp para akışı (steam) tespitlerini maç anahtarına göre döndürür.
    """
    gecmis = gecmis_oranlari_yukle(dosya_yolu)
    simdi_iso = datetime.datetime.now().isoformat(timespec="minutes")
    bugun_str = datetime.date.today().isoformat()
    hareket_haritasi: dict[str, dict[str, Any]] = {}

    for m in mac_listesi:
        anahtar = _mac_anahtari(m["org"], m.get("tarih"), m["ev"], m["dep"])
        s1 = m.get("sharp_o1", m.get("o1"))
        sx = m.get("sharp_ox", m.get("ox"))
        s2 = m.get("sharp_o2", m.get("o2"))
        pd_ms = power_devig([s1, sx, s2])
        if pd_ms is None:
            continue

        anlik = {
            "p1": round(float(pd_ms[0]) * 100.0, 2),
            "px": round(float(pd_ms[1]) * 100.0, 2),
            "p2": round(float(pd_ms[2]) * 100.0, 2),
            "o1": round(float(s1), 3),
            "ox": round(float(sx), 3),
            "o2": round(float(s2), 3),
            "zaman": simdi_iso,
        }

        s_ust = m.get("sharp_oust", m.get("oust"))
        s_alt = m.get("sharp_oalt", m.get("oalt"))
        if s_ust is not None and s_alt is not None and not pd.isna(s_ust) and not pd.isna(s_alt):
            pd_au = power_devig([float(s_ust), float(s_alt)])
            if pd_au is not None:
                anlik["pust"] = round(float(pd_au[0]) * 100.0, 2)

        mevcut = gecmis.get(anahtar)
        if not mevcut or "acilis" not in mevcut:
            gecmis[anahtar] = {
                "acilis": anlik,
                "son": anlik,
                "son_tarih": bugun_str,
                "gozlem_sayisi": 1,
            }
            acilis = anlik
            gozlem = 1
        else:
            acilis = mevcut["acilis"]
            mevcut["son"] = anlik
            mevcut["son_tarih"] = bugun_str
            mevcut["gozlem_sayisi"] = int(mevcut.get("gozlem_sayisi", 1)) + 1
            gozlem = mevcut["gozlem_sayisi"]

        dp1 = round(anlik["p1"] - float(acilis["p1"]), 2)
        dpx = round(anlik["px"] - float(acilis["px"]), 2)
        dp2 = round(anlik["p2"] - float(acilis["p2"]), 2)
        dpust = (
            round(anlik["pust"] - float(acilis["pust"]), 2)
            if ("pust" in anlik and "pust" in acilis)
            else 0.0
        )

        # En güçlü sharp para hareketini belirle (yüzde puan cinsinden)
        adaylar = [
            ("MS 1", dp1),
            ("MS X", dpx),
            ("MS 2", dp2),
            ("2.5 ÜST", dpust),
            ("2.5 ALT", -dpust),
        ]
        en_yon, en_fark = max(adaylar, key=lambda x: x[1])
        steam_var = en_fark >= 2.0
        etiket = f"🔥 {en_yon} (+%{en_fark:.1f})" if steam_var else ("Sabit" if gozlem > 1 else "İlk Kayıt")

        hareket_haritasi[anahtar] = {
            "anahtar": anahtar,
            "gozlem": gozlem,
            "dp1": dp1,
            "dpx": dpx,
            "dp2": dp2,
            "dpust": dpust,
            "steam_var": steam_var,
            "steam_yon": en_yon if steam_var else None,
            "steam_guc": float(en_fark) if steam_var else 0.0,
            "etiket": etiket,
        }

    if kaydet and hareket_haritasi:
        gecmis_oranlari_kaydet(gecmis, dosya_yolu)

    return hareket_haritasi


def steam_uyum_kontrolu(secim: str, hareket: dict[str, Any] | None) -> tuple[float, str | None]:
    """
    Seçilen Value Bet'in Sharp para hareketiyle uyumunu kontrol eder.
    - Güçlü steam ile aynı yöndeyse (+%2.5+): Kelly çarpanına hafif güven (1.05) ve onay notu.
    - Güçlü steam'e zıt yöndeyse (-%3.0+): Kelly çarpanını kısar (0.75) ve uyarı notu üretir.
    """
    if not hareket or not hareket.get("steam_var"):
        return 1.0, None

    yon = hareket.get("steam_yon")
    guc = float(hareket.get("steam_guc", 0.0))

    if secim == yon and guc >= 2.5:
        return 1.05, f"🔥 Sharp Steam Onaylı ({yon} +%{guc:.1f})"

    zit_ciftler = {
        ("MS 1", "MS 2"), ("MS 2", "MS 1"),
        ("2.5 ÜST", "2.5 ALT"), ("2.5 ALT", "2.5 ÜST"),
    }
    if (secim, yon) in zit_ciftler and guc >= 3.0:
        return 0.75, f"⚠️ Ters Steam Riski (Piyasa {yon} +%{guc:.1f} kayıyor)"

    return 1.0, None
