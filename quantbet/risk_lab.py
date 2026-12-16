"""Risk Laboratuvarı: Kalibrasyon Eğrisi, Oran Bandı Analizi, Monte Carlo, Kombine EV ve Bahis Defteri."""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Sequence

import numpy as np
import pandas as pd

from quantbet.math_engine import (
    dinlenme_gunu_hesapla,
    hibrit_olasilik_hesapla,
    iteratif_katsayi_hesapla,
    kelly_bahis_hesapla,
    pi_rating_hesapla,
)

logger = logging.getLogger(__name__)
BET_LEDGER_FILE = "bet_ledger.json"


# ==========================================================
# 1. KALİBRASYON EĞRİSİ (RELIABILITY DIAGRAM + ECE)
# ==========================================================
def kalibrasyon_egri_hesapla(
    df_lig: pd.DataFrame,
    lig_ayar: dict[str, Any],
    mac_sayisi: int = 100,
    retrain_adim: int = 20,
) -> tuple[list[dict[str, Any]], float | None]:
    """
    Walk-forward 1-X-2 tahminlerini olasılık dilimlerine ayırır ve her dilimde
    'Tahmin Edilen Olasılık' ile 'Gerçekleşme Oranı' arasındaki farkı + ECE skorunu hesaplar.
    """
    n = len(df_lig)
    if n < mac_sayisi + 120:
        return [], None

    basla = n - mac_sayisi
    tahminler: list[float] = []
    gercekler: list[float] = []

    son_tarih: dict[str, pd.Timestamp] = {}
    for row in df_lig.iloc[:basla].itertuples():
        son_tarih[row.HomeTeam] = row.Tarih
        son_tarih[row.AwayTeam] = row.Tarih

    for start in range(basla, n, retrain_adim):
        end = min(start + retrain_adim, n)
        df_eg = df_lig.iloc[:start]
        ort_ev, ort_dep, kats = iteratif_katsayi_hesapla(
            df_eg,
            decay_gun=float(lig_ayar.get("decay_gun", 0.0036)),
            prior_mac=float(lig_ayar.get("prior_mac", 7.0)),
            xg_payi=float(lig_ayar.get("xg_payi", 0.55)),
            iterasyon=12,
        )
        pi_map = pi_rating_hesapla(df_eg)

        for row in df_lig.iloc[start:end].itertuples():
            ev_t, dep_t = row.HomeTeam, row.AwayTeam
            tarih = row.Tarih
            d_ev = dinlenme_gunu_hesapla(tarih, son_tarih.get(ev_t))
            d_dep = dinlenme_gunu_hesapla(tarih, son_tarih.get(dep_t))
            son_tarih[ev_t] = tarih
            son_tarih[dep_t] = tarih

            if pd.isna(row.Sharp1) or pd.isna(row.SharpX) or pd.isna(row.Sharp2):
                continue

            ev_h, ev_s, _, _ = kats.get(ev_t, (1.0, 1.0, 1.0, 1.0))
            _, _, dep_h, dep_s = kats.get(dep_t, (1.0, 1.0, 1.0, 1.0))
            din_fark = float(np.clip((d_ev - d_dep) * 0.015, -0.06, 0.06))
            ev_xg = float(np.clip(ev_h * dep_s * ort_ev * (1.0 + din_fark), 0.25, 4.00))
            dep_xg = float(np.clip(dep_h * ev_s * ort_dep * (1.0 - din_fark), 0.20, 3.80))
            ev_pi = pi_map.get(ev_t, (0.0, 0.0))[0]
            dep_pi = pi_map.get(dep_t, (0.0, 0.0))[1]

            ol = hibrit_olasilik_hesapla(
                ev_xg, dep_xg, float(lig_ayar["rho"]), float(lig_ayar["piyasa_payi"]),
                float(row.Sharp1), float(row.SharpX), float(row.Sharp2), np.nan, np.nan,
                ev_pi=ev_pi, dep_pi=dep_pi,
                pi_payi=float(lig_ayar.get("pi_payi", 0.18)),
                sicaklik=float(lig_ayar.get("sicaklik", 1.00)),
            )
            hg, ag = int(row.FTHG), int(row.FTAG)
            y1 = 1.0 if hg > ag else 0.0
            yx = 1.0 if hg == ag else 0.0
            y2 = 1.0 if hg < ag else 0.0

            tahminler.extend([ol["p1"], ol["px"], ol["p2"]])
            gercekler.extend([y1, yx, y2])

    if not tahminler:
        return [], None

    p_arr = np.asarray(tahminler, dtype=float)
    y_arr = np.asarray(gercekler, dtype=float)
    dilimler = [(0.0, 0.20, "%0-20"), (0.20, 0.35, "%20-35"), (0.35, 0.50, "%35-50"), (0.50, 0.65, "%50-65"), (0.65, 1.01, "%65+")]

    tablo: list[dict[str, Any]] = []
    ece = 0.0
    toplam_n = len(p_arr)
    for alt, ust, etiket in dilimler:
        mask = (p_arr >= alt) & (p_arr < ust)
        adet = int(np.sum(mask))
        if adet == 0:
            continue
        ort_p = float(np.mean(p_arr[mask]))
        ort_y = float(np.mean(y_arr[mask]))
        sapma = (ort_y - ort_p) * 100.0
        ece += (adet / toplam_n) * abs(ort_y - ort_p)
        tablo.append({
            "Olasılık Dilimi": etiket,
            "Örnek": adet,
            "Model Tahmini (%)": round(ort_p * 100.0, 1),
            "Gerçekleşen (%)": round(ort_y * 100.0, 1),
            "Sapma (Puan)": round(sapma, 1),
        })

    return tablo, round(ece * 100.0, 2)


# ==========================================================
# 2. ORAN BANDI & PİYASA KÂRLILIK ANALİZİ
# ==========================================================
def oran_bandi_analizi(kayitlar: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Backtest veya gerçek bahis kayıtlarını oran bantlarına ve piyasa türüne göre kırar."""
    if not kayitlar:
        return [], []

    bantlar = [
        ("1.45 - 1.75", 1.00, 1.75),
        ("1.75 - 2.10", 1.75, 2.10),
        ("2.10 - 2.75+", 2.10, 99.0),
    ]
    bant_tablo: list[dict[str, Any]] = []
    for etiket, alt, ust in bantlar:
        alt_k = [x for x in kayitlar if alt <= float(x["oran"]) < ust]
        if not alt_k:
            continue
        n = len(alt_k)
        tutan = sum(1 for x in alt_k if x.get("tuttu"))
        ciro = sum(float(x.get("bahis", 0.0)) for x in alt_k)
        net = sum(float(x.get("net", 0.0)) for x in alt_k)
        bant_tablo.append({
            "Oran Bandı": etiket,
            "Bahis": n,
            "İsabet (%)": round((tutan / n) * 100.0, 1),
            "Ciro (₺)": round(ciro, 1),
            "Net Kâr (₺)": round(net, 1),
            "Yield (%)": round((net / max(ciro, 1e-6)) * 100.0, 2),
        })

    piyasa_gruplari: dict[str, list[dict[str, Any]]] = {}
    for x in kayitlar:
        sec = str(x.get("secim", "Diğer"))
        grup = "MS (1-X-2)" if sec.startswith("MS") else ("2.5 Alt/Üst" if "2.5" in sec else sec)
        piyasa_gruplari.setdefault(grup, []).append(x)

    piyasa_tablo: list[dict[str, Any]] = []
    for grup, liste in piyasa_gruplari.items():
        n = len(liste)
        tutan = sum(1 for x in liste if x.get("tuttu"))
        ciro = sum(float(x.get("bahis", 0.0)) for x in liste)
        net = sum(float(x.get("net", 0.0)) for x in liste)
        piyasa_tablo.append({
            "Piyasa": grup,
            "Bahis": n,
            "İsabet (%)": round((tutan / n) * 100.0, 1),
            "Net Kâr (₺)": round(net, 1),
            "Yield (%)": round((net / max(ciro, 1e-6)) * 100.0, 2),
        })

    return bant_tablo, piyasa_tablo


# ==========================================================
# 3. MONTE CARLO KASA & BATMA RİSKİ SİMÜLATÖRÜ
# ==========================================================
def monte_carlo_simulasyon(
    baslangic_kasa: float = 1000.0,
    bahis_sayisi: int = 200,
    ort_oran: float = 1.95,
    beklenen_edge_pct: float = 4.0,
    bahis_kasa_orani: float = 0.02,
    senaryo_sayisi: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Vektörleştirilmiş Monte Carlo simülasyonu ile stratejinin uzun vadeli kasa dağılımını,
    kâr olasılığını, %30+ düşüş (drawdown) ve batma riskini hesaplar.
    """
    rng = np.random.default_rng(seed)
    n_sim = int(np.clip(senaryo_sayisi, 200, 10000))
    n_bet = int(np.clip(bahis_sayisi, 10, 1000))
    oran = max(1.05, float(ort_oran))
    stake_frac = float(np.clip(bahis_kasa_orani, 0.002, 0.15))

    # EV = p * oran - 1  =>  p = (1 + edge) / oran
    p_win = float(np.clip((1.0 + beklenen_edge_pct / 100.0) / oran, 0.05, 0.95))

    wins = rng.random((n_sim, n_bet)) < p_win
    carpan = np.where(wins, 1.0 + stake_frac * (oran - 1.0), 1.0 - stake_frac)

    kasa_yol = np.empty((n_sim, n_bet + 1), dtype=float)
    kasa_yol[:, 0] = float(baslangic_kasa)
    kasa_yol[:, 1:] = float(baslangic_kasa) * np.cumprod(carpan, axis=1)

    son_kasalar = kasa_yol[:, -1]
    zirveler = np.maximum.accumulate(kasa_yol, axis=1)
    drawdowns = (zirveler - kasa_yol) / np.maximum(zirveler, 1e-6)
    max_dd_per_sim = np.max(drawdowns, axis=1) * 100.0

    p10_yol = np.percentile(kasa_yol, 10, axis=0)
    p50_yol = np.percentile(kasa_yol, 50, axis=0)
    p90_yol = np.percentile(kasa_yol, 90, axis=0)

    return {
        "gercek_kazanma_olasiligi_pct": round(p_win * 100.0, 1),
        "medyan_kasa": round(float(np.median(son_kasalar)), 1),
        "ort_kasa": round(float(np.mean(son_kasalar)), 1),
        "en_kotu_5_kasa": round(float(np.percentile(son_kasalar, 5)), 1),
        "en_iyi_95_kasa": round(float(np.percentile(son_kasalar, 95)), 1),
        "kar_olasiligi_pct": round(float(np.mean(son_kasalar > baslangic_kasa) * 100.0), 1),
        "dd30_risk_pct": round(float(np.mean(max_dd_per_sim >= 30.0) * 100.0), 1),
        "batma_risk_pct": round(float(np.mean(np.min(kasa_yol, axis=1) <= baslangic_kasa * 0.25) * 100.0), 2),
        "ort_max_dd_pct": round(float(np.mean(max_dd_per_sim)), 1),
        "egri_df": pd.DataFrame({
            "Adım": np.arange(n_bet + 1),
            "Kötümser (%10)": np.round(p10_yol, 1),
            "Medyan (%50)": np.round(p50_yol, 1),
            "İyimser (%90)": np.round(p90_yol, 1),
        }),
    }


# ==========================================================
# 4. KOMBİNE / KUPON EV & BİLEŞİK MARJ HESAPLAYICI
# ==========================================================
def kombine_ev_hesapla(
    bacaklar: Sequence[dict[str, Any]],
    kasa: float = 1000.0,
) -> dict[str, Any]:
    """
    Bağımsız maçlardan oluşan kombine kuponun bileşik oranını, gerçek kazanma olasılığını,
    beklenen değerini (EV %), bileşik büro marjını ve Çeyrek Kelly tutarını hesaplar.
    """
    if not bacaklar:
        return {}

    toplam_oran = 1.0
    toplam_p = 1.0
    bilesik_marj_carpan = 1.0

    for b in bacaklar:
        oran = max(1.01, float(b["oran"]))
        p = float(np.clip(float(b["olasilik"]), 0.01, 0.99))
        marj_pct = max(0.0, float(b.get("marj_pct", 0.0)))
        toplam_oran *= oran
        toplam_p *= p
        bilesik_marj_carpan *= (1.0 + marj_pct / 100.0)

    ev = (toplam_p * toplam_oran) - 1.0
    adil_oran = 1.0 / max(toplam_p, 1e-6)
    bilesik_marj_pct = (bilesik_marj_carpan - 1.0) * 100.0
    kelly_tl = kelly_bahis_hesapla(kasa, ev, toplam_oran, max_tek_bahis_oran=0.015) if ev > 0.0 else 0.0

    return {
        "bacak_sayisi": len(bacaklar),
        "toplam_oran": round(toplam_oran, 2),
        "adil_oran": round(adil_oran, 2),
        "kazanma_olasiligi_pct": round(toplam_p * 100.0, 2),
        "ev_pct": round(ev * 100.0, 2),
        "bilesik_marj_pct": round(bilesik_marj_pct, 1),
        "kelly_tl": round(kelly_tl, 1),
        "karar": "✅ POZİTİF EV" if ev >= 0.04 else ("⚖️ SINIRDA" if ev > 0.0 else "⛔ NEGATİF EV (PAS)"),
    }


# ==========================================================
# 5. KİŞİSEL KASA & BAHİS DEFTERİ (BET TRACKER)
# ==========================================================
def bahis_defteri_yukle(dosya_yolu: str = BET_LEDGER_FILE) -> list[dict[str, Any]]:
    if os.path.exists(dosya_yolu):
        try:
            with open(dosya_yolu, "r", encoding="utf-8") as f:
                veri = json.load(f)
            if isinstance(veri, list):
                return veri
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Bahis defteri okunamadı: %s", exc)
    return []


def bahis_defteri_kaydet(kayitlar: list[dict[str, Any]], dosya_yolu: str = BET_LEDGER_FILE) -> None:
    try:
        with open(dosya_yolu, "w", encoding="utf-8") as f:
            json.dump(kayitlar, f, ensure_ascii=False, indent=2)
    except OSError as exc:
        logger.warning("Bahis defteri kaydedilemedi: %s", exc)


def bahis_defteri_ozeti(kayitlar: list[dict[str, Any]], baslangic_kasa: float = 1000.0) -> dict[str, Any]:
    """Kişisel bahis defterinden gerçek ROI, Yield, İsabet % ve Kapanış Değeri (CLV) hesaplar."""
    toplam = len(kayitlar)
    bekleyen = 0
    tutan = 0
    tutmaz = 0
    iade = 0
    ciro = 0.0
    net_kar = 0.0
    clv_list: list[float] = []

    for rec in kayitlar:
        durum = str(rec.get("durum", "BEKLIYOR")).upper()
        bahis = max(0.0, float(rec.get("bahis", 0.0)))
        oran = max(1.01, float(rec.get("oran", 1.01)))
        kapanis = rec.get("kapanis_oran")

        if kapanis is not None and float(kapanis) > 1.0:
            clv_list.append(((oran / float(kapanis)) - 1.0) * 100.0)

        if durum == "BEKLIYOR":
            bekleyen += 1
        elif durum == "TUTTU":
            tutan += 1
            ciro += bahis
            net_kar += bahis * (oran - 1.0)
        elif durum == "TUTMADI":
            tutmaz += 1
            ciro += bahis
            net_kar -= bahis
        elif durum == "IADE":
            iade += 1

    sonuclanan = tutan + tutmaz
    return {
        "toplam": toplam,
        "bekleyen": bekleyen,
        "tutan": tutan,
        "tutmaz": tutmaz,
        "iade": iade,
        "isabet_pct": round((tutan / sonuclanan) * 100.0, 1) if sonuclanan > 0 else 0.0,
        "ciro": round(ciro, 1),
        "net_kar": round(net_kar, 1),
        "guncel_kasa": round(baslangic_kasa + net_kar, 1),
        "roi_pct": round((net_kar / max(baslangic_kasa, 1e-6)) * 100.0, 1),
        "yield_pct": round((net_kar / max(ciro, 1e-6)) * 100.0, 2) if ciro > 0 else 0.0,
        "ort_clv_pct": round(float(np.mean(clv_list)), 2) if clv_list else None,
    }
