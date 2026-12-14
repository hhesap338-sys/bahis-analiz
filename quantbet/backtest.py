"""Gerçek Rolling Walk-Forward doğrulama, backtest ve Pinnacle benchmark kıyaslaması."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from quantbet.math_engine import (
    dinlenme_gunu_hesapla,
    hibrit_olasilik_hesapla,
    iteratif_katsayi_hesapla,
    kelly_bahis_hesapla,
    pi_rating_hesapla,
    power_devig,
)


def walk_forward_skorla(
    df: pd.DataFrame,
    params: Sequence[float],
    test_pencere: int = 80,
    adim: int = 20,
    aktif_piyasalar: Sequence[str] = ("MS", "AU"),
) -> dict[str, float]:
    """
    Genişleyen pencere (expanding walk-forward) ile modelin MS ve AU Log-Loss/Brier skorlarını
    ve Pinnacle/Sharp piyasa baz çizgisini (benchmark) hesaplar.
    """
    decay_gun, xg_payi, piyasa_payi, rho, prior_mac, pi_payi, sicaklik = [float(p) for p in params]
    n = len(df)
    if n < test_pencere + 120:
        return {
            "birlesik_logloss": 9.99,
            "ms_logloss": 9.99,
            "ms_brier": 9.99,
            "au_logloss": 9.99,
            "piyasa_ms_logloss": 9.99,
            "piyasa_ms_brier": 9.99,
            "piyasa_au_logloss": 9.99,
            "piyasa_birlesik_logloss": 9.99,
        }

    basla = n - test_pencere
    ms_ll: list[float] = []
    ms_br: list[float] = []
    au_ll: list[float] = []
    mkt_ms_ll: list[float] = []
    mkt_ms_br: list[float] = []
    mkt_au_ll: list[float] = []

    aktif_set = set(aktif_piyasalar)
    yorgunluk_katsayi = 0.015

    # İlk eğitim diliminin son maç tarihlerini başlat
    son_mac_tarihleri: dict[str, pd.Timestamp] = {}
    for row in df.iloc[:basla].itertuples():
        son_mac_tarihleri[row.HomeTeam] = row.Tarih
        son_mac_tarihleri[row.AwayTeam] = row.Tarih

    for start in range(basla, n, adim):
        end = min(start + adim, n)
        df_egitim = df.iloc[:start]
        ort_ev, ort_dep, kats = iteratif_katsayi_hesapla(
            df_egitim,
            decay_gun=decay_gun,
            prior_mac=prior_mac,
            xg_payi=xg_payi,
            iterasyon=12,
        )
        pi_map = pi_rating_hesapla(df_egitim)

        df_test = df.iloc[start:end]
        for row in df_test.itertuples():
            ev_t, dep_t = row.HomeTeam, row.AwayTeam
            tarih = row.Tarih

            d_ev = dinlenme_gunu_hesapla(tarih, son_mac_tarihleri.get(ev_t))
            d_dep = dinlenme_gunu_hesapla(tarih, son_mac_tarihleri.get(dep_t))
            dinlenme_fark = float(np.clip((d_ev - d_dep) * yorgunluk_katsayi, -0.06, 0.06))

            # Maç sonrası tarih güncellemesi (gelecek maçlar için; bu maçta leakage yok)
            son_mac_tarihleri[ev_t] = tarih
            son_mac_tarihleri[dep_t] = tarih

            if pd.isna(row.Sharp1) or pd.isna(row.SharpX) or pd.isna(row.Sharp2):
                continue

            ev_h, ev_s, _, _ = kats.get(ev_t, (1.0, 1.0, 1.0, 1.0))
            _, _, dep_h, dep_s = kats.get(dep_t, (1.0, 1.0, 1.0, 1.0))
            ev_xg = float(np.clip(ev_h * dep_s * ort_ev * (1.0 + dinlenme_fark), 0.25, 4.00))
            dep_xg = float(np.clip(dep_h * ev_s * ort_dep * (1.0 - dinlenme_fark), 0.20, 3.80))
            ev_pi = pi_map.get(ev_t, (0.0, 0.0))[0]
            dep_pi = pi_map.get(dep_t, (0.0, 0.0))[1]

            s_ust = getattr(row, "SharpUst", np.nan)
            s_alt = getattr(row, "SharpAlt", np.nan)

            ol = hibrit_olasilik_hesapla(
                ev_xg, dep_xg, rho, piyasa_payi,
                float(row.Sharp1), float(row.SharpX), float(row.Sharp2),
                float(s_ust) if not pd.isna(s_ust) else np.nan,
                float(s_alt) if not pd.isna(s_alt) else np.nan,
                ev_pi=ev_pi, dep_pi=dep_pi, pi_payi=pi_payi, sicaklik=sicaklik,
            )

            pd_ms = ol["pd_ms"]
            if pd_ms is None:
                continue

            hg, ag = float(row.FTHG), float(row.FTAG)
            if hg > ag:
                y_ms = np.array([1.0, 0.0, 0.0])
            elif hg == ag:
                y_ms = np.array([0.0, 1.0, 0.0])
            else:
                y_ms = np.array([0.0, 0.0, 1.0])

            probs_ms = np.clip(np.array([ol["p1"], ol["px"], ol["p2"]], dtype=float), 1e-6, 1.0)
            mkt_probs_ms = np.clip(np.asarray(pd_ms, dtype=float), 1e-6, 1.0)

            ms_ll.append(-float(np.sum(y_ms * np.log(probs_ms))))
            ms_br.append(float(np.sum((probs_ms - y_ms) ** 2)))
            mkt_ms_ll.append(-float(np.sum(y_ms * np.log(mkt_probs_ms))))
            mkt_ms_br.append(float(np.sum((mkt_probs_ms - y_ms) ** 2)))

            if not pd.isna(s_ust) and not pd.isna(s_alt) and float(s_ust) > 1.0 and float(s_alt) > 1.0:
                pd_au = power_devig([float(s_ust), float(s_alt)])
                if pd_au is not None:
                    y_au = np.array([1.0, 0.0]) if (hg + ag) >= 3.0 else np.array([0.0, 1.0])
                    probs_au = np.clip(np.array([ol["pust"], ol["palt"]], dtype=float), 1e-6, 1.0)
                    mkt_probs_au = np.clip(np.asarray(pd_au, dtype=float), 1e-6, 1.0)
                    au_ll.append(-float(np.sum(y_au * np.log(probs_au))))
                    mkt_au_ll.append(-float(np.sum(y_au * np.log(mkt_probs_au))))

    if not ms_ll:
        return {
            "birlesik_logloss": 9.99,
            "ms_logloss": 9.99,
            "ms_brier": 9.99,
            "au_logloss": 9.99,
            "piyasa_ms_logloss": 9.99,
            "piyasa_ms_brier": 9.99,
            "piyasa_au_logloss": 9.99,
            "piyasa_birlesik_logloss": 9.99,
        }

    ort_ms_ll = float(np.mean(ms_ll))
    ort_ms_br = float(np.mean(ms_br))
    ort_mkt_ms_ll = float(np.mean(mkt_ms_ll))
    ort_mkt_ms_br = float(np.mean(mkt_ms_br))
    ort_au_ll = float(np.mean(au_ll)) if au_ll else ort_ms_ll
    ort_mkt_au_ll = float(np.mean(mkt_au_ll)) if mkt_au_ll else ort_mkt_ms_ll

    # Aktif piyasalara göre birleşik optimizasyon hedefi (ör. Serie A'da AU, Bundesliga'da MS ağırlıklı)
    if "MS" in aktif_set and "AU" in aktif_set and au_ll:
        birlesik = 0.60 * ort_ms_ll + 0.40 * ort_au_ll
        piyasa_birlesik = 0.60 * ort_mkt_ms_ll + 0.40 * ort_mkt_au_ll
    elif "AU" in aktif_set and "MS" not in aktif_set and au_ll:
        birlesik = ort_au_ll
        piyasa_birlesik = ort_mkt_au_ll
    else:
        birlesik = ort_ms_ll
        piyasa_birlesik = ort_mkt_ms_ll

    return {
        "birlesik_logloss": birlesik,
        "ms_logloss": ort_ms_ll,
        "ms_brier": ort_ms_br,
        "au_logloss": ort_au_ll,
        "piyasa_ms_logloss": ort_mkt_ms_ll,
        "piyasa_ms_brier": ort_mkt_ms_br,
        "piyasa_au_logloss": ort_mkt_au_ll,
        "piyasa_birlesik_logloss": piyasa_birlesik,
    }


def gercek_walk_forward_karne(
    lig_ayar: dict[str, Any],
    df_lig: pd.DataFrame,
    baslangic_kasa: float = 1000.0,
    mac_sayisi: int = 60,
    retrain_adim: int = 15,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Gerçek Expanding Walk-Forward backtest simülasyonu:
    - Model ve Pi-Rating her `retrain_adim` maçta yalnızca geçmiş verilerle yeniden eğitilir.
    - Dinlenme günü farkı canlı motorla birebir aynı şekilde hesaplanır.
    - ROI, Yield, Max Drawdown, CLV ve Pinnacle Benchmark Log-Loss metriklerini üretir.
    """
    n = len(df_lig)
    if n < mac_sayisi + 120:
        return [], {}

    basla = n - mac_sayisi
    kasa_anlik = float(baslangic_kasa)
    zirve_kasa = float(baslangic_kasa)
    max_drawdown = 0.0
    toplam_yatirilan = 0.0
    yorgunluk_katsayi = 0.015

    kayitlar: list[dict[str, Any]] = []
    ms_ll_list: list[float] = []
    mkt_ms_ll_list: list[float] = []
    clv_list: list[float] = []

    son_mac_tarihleri: dict[str, pd.Timestamp] = {}
    for row in df_lig.iloc[:basla].itertuples():
        son_mac_tarihleri[row.HomeTeam] = row.Tarih
        son_mac_tarihleri[row.AwayTeam] = row.Tarih

    for start in range(basla, n, retrain_adim):
        end = min(start + retrain_adim, n)
        df_egitim = df_lig.iloc[:start]
        ort_ev, ort_dep, kats = iteratif_katsayi_hesapla(
            df_egitim,
            decay_gun=float(lig_ayar.get("decay_gun", 0.0036)),
            prior_mac=float(lig_ayar.get("prior_mac", 7.0)),
            xg_payi=float(lig_ayar.get("xg_payi", 0.55)),
            iterasyon=14,
        )
        pi_map = pi_rating_hesapla(df_egitim)

        df_test = df_lig.iloc[start:end]
        for row in df_test.itertuples():
            ev_t, dep_t = row.HomeTeam, row.AwayTeam
            tarih = row.Tarih

            d_ev = dinlenme_gunu_hesapla(tarih, son_mac_tarihleri.get(ev_t))
            d_dep = dinlenme_gunu_hesapla(tarih, son_mac_tarihleri.get(dep_t))
            dinlenme_fark = float(np.clip((d_ev - d_dep) * yorgunluk_katsayi, -0.06, 0.06))

            son_mac_tarihleri[ev_t] = tarih
            son_mac_tarihleri[dep_t] = tarih

            if pd.isna(row.O1) or pd.isna(row.OX) or pd.isna(row.O2):
                continue

            ev_h, ev_s, _, _ = kats.get(ev_t, (1.0, 1.0, 1.0, 1.0))
            _, _, dep_h, dep_s = kats.get(dep_t, (1.0, 1.0, 1.0, 1.0))
            ev_xg = float(np.clip(ev_h * dep_s * ort_ev * (1.0 + dinlenme_fark), 0.25, 4.00))
            dep_xg = float(np.clip(dep_h * ev_s * ort_dep * (1.0 - dinlenme_fark), 0.20, 3.80))
            ev_pi = pi_map.get(ev_t, (0.0, 0.0))[0]
            dep_pi = pi_map.get(dep_t, (0.0, 0.0))[1]

            ol = hibrit_olasilik_hesapla(
                ev_xg, dep_xg, float(lig_ayar["rho"]), float(lig_ayar["piyasa_payi"]),
                row.Sharp1, row.SharpX, row.Sharp2, row.SharpUst, row.SharpAlt,
                ev_pi=ev_pi, dep_pi=dep_pi,
                pi_payi=float(lig_ayar.get("pi_payi", 0.18)),
                sicaklik=float(lig_ayar.get("sicaklik", 1.00)),
            )

            hg, ag = int(row.FTHG), int(row.FTAG)
            if ol["pd_ms"] is not None:
                y_ms = np.array([1.0, 0.0, 0.0]) if hg > ag else (np.array([0.0, 1.0, 0.0]) if hg == ag else np.array([0.0, 0.0, 1.0]))
                p_mod = np.clip(np.array([ol["p1"], ol["px"], ol["p2"]], dtype=float), 1e-6, 1.0)
                p_mkt = np.clip(np.asarray(ol["pd_ms"], dtype=float), 1e-6, 1.0)
                ms_ll_list.append(-float(np.sum(y_ms * np.log(p_mod))))
                mkt_ms_ll_list.append(-float(np.sum(y_ms * np.log(p_mkt))))

            pd_au = None
            if not pd.isna(row.SharpUst) and not pd.isna(row.SharpAlt):
                pd_au = power_devig([float(row.SharpUst), float(row.SharpAlt)])

            oneriler: list[tuple[str, float, float, float | None]] = []
            if "MS" in lig_ayar["aktif"]:
                ms_map = [
                    ("MS 1", ol["p1"], float(row.O1), float(ol["pd_ms"][0]) if ol["pd_ms"] is not None else None),
                    ("MS X", ol["px"], float(row.OX), float(ol["pd_ms"][1]) if ol["pd_ms"] is not None else None),
                    ("MS 2", ol["p2"], float(row.O2), float(ol["pd_ms"][2]) if ol["pd_ms"] is not None else None),
                ]
                for et, p, o, p_sharp in ms_map:
                    deg = (p * o) - 1.0
                    if 0.05 <= deg <= 0.22 and 1.45 <= o <= 2.75:
                        clv = ((p_sharp * o) - 1.0) * 100.0 if p_sharp is not None else None
                        oneriler.append((et, o, deg, clv))

            if "AU" in lig_ayar["aktif"] and not pd.isna(row.OUst) and not pd.isna(row.OAlt):
                au_map = [
                    ("2.5 ÜST", ol["pust"], float(row.OUst), float(pd_au[0]) if pd_au is not None else None),
                    ("2.5 ALT", ol["palt"], float(row.OAlt), float(pd_au[1]) if pd_au is not None else None),
                ]
                for et, p, o, p_sharp in au_map:
                    deg = (p * o) - 1.0
                    if 0.04 <= deg <= 0.22 and 1.50 <= o <= 2.50:
                        clv = ((p_sharp * o) - 1.0) * 100.0 if p_sharp is not None else None
                        oneriler.append((et, o, deg, clv))

            if not oneriler or kasa_anlik <= 0.0:
                continue

            secim, oran, deg, clv = max(oneriler, key=lambda x: x[2])
            bahis = kelly_bahis_hesapla(kasa_anlik, deg, oran)
            if bahis <= 0.0:
                continue

            toplam_yatirilan += bahis
            if clv is not None:
                clv_list.append(clv)

            tuttu = (
                (secim == "MS 1" and hg > ag)
                or (secim == "MS X" and hg == ag)
                or (secim == "MS 2" and hg < ag)
                or (secim == "2.5 ÜST" and (hg + ag) >= 3)
                or (secim == "2.5 ALT" and (hg + ag) <= 2)
            )
            net = bahis * (oran - 1.0) if tuttu else -bahis
            kasa_anlik += net
            zirve_kasa = max(zirve_kasa, kasa_anlik)
            dd = ((zirve_kasa - kasa_anlik) / max(zirve_kasa, 1e-6)) * 100.0
            max_drawdown = max(max_drawdown, dd)

            kayitlar.append({
                "tarih": tarih.strftime("%Y-%m-%d"),
                "lig": f"{lig_ayar['ikon']} {lig_ayar['ad']}",
                "mac": f"{ev_t} - {dep_t}",
                "skor": f"{hg}-{ag}",
                "secim": secim,
                "oran": round(oran, 2),
                "value": round(deg * 100.0, 1),
                "clv": round(clv, 1) if clv is not None else None,
                "bahis": round(bahis, 1),
                "tuttu": bool(tuttu),
                "net": round(net, 1),
                "kasa": round(kasa_anlik, 1),
            })

    toplam = len(kayitlar)
    tutan = sum(1 for x in kayitlar if x["tuttu"])
    net_kar = kasa_anlik - baslangic_kasa
    ozet = {
        "toplam": toplam,
        "tutan": tutan,
        "kayip": toplam - tutan,
        "isabet": round((tutan / toplam) * 100.0, 1) if toplam else 0.0,
        "son_kasa": round(kasa_anlik, 1),
        "net_kar": round(net_kar, 1),
        "roi_pct": round((net_kar / max(baslangic_kasa, 1e-6)) * 100.0, 1),
        "yield_pct": round((net_kar / max(toplam_yatirilan, 1e-6)) * 100.0, 2) if toplam_yatirilan > 0 else 0.0,
        "toplam_yatirilan": round(toplam_yatirilan, 1),
        "max_drawdown_pct": round(max_drawdown, 1),
        "model_logloss": round(float(np.mean(ms_ll_list)), 4) if ms_ll_list else None,
        "piyasa_logloss": round(float(np.mean(mkt_ms_ll_list)), 4) if mkt_ms_ll_list else None,
        "ort_clv_pct": round(float(np.mean(clv_list)), 2) if clv_list else None,
    }
    return kayitlar, ozet
