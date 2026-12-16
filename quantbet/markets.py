"""Genişletilmiş piyasalar: Asya Handikap, ek Alt/Üst, Takım Golleri, İlk Yarı, Korner/Kart ve Skor Matrisi."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import poisson


def _adil_oran(olasilik: float) -> float:
    return round(1.0 / max(float(olasilik), 1e-6), 2)


def asya_handikap_sonuc(matris: np.ndarray, ev_handikap: float) -> dict[str, float]:
    """
    Ev sahibi bakış açısından Asya Handikap (tam, yarım ve çeyrek çizgiler) olasılıklarını hesaplar.
    Döndürür: ev_kazan, iade (push), dep_kazan, ev_efektif_p, ev_adil, dep_adil.
    """
    r_idx, c_idx = np.indices(matris.shape)
    gol_fark = (r_idx - c_idx).astype(float)

    # Çeyrek handikaplar (ör. -0.25 -> 0.0 ve -0.50'nin yarı yarıya bölünmüş hali)
    iki_kat = round(ev_handikap * 4)
    if iki_kat % 2 != 0:
        alt_cizgi = (iki_kat - 1) / 4.0
        ust_cizgi = (iki_kat + 1) / 4.0
        s1 = asya_handikap_sonuc(matris, alt_cizgi)
        s2 = asya_handikap_sonuc(matris, ust_cizgi)
        ev_kaz = 0.5 * (s1["ev_kazan"] + s2["ev_kazan"])
        iade = 0.5 * (s1["iade"] + s2["iade"])
        dep_kaz = 0.5 * (s1["dep_kazan"] + s2["dep_kazan"])
    else:
        efektif_fark = gol_fark + float(ev_handikap)
        ev_kaz = float(np.sum(matris[efektif_fark > 1e-9]))
        iade = float(np.sum(matris[np.abs(efektif_fark) <= 1e-9]))
        dep_kaz = float(np.sum(matris[efektif_fark < -1e-9]))

    karar_toplam = max(ev_kaz + dep_kaz, 1e-6)
    ev_kosullu = ev_kaz / karar_toplam
    dep_kosullu = dep_kaz / karar_toplam
    return {
        "handikap": float(ev_handikap),
        "ev_kazan": round(ev_kaz, 4),
        "iade": round(iade, 4),
        "dep_kazan": round(dep_kaz, 4),
        "ev_efektif_p": round(ev_kosullu, 4),
        "dep_efektif_p": round(dep_kosullu, 4),
        "ev_adil": _adil_oran(ev_kosullu),
        "dep_adil": _adil_oran(dep_kosullu),
    }


def genisletilmis_piyasalar_hesapla(
    matris: np.ndarray,
    ev_xg: float,
    dep_xg: float,
    iy_ev_oran: float = 0.44,
    iy_dep_oran: float = 0.43,
) -> dict[str, Any]:
    """
    10x10 Dixon-Coles matrisinden Asya Handikap, 1.5/2.5/3.5 Alt-Üst, Takım Golleri,
    İlk Yarı (İY) ve 0-5 x 0-5 Skor Isı Haritası olasılıklarını üretir.
    """
    r_idx, c_idx = np.indices(matris.shape)
    toplam_gol = r_idx + c_idx

    # Ek Alt/Üst baremleri
    alt15 = float(np.sum(matris[toplam_gol <= 1]))
    ust15 = float(1.0 - alt15)
    alt25 = float(np.sum(matris[toplam_gol <= 2]))
    ust25 = float(1.0 - alt25)
    alt35 = float(np.sum(matris[toplam_gol <= 3]))
    ust35 = float(1.0 - alt35)

    # Takım gol baremleri
    ev_05_ust = float(np.sum(matris[1:, :]))
    ev_15_ust = float(np.sum(matris[2:, :]))
    dep_05_ust = float(np.sum(matris[:, 1:]))
    dep_15_ust = float(np.sum(matris[:, 2:]))

    # Asya Handikap tablosu (DNB ve ana çizgiler)
    ah_cizgiler = [-1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
    asya_handikap = [asya_handikap_sonuc(matris, h) for h in ah_cizgiler]

    # İlk Yarı (İY) Poisson modeli (ampirik İY gol payı ile)
    iy_ev_xg = max(0.08, float(ev_xg) * float(np.clip(iy_ev_oran, 0.35, 0.52)))
    iy_dep_xg = max(0.08, float(dep_xg) * float(np.clip(iy_dep_oran, 0.35, 0.52)))
    ks = np.arange(6)
    iy_mat = np.outer(poisson.pmf(ks, iy_ev_xg), poisson.pmf(ks, iy_dep_xg))
    iy_sum = float(np.sum(iy_mat))
    if iy_sum > 0:
        iy_mat /= iy_sum

    iy_1 = float(np.sum(np.tril(iy_mat, -1)))
    iy_x = float(np.sum(np.diag(iy_mat)))
    iy_2 = float(np.sum(np.triu(iy_mat, 1)))
    iy_r, iy_c = np.indices(iy_mat.shape)
    iy_05_ust = float(1.0 - iy_mat[0, 0])
    iy_15_ust = float(np.sum(iy_mat[(iy_r + iy_c) >= 2]))

    # 0..5 x 0..5 Skor ısı haritası (yüzde cinsinden)
    limit = min(6, matris.shape[0])
    heatmap = np.round(matris[:limit, :limit] * 100.0, 2)

    return {
        "alt_ust": {
            "1.5 ÜST": {"p": ust15, "adil": _adil_oran(ust15)},
            "1.5 ALT": {"p": alt15, "adil": _adil_oran(alt15)},
            "2.5 ÜST": {"p": ust25, "adil": _adil_oran(ust25)},
            "2.5 ALT": {"p": alt25, "adil": _adil_oran(alt25)},
            "3.5 ÜST": {"p": ust35, "adil": _adil_oran(ust35)},
            "3.5 ALT": {"p": alt35, "adil": _adil_oran(alt35)},
        },
        "takim_gol": {
            "Ev 0.5 ÜST": {"p": ev_05_ust, "adil": _adil_oran(ev_05_ust)},
            "Ev 1.5 ÜST": {"p": ev_15_ust, "adil": _adil_oran(ev_15_ust)},
            "Dep 0.5 ÜST": {"p": dep_05_ust, "adil": _adil_oran(dep_05_ust)},
            "Dep 1.5 ÜST": {"p": dep_15_ust, "adil": _adil_oran(dep_15_ust)},
        },
        "asya_handikap": asya_handikap,
        "ilk_yari": {
            "ev_xg": round(iy_ev_xg, 2),
            "dep_xg": round(iy_dep_xg, 2),
            "iy_1": iy_1,
            "iy_x": iy_x,
            "iy_2": iy_2,
            "iy_1_adil": _adil_oran(iy_1),
            "iy_x_adil": _adil_oran(iy_x),
            "iy_2_adil": _adil_oran(iy_2),
            "iy_05_ust": iy_05_ust,
            "iy_05_adil": _adil_oran(iy_05_ust),
            "iy_15_ust": iy_15_ust,
            "iy_15_adil": _adil_oran(iy_15_ust),
        },
        "skor_heatmap": heatmap,
    }


def lig_iy_gol_payi_hesapla(df_lig: pd.DataFrame) -> tuple[float, float]:
    """Ligin tarihsel verisinden ev/deplasman ilk yarı gol oranını çıkarır."""
    if df_lig.empty or not {"HTHG", "HTAG", "FTHG", "FTAG"}.issubset(df_lig.columns):
        return 0.44, 0.43
    valid = df_lig.dropna(subset=["HTHG", "HTAG", "FTHG", "FTAG"])
    if len(valid) < 30:
        return 0.44, 0.43
    ev_pay = float(valid["HTHG"].sum()) / max(float(valid["FTHG"].sum()), 1.0)
    dep_pay = float(valid["HTAG"].sum()) / max(float(valid["FTAG"].sum()), 1.0)
    return float(np.clip(ev_pay, 0.36, 0.50)), float(np.clip(dep_pay, 0.36, 0.50))


def korner_ve_kart_tahmini(
    df_lig: pd.DataFrame,
    ev_takim: str,
    dep_takim: str,
    decay_gun: float = 0.004,
) -> dict[str, Any]:
    """
    Mevcut ücretsiz Football-Data CSV'lerindeki HC/AC (korner) ve HY/AY/HR/AR (kart)
    sütunlarıyla maç bazlı beklenen korner, korner Alt/Üst ve beklenen kart tahmini üretir.
    """
    sonuc: dict[str, Any] = {
        "korner_mevcut": False,
        "kart_mevcut": False,
    }
    if df_lig.empty or "Tarih" not in df_lig.columns:
        return sonuc

    son_tarih = df_lig["Tarih"].max()
    gun = (son_tarih - df_lig["Tarih"]).dt.days.to_numpy(dtype=float)
    w_all = np.exp(-decay_gun * np.maximum(gun, 0.0))

    # Korner modeli
    if {"HC", "AC"}.issubset(df_lig.columns):
        hc = df_lig["HC"].to_numpy(dtype=float)
        ac = df_lig["AC"].to_numpy(dtype=float)
        valid_c = ~np.isnan(hc) & ~np.isnan(ac)
        if np.sum(valid_c) >= 30:
            w_c = w_all[valid_c]
            lig_ev_c = float(np.sum(hc[valid_c] * w_c) / max(np.sum(w_c), 1e-9))
            lig_dep_c = float(np.sum(ac[valid_c] * w_c) / max(np.sum(w_c), 1e-9))

            m_ev = valid_c & (df_lig["HomeTeam"].to_numpy() == ev_takim)
            m_dep = valid_c & (df_lig["AwayTeam"].to_numpy() == dep_takim)
            prior = 6.0

            ev_att_c = (float(np.sum(hc[m_ev] * w_all[m_ev])) + prior * lig_ev_c) / (float(np.sum(w_all[m_ev])) + prior)
            ev_con_c = (float(np.sum(ac[m_ev] * w_all[m_ev])) + prior * lig_dep_c) / (float(np.sum(w_all[m_ev])) + prior)
            dep_att_c = (float(np.sum(ac[m_dep] * w_all[m_dep])) + prior * lig_dep_c) / (float(np.sum(w_all[m_dep])) + prior)
            dep_con_c = (float(np.sum(hc[m_dep] * w_all[m_dep])) + prior * lig_ev_c) / (float(np.sum(w_all[m_dep])) + prior)

            bek_ev_c = float(np.clip(0.55 * ev_att_c + 0.45 * dep_con_c, 2.0, 9.5))
            bek_dep_c = float(np.clip(0.55 * dep_att_c + 0.45 * ev_con_c, 1.5, 8.5))
            bek_top_c = bek_ev_c + bek_dep_c

            p_85 = float(1.0 - poisson.cdf(8, bek_top_c))
            p_95 = float(1.0 - poisson.cdf(9, bek_top_c))
            p_105 = float(1.0 - poisson.cdf(10, bek_top_c))

            sonuc.update({
                "korner_mevcut": True,
                "bek_ev_korner": round(bek_ev_c, 2),
                "bek_dep_korner": round(bek_dep_c, 2),
                "bek_toplam_korner": round(bek_top_c, 2),
                "korner_85_ust": round(p_85, 4),
                "korner_95_ust": round(p_95, 4),
                "korner_105_ust": round(p_105, 4),
                "korner_95_adil": _adil_oran(p_95),
            })

    # Kart modeli (sarı kart + kırmızı kart)
    if {"HY", "AY"}.issubset(df_lig.columns):
        hy = df_lig["HY"].to_numpy(dtype=float)
        ay = df_lig["AY"].to_numpy(dtype=float)
        hr = df_lig["HR"].fillna(0).to_numpy(dtype=float) if "HR" in df_lig.columns else np.zeros(len(df_lig))
        ar = df_lig["AR"].fillna(0).to_numpy(dtype=float) if "AR" in df_lig.columns else np.zeros(len(df_lig))
        valid_k = ~np.isnan(hy) & ~np.isnan(ay)
        if np.sum(valid_k) >= 30:
            tot_k = hy + ay + hr + ar
            w_k = w_all[valid_k]
            lig_ort_k = float(np.sum(tot_k[valid_k] * w_k) / max(np.sum(w_k), 1e-9))

            m_ev = valid_k & (df_lig["HomeTeam"].to_numpy() == ev_takim)
            m_dep = valid_k & (df_lig["AwayTeam"].to_numpy() == dep_takim)
            prior = 6.0

            ev_k = (float(np.sum(tot_k[m_ev] * w_all[m_ev])) + prior * lig_ort_k) / (float(np.sum(w_all[m_ev])) + prior)
            dep_k = (float(np.sum(tot_k[m_dep] * w_all[m_dep])) + prior * lig_ort_k) / (float(np.sum(w_all[m_dep])) + prior)
            bek_kart = float(np.clip(0.50 * ev_k + 0.50 * dep_k, 1.8, 7.5))

            p_35_k = float(1.0 - poisson.cdf(3, bek_kart))
            p_45_k = float(1.0 - poisson.cdf(4, bek_kart))

            sonuc.update({
                "kart_mevcut": True,
                "bek_toplam_kart": round(bek_kart, 2),
                "kart_35_ust": round(p_35_k, 4),
                "kart_45_ust": round(p_45_k, 4),
                "kart_35_adil": _adil_oran(p_35_k),
                "kart_45_adil": _adil_oran(p_45_k),
            })

    return sonuc
