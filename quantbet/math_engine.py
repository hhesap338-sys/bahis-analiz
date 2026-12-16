"""Kantitatif futbol modelleme ve bahis risk yönetimi çekirdeği (Single Source of Truth)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import poisson

from quantbet.config import LIG_KALITE_CARPANI

MAX_GOL_MATRIS = 10


def buro_marji_hesapla(oranlar: Sequence[float]) -> float | None:
    """Verilen oran setinin büro marjını (overround / vig %) döndürür."""
    arr = np.asarray(oranlar, dtype=float)
    if arr.size == 0 or np.any(np.isnan(arr)) or np.any(arr <= 1.0):
        return None
    return float((np.sum(1.0 / arr) - 1.0) * 100.0)


def power_devig(oranlar: Sequence[float]) -> np.ndarray | None:
    """Favorite-longshot bias düzeltmeli Power Devig yöntemi."""
    arr = np.asarray(oranlar, dtype=float)
    if arr.size == 0 or np.any(np.isnan(arr)) or np.any(arr <= 1.0):
        return None
    inv = 1.0 / arr
    inv_sum = float(np.sum(inv))
    if inv_sum <= 1.0:
        return inv / inv_sum
    try:
        k = brentq(lambda x: float(np.sum(inv ** x)) - 1.0, 0.5, 5.0, maxiter=60)
        probs = inv ** k
        return probs / float(np.sum(probs))
    except (ValueError, RuntimeError):
        return inv / inv_sum


def winsorize_gol(seri: Any, tavan: float = 3.0, asim_agirlik: float = 0.50) -> np.ndarray:
    """Uç skor kırpması: tavan üstündeki çöp dakika gol/xG katkısını yumuşatır."""
    arr = np.asarray(seri, dtype=float)
    return np.where(arr > tavan, tavan + (arr - tavan) * asim_agirlik, arr)


def sicaklik_kalibre_et(probs: Sequence[float], sicaklik: float = 1.0) -> np.ndarray:
    """Olasılık Sıcaklık Kalibrasyonu (Temperature Scaling): p_i' ~ p_i^(1/T)."""
    arr = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0)
    t = float(np.clip(sicaklik, 0.65, 1.65))
    scaled = arr ** (1.0 / t)
    return scaled / float(np.sum(scaled))


def pi_rating_hesapla(
    df: pd.DataFrame,
    lr: float = 0.055,
    gamma: float = 0.70,
    sezon_regresyon: float = 0.25,
) -> dict[str, tuple[float, float]]:
    """
    Constantinou & Fenton yaklaşımlı Ev/Deplasman ayrımlı Pi-Rating.
    Sezon geçişlerinde mean-reversion uygular (eski sezon formunun yapışmasını önler).
    """
    if df.empty:
        return {}

    r_ev: dict[str, float] = {}
    r_dep: dict[str, float] = {}
    c_scale = 3.0
    has_sezon = "Sezon" in df.columns
    has_tarih = "Tarih" in df.columns
    onceki_sezon: Any = None
    onceki_tarih: Any = None

    for row in df.itertuples():
        yeni_sezon_gecisi = False
        if has_sezon:
            sez = getattr(row, "Sezon", None)
            if onceki_sezon is not None and sez is not None and sez != onceki_sezon:
                yeni_sezon_gecisi = True
            onceki_sezon = sez
        elif has_tarih:
            tar = getattr(row, "Tarih", None)
            if onceki_tarih is not None and pd.notna(tar) and pd.notna(onceki_tarih):
                if (tar - onceki_tarih).days > 45:
                    yeni_sezon_gecisi = True
            onceki_tarih = tar

        if yeni_sezon_gecisi and sezon_regresyon > 0.0:
            koruma = 1.0 - sezon_regresyon
            for k in list(r_ev.keys()):
                r_ev[k] *= koruma
            for k in list(r_dep.keys()):
                r_dep[k] *= koruma

        ev, dep = row.HomeTeam, row.AwayTeam
        hg, ag = float(row.FTHG), float(row.FTAG)
        re_val = r_ev.get(ev, 0.0)
        rd_val = r_dep.get(dep, 0.0)

        bek_fark = (10.0 ** (abs(re_val) / c_scale) - 1.0) * (1.0 if re_val >= 0 else -1.0) - (
            (10.0 ** (abs(rd_val) / c_scale) - 1.0) * (1.0 if rd_val >= 0 else -1.0)
        )
        gercek_fark = float(np.clip(hg - ag, -4.0, 4.0))
        hata = gercek_fark - bek_fark
        psi = c_scale * np.log10(1.0 + abs(hata)) * (1.0 if hata >= 0 else -1.0)

        yeni_re = re_val + lr * psi
        r_ev[ev] = yeni_re
        r_dep[ev] = r_dep.get(ev, 0.0) + lr * gamma * (yeni_re - re_val)

        yeni_rd = rd_val - lr * psi
        r_dep[dep] = yeni_rd
        r_ev[dep] = r_ev.get(dep, 0.0) + lr * gamma * (yeni_rd - rd_val)

    takimlar = set(r_ev.keys()).union(set(r_dep.keys()))
    return {t: (float(r_ev.get(t, 0.0)), float(r_dep.get(t, 0.0))) for t in takimlar}


def pi_rating_olasilik(ev_rating: float, dep_rating: float, ev_avantaj: float = 0.22) -> tuple[float, float, float]:
    """Pi-Rating farkından 1-X-2 olasılık dağılımı (Ordered Logistic yaklaşımı)."""
    fark = (ev_rating - dep_rating) + ev_avantaj
    px = float(np.clip(0.29 * np.exp(-0.45 * (fark ** 2)), 0.14, 0.34))
    p_ev_kosullu = 1.0 / (1.0 + np.exp(-1.15 * fark))
    p1 = (1.0 - px) * p_ev_kosullu
    p2 = (1.0 - px) * (1.0 - p_ev_kosullu)
    return float(p1), float(px), float(p2)


def iteratif_katsayi_hesapla(
    df: pd.DataFrame,
    decay_gun: float = 0.0036,
    prior_mac: float = 7.0,
    xg_payi: float = 0.55,
    iterasyon: int = 16,
) -> tuple[float, float, dict[str, tuple[float, float, float, float]]]:
    """
    Vektörleştirilmiş (np.bincount) İteratif Hücum/Savunma Güç Motoru.
    Game-state düzeltmesi, winsorization, kırmızı kart gürültü filtresi ve takvim günü decay uygular.
    """
    if df.empty:
        return 1.45, 1.15, {}

    fthg = df["FTHG"].to_numpy(dtype=float)
    ftag = df["FTAG"].to_numpy(dtype=float)
    n_mac = len(df)
    hthg = df["HTHG"].to_numpy(dtype=float) if "HTHG" in df.columns else np.full(n_mac, np.nan)
    htag = df["HTAG"].to_numpy(dtype=float) if "HTAG" in df.columns else np.full(n_mac, np.nan)
    hs = df["HS"].to_numpy(dtype=float) if "HS" in df.columns else np.full(n_mac, np.nan)
    as_ = df["AS"].to_numpy(dtype=float) if "AS" in df.columns else np.full(n_mac, np.nan)
    hst = df["HST"].to_numpy(dtype=float) if "HST" in df.columns else np.full(n_mac, np.nan)
    ast = df["AST"].to_numpy(dtype=float) if "AST" in df.columns else np.full(n_mac, np.nan)
    hc = df["HC"].to_numpy(dtype=float) if "HC" in df.columns else np.full(n_mac, np.nan)
    ac = df["AC"].to_numpy(dtype=float) if "AC" in df.columns else np.full(n_mac, np.nan)
    hr = df["HR"].fillna(0).to_numpy(dtype=float) if "HR" in df.columns else np.zeros(n_mac, dtype=float)
    ar = df["AR"].fillna(0).to_numpy(dtype=float) if "AR" in df.columns else np.zeros(n_mac, dtype=float)

    # Gerçek takvim gününe göre decay + Kırmızı kart gürültü filtresi
    son_tarih = df["Tarih"].max()
    gun_farki = (son_tarih - df["Tarih"]).dt.days.to_numpy(dtype=float)
    w = np.exp(-decay_gun * np.maximum(gun_farki, 0.0))
    w = np.where((hr + ar) > 0, w * 0.50, w)

    has_stats = (
        ~np.isnan(hst) & ~np.isnan(hs) & ~np.isnan(hc)
        & ~np.isnan(ast) & ~np.isnan(as_) & ~np.isnan(ac)
    )
    raw_ev = 0.72 * hst + 0.18 * np.maximum(hs - hst, 0.0) + 0.10 * hc
    raw_dep = 0.72 * ast + 0.18 * np.maximum(as_ - ast, 0.0) + 0.10 * ac

    if np.any(has_stats):
        w_st = w[has_stats]
        w_st_sum = max(float(np.sum(w_st)), 1e-9)
        ev_olcek = (float(np.sum(fthg[has_stats] * w_st)) / w_st_sum) / max(
            float(np.sum(raw_ev[has_stats] * w_st)) / w_st_sum, 1e-6
        )
        dep_olcek = (float(np.sum(ftag[has_stats] * w_st)) / w_st_sum) / max(
            float(np.sum(raw_dep[has_stats] * w_st)) / w_st_sum, 1e-6
        )
        xg_ev = np.where(has_stats, raw_ev * ev_olcek, fthg)
        xg_dep = np.where(has_stats, raw_dep * dep_olcek, ftag)
    else:
        xg_ev, xg_dep = fthg, ftag

    # İlk yarı skor durumu (Game-State) düzeltmesi
    has_ht = ~np.isnan(hthg) & ~np.isnan(htag)
    kopuk_mac = has_ht & (np.abs(hthg - htag) >= 2.0)
    ef_xg_payi = np.where(kopuk_mac, xg_payi * 0.50, xg_payi)

    # Uç skor kırpması (Winsorization)
    ef_ev = winsorize_gol((1.0 - ef_xg_payi) * fthg + ef_xg_payi * xg_ev)
    ef_dep = winsorize_gol((1.0 - ef_xg_payi) * ftag + ef_xg_payi * xg_dep)

    w_sum = max(float(np.sum(w)), 1e-9)
    ort_ev = float(np.sum(ef_ev * w) / w_sum)
    ort_dep = float(np.sum(ef_dep * w) / w_sum)

    h_arr = df["HomeTeam"].to_numpy()
    a_arr = df["AwayTeam"].to_numpy()
    takimlar = sorted(set(h_arr).union(set(a_arr)))
    t_idx = {t: i for i, t in enumerate(takimlar)}
    h_i = np.fromiter((t_idx[t] for t in h_arr), dtype=np.intp, count=n_mac)
    a_i = np.fromiter((t_idx[t] for t in a_arr), dtype=np.intp, count=n_mac)
    n_t = len(takimlar)

    we = np.bincount(h_i, weights=w, minlength=n_t)
    wd = np.bincount(a_i, weights=w, minlength=n_t)
    has_ev = we > 0.0
    has_dep = wd > 0.0

    sum_w_ef_ev_h = np.bincount(h_i, weights=w * ef_ev, minlength=n_t)
    sum_w_ef_dep_h = np.bincount(h_i, weights=w * ef_dep, minlength=n_t)
    sum_w_ef_dep_a = np.bincount(a_i, weights=w * ef_dep, minlength=n_t)
    sum_w_ef_ev_a = np.bincount(a_i, weights=w * ef_ev, minlength=n_t)

    prior_ev = prior_mac * ort_ev
    prior_dep = prior_mac * ort_dep

    ev_h = np.ones(n_t, dtype=float)
    ev_s = np.ones(n_t, dtype=float)
    dep_h = np.ones(n_t, dtype=float)
    dep_s = np.ones(n_t, dtype=float)

    for _ in range(iterasyon):
        bek_ev_h = np.bincount(h_i, weights=w * ort_ev * dep_s[a_i], minlength=n_t)
        bek_ev_s = np.bincount(h_i, weights=w * ort_dep * dep_h[a_i], minlength=n_t)
        bek_dep_h = np.bincount(a_i, weights=w * ort_dep * ev_s[h_i], minlength=n_t)
        bek_dep_s = np.bincount(a_i, weights=w * ort_ev * ev_h[h_i], minlength=n_t)

        y_ev_h = np.where(has_ev, (sum_w_ef_ev_h + prior_ev) / np.maximum(bek_ev_h + prior_ev, 1e-9), 1.0)
        y_ev_s = np.where(has_ev, (sum_w_ef_dep_h + prior_dep) / np.maximum(bek_ev_s + prior_dep, 1e-9), 1.0)
        y_dep_h = np.where(has_dep, (sum_w_ef_dep_a + prior_dep) / np.maximum(bek_dep_h + prior_dep, 1e-9), 1.0)
        y_dep_s = np.where(has_dep, (sum_w_ef_ev_a + prior_ev) / np.maximum(bek_dep_s + prior_ev, 1e-9), 1.0)

        ev_h = np.clip(y_ev_h / max(float(np.mean(y_ev_h)), 1e-9), 0.40, 2.50)
        ev_s = np.clip(y_ev_s / max(float(np.mean(y_ev_s)), 1e-9), 0.40, 2.50)
        dep_h = np.clip(y_dep_h / max(float(np.mean(y_dep_h)), 1e-9), 0.40, 2.50)
        dep_s = np.clip(y_dep_s / max(float(np.mean(y_dep_s)), 1e-9), 0.40, 2.50)

    kats = {
        t: (float(ev_h[i]), float(ev_s[i]), float(dep_h[i]), float(dep_s[i]))
        for t, i in t_idx.items()
    }
    return ort_ev, ort_dep, kats


def dixon_coles_matrisi(ev_xg: float, dep_xg: float, rho: float, max_gol: int = MAX_GOL_MATRIS) -> np.ndarray:
    """Dixon-Coles düşük skor düzeltmeli Bivariate Poisson olasılık matrisi (0..max_gol-1)."""
    ks = np.arange(max_gol)
    ev_p = poisson.pmf(ks, ev_xg)
    dep_p = poisson.pmf(ks, dep_xg)
    matris = np.outer(ev_p, dep_p)
    matris[0, 0] = max(0.0, matris[0, 0] * (1.0 - ev_xg * dep_xg * rho))
    matris[0, 1] = max(0.0, matris[0, 1] * (1.0 + ev_xg * rho))
    matris[1, 0] = max(0.0, matris[1, 0] * (1.0 + dep_xg * rho))
    matris[1, 1] = max(0.0, matris[1, 1] * (1.0 - rho))
    toplam = float(np.sum(matris))
    if toplam > 0.0:
        matris /= toplam
    return matris


def hibrit_olasilik_hesapla(
    ev_xg: float,
    dep_xg: float,
    rho: float,
    piyasa_payi: float,
    sharp_o1: float,
    sharp_ox: float,
    sharp_o2: float,
    sharp_oust: float,
    sharp_oalt: float,
    ev_pi: float = 0.0,
    dep_pi: float = 0.0,
    pi_payi: float = 0.18,
    sicaklik: float = 1.00,
    okg_var: float = np.nan,
    okg_yok: float = np.nan,
    max_gol: int = MAX_GOL_MATRIS,
) -> dict[str, Any]:
    """Dixon-Coles Poisson + Pi-Rating + Power Devig Sharp Çıpalama + Sıcaklık Kalibrasyonu."""
    matris = dixon_coles_matrisi(ev_xg, dep_xg, rho, max_gol=max_gol)

    ms1 = float(np.sum(np.tril(matris, -1)))
    msx = float(np.sum(np.diag(matris)))
    ms2 = float(np.sum(np.triu(matris, 1)))

    r_idx, c_idx = np.indices(matris.shape)
    alt25 = float(np.sum(matris[(r_idx + c_idx) < 3]))
    ust25 = float(1.0 - alt25)
    kg_var_ham = float(np.sum(matris[1:, 1:]))
    kg_yok_ham = float(1.0 - kg_var_ham)

    flat_idx = np.argsort(matris.ravel())[::-1][:3]
    top3_skor = [
        (f"{int(idx // max_gol)}-{int(idx % max_gol)}", float(matris.ravel()[idx]) * 100.0)
        for idx in flat_idx
    ]

    # Pi-Rating Hibrit Katmanı
    pi1, pix, pi2 = pi_rating_olasilik(ev_pi, dep_pi)
    hib_1 = (1.0 - pi_payi) * ms1 + pi_payi * pi1
    hib_x = (1.0 - pi_payi) * msx + pi_payi * pix
    hib_2 = (1.0 - pi_payi) * ms2 + pi_payi * pi2

    # Power Devig ile Sharp Büro Çıpalama (MS)
    pd_ms = power_devig([sharp_o1, sharp_ox, sharp_o2])
    if pd_ms is not None:
        p1 = (1.0 - piyasa_payi) * hib_1 + piyasa_payi * float(pd_ms[0])
        px = (1.0 - piyasa_payi) * hib_x + piyasa_payi * float(pd_ms[1])
        p2 = (1.0 - piyasa_payi) * hib_2 + piyasa_payi * float(pd_ms[2])
    else:
        p1, px, p2 = hib_1, hib_x, hib_2

    p1, px, p2 = sicaklik_kalibre_et([p1, px, p2], sicaklik=sicaklik)

    # 2.5 Alt/Üst
    pust, palt = ust25, alt25
    if not pd.isna(sharp_oust) and not pd.isna(sharp_oalt) and sharp_oust > 1.0 and sharp_oalt > 1.0:
        pd_au = power_devig([sharp_oust, sharp_oalt])
        if pd_au is not None:
            pust = (1.0 - piyasa_payi) * ust25 + piyasa_payi * float(pd_au[0])
            palt = (1.0 - piyasa_payi) * alt25 + piyasa_payi * float(pd_au[1])
    pust, palt = sicaklik_kalibre_et([pust, palt], sicaklik=sicaklik)

    # KG Var / Yok
    pkg_var, pkg_yok = kg_var_ham, kg_yok_ham
    if not pd.isna(okg_var) and not pd.isna(okg_yok) and okg_var > 1.0 and okg_yok > 1.0:
        pd_kg = power_devig([okg_var, okg_yok])
        if pd_kg is not None:
            pkg_var = (1.0 - piyasa_payi) * kg_var_ham + piyasa_payi * float(pd_kg[0])
            pkg_yok = (1.0 - piyasa_payi) * kg_yok_ham + piyasa_payi * float(pd_kg[1])

    return {
        "p1": float(p1),
        "px": float(px),
        "p2": float(p2),
        "pust": float(pust),
        "palt": float(palt),
        "pkg_var": float(pkg_var),
        "pkg_yok": float(pkg_yok),
        "cs_1x": float(p1 + px),
        "cs_x2": float(px + p2),
        "cs_12": float(p1 + p2),
        "top3_skor": top3_skor,
        "pd_ms": pd_ms,
        "dc_ms1": float(ms1),
        "dc_msx": float(msx),
        "dc_ms2": float(ms2),
        "matris": matris,
    }


def iskonto_uygula(oran: float, iskonto_pct: float) -> float:
    """Avrupa büro oranlarına tahmini İddaa marj iskontosu uygular."""
    if pd.isna(oran) or oran <= 1.0 or iskonto_pct <= 0:
        return oran
    return max(1.01, float(oran) * (1.0 - float(iskonto_pct) / 100.0))


def kelly_bahis_hesapla(
    kasa: float,
    deger: float,
    oran: float,
    kelly_guven_carpani: float = 1.0,
    kelly_carpan: float = 0.25,
    max_tek_bahis_oran: float = 0.025,
    min_bahis_tl: float = 10.0,
) -> float:
    """
    Çeyrek Kelly kriteriyle bahis tutarı hesaplar.
    Kasa küçük olsa bile max_tek_bahis_oran (%2.5) tavanını asla aşmaz.
    """
    if kasa <= 0.0 or deger <= 0.0 or oran <= 1.0:
        return 0.0
    guven = float(np.clip(kelly_guven_carpani, 0.25, 1.0))
    tavan_tl = kasa * max_tek_bahis_oran * guven
    ham_tl = kasa * kelly_carpan * (deger / max(oran - 1.0, 1e-6)) * guven
    alt_sinir = min(min_bahis_tl, tavan_tl)
    return float(min(tavan_tl, max(alt_sinir, ham_tl)))


def portfoy_risk_olcekle(
    oyna_listesi: list[dict[str, Any]],
    kasa: float,
    max_toplam_risk_oran: float = 0.12,
) -> tuple[list[dict[str, Any]], bool, float]:
    """
    Aynı bültendeki toplam önerilen bahis kasanın %max_toplam_risk_oran'ını aşarsa
    tüm önerileri oransal olarak küçültür (portföy maruziyet koruması).
    """
    if not oyna_listesi or kasa <= 0.0:
        return oyna_listesi, False, 1.0

    toplam_bahis = sum(float(x["karar"]["bahis_tl"]) for x in oyna_listesi if x.get("karar"))
    max_izin = kasa * max_toplam_risk_oran
    if toplam_bahis <= max_izin or toplam_bahis <= 0.0:
        return oyna_listesi, False, 1.0

    olcek = max_izin / toplam_bahis
    for item in oyna_listesi:
        if item.get("karar"):
            yeni_tutar = float(item["karar"]["bahis_tl"]) * olcek
            item["karar"]["bahis_tl"] = yeni_tutar
            item["bahis_tl"] = round(yeni_tutar, 1)
    return oyna_listesi, True, float(olcek)


def dinlenme_gunu_hesapla(tarih: pd.Timestamp, son_mac_tarihi: pd.Timestamp | None) -> float:
    """Takımın son maçından bu yana geçen dinlenme gününü güvenli aralıkta döndürür."""
    if son_mac_tarihi is None or pd.isna(tarih) or pd.isna(son_mac_tarihi):
        return 7.0
    gun = (tarih - son_mac_tarihi).days
    if gun <= 0:
        return 7.0
    return float(np.clip(gun, 3, 14))


def mac_analiz_motoru(
    org_kod: str,
    ev_takim: str,
    dep_takim: str,
    tarih: pd.Timestamp,
    o1: float,
    ox: float,
    o2: float,
    oust: float,
    oalt: float,
    tum_organizasyonlar: dict[str, dict[str, Any]],
    lig_modelleri: dict[str, tuple[float, float, dict[str, tuple[float, float, float, float]]]],
    lig_pi_haritasi: dict[str, dict[str, tuple[float, float]]],
    avrupa_takim_indeksi: dict[str, dict[str, Any]],
    son_mac_haritasi: dict[str, dict[str, pd.Timestamp]],
    son5_form_haritasi: dict[str, dict[str, list[str]]],
    kasa: float,
    sharp_o1: float | None = None,
    sharp_ox: float | None = None,
    sharp_o2: float | None = None,
    sharp_oust: float | None = None,
    sharp_oalt: float | None = None,
    sharp_kaynak: str = "Piyasa",
    belirsizlik: float = 0.0,
    okg_var: float = np.nan,
    okg_yok: float = np.nan,
    iddaa_iskonto_pct: float = 0.0,
    ev_eslesti: bool = True,
    dep_eslesti: bool = True,
    eksik_veri_engelle: bool = True,
    dinamik_lig_kalite: dict[str, float] | None = None,
    clubelo_haritasi: dict[str, float] | None = None,
    understat_haritasi: dict[str, dict[str, dict[str, float]]] | None = None,
    sakatlik_haritasi: dict[str, dict[str, Any]] | None = None,
    manuel_ev_etki_pct: float = 0.0,
    manuel_dep_etki_pct: float = 0.0,
    oran_hareketi: dict[str, Any] | None = None,
    meta_model: Any | None = None,
    puan_tablosu: pd.DataFrame | None = None,
    iy_gol_payi: tuple[float, float] = (0.44, 0.43),
) -> dict[str, Any]:
    """Tek bir lig veya UEFA maçı için xG, hibrit olasılık, dış sinyaller, ML Meta-Model ve Kelly kararı üretir."""
    from quantbet.context_analytics import motivasyon_analizi
    from quantbet.external_data import clubelo_takim_bul, elo_mac_olasilik, sakatlik_etkisi_hesapla
    from quantbet.line_movement import steam_uyum_kontrolu
    from quantbet.markets import genisletilmis_piyasalar_hesapla
    from quantbet.meta_model import meta_ozellik_vektoru

    ayar = tum_organizasyonlar[org_kod]
    rho = float(ayar["rho"])
    pi_payi = float(ayar.get("pi_payi", 0.18))
    sicaklik = float(ayar.get("sicaklik", 1.00))
    yorgunluk_katsayi = 0.015
    ek_etiketler: list[str] = []
    veri_notu = f"Hibrit (Poisson+Pi) • {sharp_kaynak}"
    eksik_eslesme = not (ev_eslesti and dep_eslesti)

    ev_form: list[str] = []
    dep_form: list[str] = []
    ev_pi, dep_pi = 0.0, 0.0
    ev_lig_kod: str | None = org_kod if ayar["tip"] == "lig" else None
    dep_lig_kod: str | None = org_kod if ayar["tip"] == "lig" else None

    kalite_sozluk = dinamik_lig_kalite if dinamik_lig_kalite else LIG_KALITE_CARPANI
    ev_elo = clubelo_takim_bul(ev_takim, clubelo_haritasi) if clubelo_haritasi else None
    dep_elo = clubelo_takim_bul(dep_takim, clubelo_haritasi) if clubelo_haritasi else None

    if ayar["tip"] == "lig":
        if org_kod not in lig_modelleri:
            ort_ev, ort_dep, kats = 1.45, 1.15, {}
            eksik_eslesme = True
            veri_notu = "⚠️ Lig Verisi İndirilemedi"
        else:
            ort_ev, ort_dep, kats = lig_modelleri[org_kod]

        pi_map = lig_pi_haritasi.get(org_kod, {})
        ev_pi = pi_map.get(ev_takim, (0.0, 0.0))[0]
        dep_pi = pi_map.get(dep_takim, (0.0, 0.0))[1]
        sm = son_mac_haritasi.get(org_kod, {})
        sf = son5_form_haritasi.get(org_kod, {})
        ev_form = sf.get(ev_takim, [])
        dep_form = sf.get(dep_takim, [])
        d_ev = dinlenme_gunu_hesapla(tarih, sm.get(ev_takim))
        d_dep = dinlenme_gunu_hesapla(tarih, sm.get(dep_takim))
        ev_h, ev_s, _, _ = kats.get(ev_takim, (1.0, 1.0, 1.0, 1.0))
        _, _, dep_h, dep_s = kats.get(dep_takim, (1.0, 1.0, 1.0, 1.0))
        dinlenme_fark = float(np.clip((d_ev - d_dep) * yorgunluk_katsayi, -0.06, 0.06))
        ev_xg = float(np.clip(ev_h * dep_s * ort_ev * (1.0 + dinlenme_fark), 0.25, 4.00))
        dep_xg = float(np.clip(dep_h * ev_s * ort_dep * (1.0 - dinlenme_fark), 0.20, 3.80))
        piyasa_payi = float(ayar["piyasa_payi"])
        if ev_takim not in kats or dep_takim not in kats:
            eksik_eslesme = True
            veri_notu = "⚠️ Eksik Takım Verisi"
    else:
        ev_bilgi = avrupa_takim_indeksi.get(ev_takim)
        dep_bilgi = avrupa_takim_indeksi.get(dep_takim)
        d_ev, d_dep = 7.0, 7.0
        if ev_bilgi:
            ev_lig_kod = ev_bilgi["lig"]
            sm_ev = son_mac_haritasi.get(ev_bilgi["lig"], {})
            ev_form = son5_form_haritasi.get(ev_bilgi["lig"], {}).get(ev_takim, [])
            ev_pi = float(ev_bilgi.get("pi_ev", 0.0))
            d_ev = dinlenme_gunu_hesapla(tarih, sm_ev.get(ev_takim))
        if dep_bilgi:
            dep_lig_kod = dep_bilgi["lig"]
            sm_dep = son_mac_haritasi.get(dep_bilgi["lig"], {})
            dep_form = son5_form_haritasi.get(dep_bilgi["lig"], {}).get(dep_takim, [])
            dep_pi = float(dep_bilgi.get("pi_dep", 0.0))
            d_dep = dinlenme_gunu_hesapla(tarih, sm_dep.get(dep_takim))

        ev_h, ev_s = (ev_bilgi["ev_h"], ev_bilgi["ev_s"]) if ev_bilgi else (1.0, 1.0)
        dep_h, dep_s = (dep_bilgi["dep_h"], dep_bilgi["dep_s"]) if dep_bilgi else (1.0, 1.0)
        q_ev = kalite_sozluk.get(ev_bilgi["lig"], 0.84) if ev_bilgi else 0.84
        q_dep = kalite_sozluk.get(dep_bilgi["lig"], 0.84) if dep_bilgi else 0.84

        ev_pi = ev_pi + (q_ev - 1.0) * 1.6
        dep_pi = dep_pi + (q_dep - 1.0) * 1.6

        # ClubElo varsa UEFA çapraz-lig kalite farkını canlı Elo ile güçlendir
        if ev_elo is not None and dep_elo is not None:
            elo_carpan = float(np.clip(10.0 ** ((ev_elo - dep_elo) / 1400.0), 0.72, 1.40))
            kalite_farki = 0.50 * ((q_ev / q_dep) ** 0.75) + 0.50 * elo_carpan
            ek_etiketler.append("ClubElo")
        else:
            kalite_farki = (q_ev / q_dep) ** 0.75

        dinlenme_fark = float(np.clip((d_ev - d_dep) * yorgunluk_katsayi, -0.05, 0.05))

        ev_xg = float(np.clip(ev_h * dep_s * 1.56 * kalite_farki * (1.0 + dinlenme_fark), 0.35, 3.80))
        dep_xg = float(np.clip(dep_h * ev_s * 1.18 * (1.0 / kalite_farki) * (1.0 - dinlenme_fark), 0.25, 3.50))

        if ev_bilgi and dep_bilgi:
            piyasa_payi = float(ayar["piyasa_payi"])
            veri_notu = f"UEFA Hibrit ({ev_bilgi['lig']} vs {dep_bilgi['lig']}) • {sharp_kaynak}"
        elif ev_bilgi or dep_bilgi:
            piyasa_payi = 0.72
            eksik_eslesme = True
            veri_notu = "⚠️ Kısmi Veri (Piyasa %72)"
        else:
            piyasa_payi = 0.85
            eksik_eslesme = True
            veri_notu = "⚠️ Dış Lig (Piyasa %85)"

    # 1) Understat Gerçek NPxG Harmanlama (Top 5 lig için mevcutsa)
    npxg_kullanildi = False
    if understat_haritasi and ev_lig_kod and dep_lig_kod:
        u_ev = understat_haritasi.get(ev_lig_kod, {}).get(ev_takim)
        u_dep = understat_haritasi.get(dep_lig_kod, {}).get(dep_takim)
        if u_ev and u_dep:
            u_ev_xg = 0.55 * u_ev["ev_npxg_att"] + 0.45 * u_dep["dep_npxg_con"]
            u_dep_xg = 0.55 * u_dep["dep_npxg_att"] + 0.45 * u_ev["ev_npxg_con"]
            ev_xg = float(np.clip(0.60 * ev_xg + 0.40 * u_ev_xg, 0.25, 4.00))
            dep_xg = float(np.clip(0.60 * dep_xg + 0.40 * u_dep_xg, 0.20, 3.80))
            npxg_kullanildi = True
            ek_etiketler.append("NPxG")

    # 2) Sakatlık / Cezalı (API-Football) + Manuel Kadro Etkisi
    ev_sakat_bilgi = sakatlik_haritasi.get(ev_takim) if sakatlik_haritasi else None
    dep_sakat_bilgi = sakatlik_haritasi.get(dep_takim) if sakatlik_haritasi else None
    ev_sakat_sayisi = int(ev_sakat_bilgi["sayisi"]) if ev_sakat_bilgi else 0
    dep_sakat_sayisi = int(dep_sakat_bilgi["sayisi"]) if dep_sakat_bilgi else 0

    if ev_sakat_sayisi >= 2 or dep_sakat_sayisi >= 2:
        eh_c, es_c = sakatlik_etkisi_hesapla(ev_sakat_sayisi)
        dh_c, ds_c = sakatlik_etkisi_hesapla(dep_sakat_sayisi)
        ev_xg = float(np.clip(ev_xg * eh_c * ds_c, 0.25, 4.00))
        dep_xg = float(np.clip(dep_xg * dh_c * es_c, 0.20, 3.80))
        ek_etiketler.append(f"Sakat({ev_sakat_sayisi}-{dep_sakat_sayisi})")

    # 2b) Lig Puan Durumu & Motivasyon (Stakes) Katmanı
    motivasyon = (
        motivasyon_analizi(ev_takim, dep_takim, puan_tablosu)
        if (ayar["tip"] == "lig" and puan_tablosu is not None and not puan_tablosu.empty)
        else {"mevcut": False}
    )
    if motivasyon.get("mevcut") and (
        motivasyon.get("ev_xg_carpan", 1.0) != 1.0 or motivasyon.get("dep_xg_carpan", 1.0) != 1.0
    ):
        ev_xg = float(np.clip(ev_xg * float(motivasyon["ev_xg_carpan"]), 0.25, 4.00))
        dep_xg = float(np.clip(dep_xg * float(motivasyon["dep_xg_carpan"]), 0.20, 3.80))
        ek_etiketler.append("Motivasyon")

    if abs(manuel_ev_etki_pct) > 0.0 or abs(manuel_dep_etki_pct) > 0.0:
        ev_m = float(np.clip(1.0 + manuel_ev_etki_pct / 100.0, 0.80, 1.20))
        dep_m = float(np.clip(1.0 + manuel_dep_etki_pct / 100.0, 0.80, 1.20))
        ev_xg = float(np.clip(ev_xg * ev_m, 0.25, 4.00))
        dep_xg = float(np.clip(dep_xg * dep_m, 0.20, 3.80))
        ek_etiketler.append("KadroAyarı")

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

    # 3) UEFA'da ClubElo olasılık katmanı (%12 ağırlık)
    if ayar["tip"] == "uefa" and ev_elo is not None and dep_elo is not None:
        e1, ex, e2 = elo_mac_olasilik(ev_elo, dep_elo)
        p1_y = 0.88 * ol["p1"] + 0.12 * e1
        px_y = 0.88 * ol["px"] + 0.12 * ex
        p2_y = 0.88 * ol["p2"] + 0.12 * e2
        tot = p1_y + px_y + p2_y
        ol["p1"], ol["px"], ol["p2"] = float(p1_y / tot), float(px_y / tot), float(p2_y / tot)
        ol["cs_1x"] = float(ol["p1"] + ol["px"])
        ol["cs_x2"] = float(ol["px"] + ol["p2"])
        ol["cs_12"] = float(ol["p1"] + ol["p2"])

    # 4) ML Meta-Model (L2 Stacking) harmanlama — yalnızca OOS'ta onaylandıysa aktif!
    meta_kullanildi = False
    if meta_model is not None and getattr(meta_model, "aktif", False) and ol.get("pd_ms") is not None:
        pd_ms = ol["pd_ms"]
        feat = meta_ozellik_vektoru(
            ol["dc_ms1"], ol["dc_msx"], ol["dc_ms2"],
            ev_pi, dep_pi,
            float(pd_ms[0]), float(pd_ms[1]), float(pd_ms[2]),
            ev_form, dep_form, d_ev, d_dep, ev_xg, dep_xg,
        )
        m_probs = meta_model.predict_proba(feat)
        if m_probs is not None:
            w_m = float(getattr(meta_model, "meta_agirlik", 0.20))
            p1_m = (1.0 - w_m) * ol["p1"] + w_m * float(m_probs[0])
            px_m = (1.0 - w_m) * ol["px"] + w_m * float(m_probs[1])
            p2_m = (1.0 - w_m) * ol["p2"] + w_m * float(m_probs[2])
            tot_m = p1_m + px_m + p2_m
            ol["p1"], ol["px"], ol["p2"] = float(p1_m / tot_m), float(px_m / tot_m), float(p2_m / tot_m)
            ol["cs_1x"] = float(ol["p1"] + ol["px"])
            ol["cs_x2"] = float(ol["px"] + ol["p2"])
            ol["cs_12"] = float(ol["p1"] + ol["p2"])
            meta_kullanildi = True
            ek_etiketler.append(f"ML%{int(w_m * 100)}")

    if ek_etiketler:
        veri_notu = f"{veri_notu} [{' + '.join(ek_etiketler)}]"

    yuksek_belirsizlik = belirsizlik >= 1.80
    kelly_guven_carpani = 0.65 if yuksek_belirsizlik else (0.85 if belirsizlik >= 1.20 else 1.0)

    ef_o1 = iskonto_uygula(o1, iddaa_iskonto_pct)
    ef_ox = iskonto_uygula(ox, iddaa_iskonto_pct)
    ef_o2 = iskonto_uygula(o2, iddaa_iskonto_pct)
    ef_oust = iskonto_uygula(oust, iddaa_iskonto_pct)
    ef_oalt = iskonto_uygula(oalt, iddaa_iskonto_pct)
    ef_kg_var = iskonto_uygula(okg_var, iddaa_iskonto_pct)
    ef_kg_yok = iskonto_uygula(okg_yok, iddaa_iskonto_pct)

    oneriler: list[dict[str, Any]] = []
    if not (eksik_veri_engelle and eksik_eslesme):
        if "MS" in ayar["aktif"]:
            for etiket, olas, oran in [("MS 1", ol["p1"], ef_o1), ("MS X", ol["px"], ef_ox), ("MS 2", ol["p2"], ef_o2)]:
                deger = (olas * oran) - 1.0
                if 0.05 <= deger <= 0.22 and 1.45 <= oran <= 2.75:
                    steam_c, steam_not = steam_uyum_kontrolu(etiket, oran_hareketi)
                    kelly_tl = kelly_bahis_hesapla(
                        kasa, deger, oran, kelly_guven_carpani=min(1.0, kelly_guven_carpani * steam_c)
                    )
                    oneriler.append({
                        "secim": etiket,
                        "oran": float(oran),
                        "adil": 1.0 / max(olas, 1e-6),
                        "value": deger * 100.0,
                        "bahis_tl": kelly_tl,
                        "steam_not": steam_not,
                    })

        if "AU" in ayar["aktif"] and not pd.isna(ef_oust) and not pd.isna(ef_oalt):
            for etiket, olas, oran in [("2.5 ÜST", ol["pust"], ef_oust), ("2.5 ALT", ol["palt"], ef_oalt)]:
                deger = (olas * oran) - 1.0
                if 0.04 <= deger <= 0.22 and 1.50 <= oran <= 2.50:
                    steam_c, steam_not = steam_uyum_kontrolu(etiket, oran_hareketi)
                    kelly_tl = kelly_bahis_hesapla(
                        kasa, deger, oran, kelly_guven_carpani=min(1.0, kelly_guven_carpani * steam_c)
                    )
                    oneriler.append({
                        "secim": etiket,
                        "oran": float(oran),
                        "adil": 1.0 / max(olas, 1e-6),
                        "value": deger * 100.0,
                        "bahis_tl": kelly_tl,
                        "steam_not": steam_not,
                    })

        if not pd.isna(ef_kg_var) and not pd.isna(ef_kg_yok) and ef_kg_var > 1.01 and ef_kg_yok > 1.01:
            for etiket, olas, oran in [("KG VAR", ol["pkg_var"], ef_kg_var), ("KG YOK", ol["pkg_yok"], ef_kg_yok)]:
                deger = (olas * oran) - 1.0
                if 0.04 <= deger <= 0.22 and 1.50 <= oran <= 2.50:
                    kelly_tl = kelly_bahis_hesapla(kasa, deger, oran, kelly_guven_carpani=kelly_guven_carpani)
                    oneriler.append({
                        "secim": etiket,
                        "oran": float(oran),
                        "adil": 1.0 / max(olas, 1e-6),
                        "value": deger * 100.0,
                        "bahis_tl": kelly_tl,
                        "steam_not": None,
                    })

    karar = max(oneriler, key=lambda x: x["value"]) if oneriler else None
    ms_marj = buro_marji_hesapla([o1, ox, o2])
    genis_piyasalar = genisletilmis_piyasalar_hesapla(
        ol["matris"], ev_xg, dep_xg, iy_ev_oran=iy_gol_payi[0], iy_dep_oran=iy_gol_payi[1]
    )
    return {
        "ev_xg": ev_xg,
        "dep_xg": dep_xg,
        "d_ev": d_ev,
        "d_dep": d_dep,
        "ev_form": ev_form,
        "dep_form": dep_form,
        "ev_pi": ev_pi,
        "dep_pi": dep_pi,
        "ev_elo": ev_elo,
        "dep_elo": dep_elo,
        "npxg_kullanildi": npxg_kullanildi,
        "meta_kullanildi": meta_kullanildi,
        "ev_sakat": ev_sakat_bilgi,
        "dep_sakat": dep_sakat_bilgi,
        "motivasyon": motivasyon,
        "genis_piyasalar": genis_piyasalar,
        "oran_hareketi": oran_hareketi,
        "belirsizlik": belirsizlik,
        "yuksek_belirsizlik": yuksek_belirsizlik,
        "eksik_eslesme": eksik_eslesme,
        "ms_marj_pct": ms_marj,
        "karar": karar,
        "veri_notu": veri_notu,
        **ol,
    }
