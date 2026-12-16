"""Bağlamsal analitik: Lig puan durumu, motivasyon (stakes), H2H geçmişi ve açıklanabilirlik."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def puan_durumu_hesapla(df_lig: pd.DataFrame) -> pd.DataFrame:
    """Seçili ligin en güncel sezon maçlarından eksiksiz puan durumunu hesaplar."""
    if df_lig.empty or "Sezon" not in df_lig.columns:
        return pd.DataFrame()

    son_sezon = df_lig["Sezon"].max()
    df_s = df_lig[df_lig["Sezon"] == son_sezon].sort_values("Tarih")
    if df_s.empty:
        return pd.DataFrame()

    tablo: dict[str, dict[str, Any]] = {}

    def _init(takim: str) -> dict[str, Any]:
        return tablo.setdefault(
            takim,
            {"Takım": takim, "O": 0, "G": 0, "B": 0, "M": 0, "AG": 0, "YG": 0, "P": 0, "form": []},
        )

    for row in df_s.itertuples():
        ev, dep = str(row.HomeTeam), str(row.AwayTeam)
        hg, ag = int(row.FTHG), int(row.FTAG)
        te, td = _init(ev), _init(dep)
        te["O"] += 1
        td["O"] += 1
        te["AG"] += hg
        te["YG"] += ag
        td["AG"] += ag
        td["YG"] += hg
        if hg > ag:
            te["G"] += 1
            te["P"] += 3
            te["form"].append("G")
            td["M"] += 1
            td["form"].append("M")
        elif hg == ag:
            te["B"] += 1
            te["P"] += 1
            te["form"].append("B")
            td["B"] += 1
            td["P"] += 1
            td["form"].append("B")
        else:
            td["G"] += 1
            td["P"] += 3
            td["form"].append("G")
            te["M"] += 1
            te["form"].append("M")

    satirlar = []
    for rec in tablo.values():
        satirlar.append({
            "Takım": rec["Takım"],
            "O": rec["O"],
            "G": rec["G"],
            "B": rec["B"],
            "M": rec["M"],
            "AG": rec["AG"],
            "YG": rec["YG"],
            "Av": rec["AG"] - rec["YG"],
            "P": rec["P"],
            "Son 5": "".join(rec["form"][-5:]),
        })

    df_p = pd.DataFrame(satirlar).sort_values(["P", "Av", "AG"], ascending=[False, False, False]).reset_index(drop=True)
    df_p.insert(0, "Sıra", np.arange(1, len(df_p) + 1))
    return df_p


def motivasyon_analizi(
    ev_takim: str,
    dep_takim: str,
    puan_tablosu: pd.DataFrame,
) -> dict[str, Any]:
    """
    Puan durumuna göre iki takımın lig konumunu, sezon ilerleyişini ve motivasyon (stakes) baskısını çıkarır.
    Sezon sonuna yaklaşıldığında (ilerleyiş >= %65) sınırlı (±%3) taktiksel xG düzeltme çarpanı üretir.
    """
    varsayilan = {
        "mevcut": False,
        "ev_sira": None,
        "dep_sira": None,
        "ev_puan": None,
        "dep_puan": None,
        "ev_durum": "-",
        "dep_durum": "-",
        "sezon_ilerleyis_pct": 0.0,
        "ev_xg_carpan": 1.0,
        "dep_xg_carpan": 1.0,
        "ozet": "",
    }
    if puan_tablosu.empty or "Takım" not in puan_tablosu.columns:
        return varsayilan

    n_takim = len(puan_tablosu)
    if n_takim < 8:
        return varsayilan

    ev_row = puan_tablosu[puan_tablosu["Takım"] == ev_takim]
    dep_row = puan_tablosu[puan_tablosu["Takım"] == dep_takim]
    if ev_row.empty or dep_row.empty:
        return varsayilan

    ev_sira = int(ev_row.iloc[0]["Sıra"])
    dep_sira = int(dep_row.iloc[0]["Sıra"])
    ev_puan = int(ev_row.iloc[0]["P"])
    dep_puan = int(dep_row.iloc[0]["P"])
    ev_o = int(ev_row.iloc[0]["O"])
    dep_o = int(dep_row.iloc[0]["O"])

    toplam_hafta = max(2 * (n_takim - 1), 1)
    ilerleyis = min(1.0, ((ev_o + dep_o) / 2.0) / toplam_hafta)

    lider_puan = int(puan_tablosu.iloc[0]["P"])
    avrupa_sinir = int(puan_tablosu.iloc[min(4, n_takim - 1)]["P"])
    dusme_sinir = int(puan_tablosu.iloc[max(0, n_takim - 4)]["P"])

    def _durum_etiket(sira: int, puan: int) -> tuple[str, float]:
        if sira <= 2 or (lider_puan - puan) <= 5:
            return "🏆 Şampiyonluk Yarışı", 1.0
        if sira <= 5 or (avrupa_sinir - puan) <= 4:
            return "🌍 Avrupa Yarışı", 0.7
        if sira >= n_takim - 3 or (puan - dusme_sinir) <= 4:
            return "🔥 Düşme Hattı Baskısı", 0.9
        return "⚖️ Orta Sıra", 0.1

    ev_durum, ev_baski = _durum_etiket(ev_sira, ev_puan)
    dep_durum, dep_baski = _durum_etiket(dep_sira, dep_puan)

    ev_carpan = 1.0
    dep_carpan = 1.0
    if ilerleyis >= 0.65:
        baski_fark = float(np.clip((ev_baski - dep_baski) * 0.03, -0.03, 0.03))
        ev_carpan = round(1.0 + baski_fark, 4)
        dep_carpan = round(1.0 - baski_fark, 4)

    return {
        "mevcut": True,
        "ev_sira": ev_sira,
        "dep_sira": dep_sira,
        "ev_puan": ev_puan,
        "dep_puan": dep_puan,
        "ev_durum": ev_durum,
        "dep_durum": dep_durum,
        "sezon_ilerleyis_pct": round(ilerleyis * 100.0, 1),
        "ev_xg_carpan": ev_carpan,
        "dep_xg_carpan": dep_carpan,
        "ozet": f"#{ev_sira} ({ev_puan}p) vs #{dep_sira} ({dep_puan}p)",
    }


def h2h_analizi(df_lig: pd.DataFrame, ev_takim: str, dep_takim: str) -> dict[str, Any]:
    """İki takımın veri setindeki tüm kafa kafaya (H2H) karşılaşmalarını özetler."""
    if df_lig.empty:
        return {"mac_sayisi": 0, "son_maclar": []}

    mask = (
        ((df_lig["HomeTeam"] == ev_takim) & (df_lig["AwayTeam"] == dep_takim))
        | ((df_lig["HomeTeam"] == dep_takim) & (df_lig["AwayTeam"] == ev_takim))
    )
    df_h = df_lig[mask].sort_values("Tarih")
    n = len(df_h)
    if n == 0:
        return {"mac_sayisi": 0, "son_maclar": []}

    ev_gal = dep_gal = ber = ust25 = kg_var = 0
    toplam_gol = 0
    son_maclar: list[dict[str, str]] = []

    for row in df_h.itertuples():
        hg, ag = int(row.FTHG), int(row.FTAG)
        toplam_gol += hg + ag
        if (hg + ag) >= 3:
            ust25 += 1
        if hg >= 1 and ag >= 1:
            kg_var += 1

        if row.HomeTeam == ev_takim:
            if hg > ag:
                ev_gal += 1
            elif hg == ag:
                ber += 1
            else:
                dep_gal += 1
        else:
            if ag > hg:
                ev_gal += 1
            elif hg == ag:
                ber += 1
            else:
                dep_gal += 1

        son_maclar.append({
            "tarih": row.Tarih.strftime("%Y-%m-%d") if pd.notna(row.Tarih) else "-",
            "mac": f"{row.HomeTeam} {hg}-{ag} {row.AwayTeam}",
        })

    return {
        "mac_sayisi": n,
        "ev_galibiyet": ev_gal,
        "beraberlik": ber,
        "dep_galibiyet": dep_gal,
        "ort_gol": round(toplam_gol / n, 2),
        "ust25_pct": round((ust25 / n) * 100.0, 1),
        "kg_var_pct": round((kg_var / n) * 100.0, 1),
        "son_maclar": list(reversed(son_maclar[-5:])),
    }


def aciklanabilirlik_parcala(res: dict[str, Any]) -> dict[str, Any]:
    """
    Modelin final 1-X-2 kararını oluşturan tüm alt katmanları (Dixon-Coles, Pi-Rating,
    ClubElo, Sharp Piyasa, Final Hibrit) yan yana kıyaslar ve insan tarafından okunabilir
    kısa gerekçe maddeleri üretir.
    """
    from quantbet.external_data import elo_mac_olasilik
    from quantbet.math_engine import pi_rating_olasilik

    katmanlar: list[dict[str, Any]] = []

    if "dc_ms1" in res:
        katmanlar.append({
            "Katman": "Dixon-Coles 10×10",
            "MS 1 (%)": round(res["dc_ms1"] * 100.0, 1),
            "MS X (%)": round(res["dc_msx"] * 100.0, 1),
            "MS 2 (%)": round(res["dc_ms2"] * 100.0, 1),
        })

    pi1, pix, pi2 = pi_rating_olasilik(float(res.get("ev_pi", 0.0)), float(res.get("dep_pi", 0.0)))
    katmanlar.append({
        "Katman": "Pi-Rating",
        "MS 1 (%)": round(pi1 * 100.0, 1),
        "MS X (%)": round(pix * 100.0, 1),
        "MS 2 (%)": round(pi2 * 100.0, 1),
    })

    if res.get("ev_elo") is not None and res.get("dep_elo") is not None:
        e1, ex, e2 = elo_mac_olasilik(float(res["ev_elo"]), float(res["dep_elo"]))
        katmanlar.append({
            "Katman": "ClubElo (Canlı)",
            "MS 1 (%)": round(e1 * 100.0, 1),
            "MS X (%)": round(ex * 100.0, 1),
            "MS 2 (%)": round(e2 * 100.0, 1),
        })

    pd_ms = res.get("pd_ms")
    if pd_ms is not None:
        katmanlar.append({
            "Katman": "Sharp Piyasa (Power Devig)",
            "MS 1 (%)": round(float(pd_ms[0]) * 100.0, 1),
            "MS X (%)": round(float(pd_ms[1]) * 100.0, 1),
            "MS 2 (%)": round(float(pd_ms[2]) * 100.0, 1),
        })

    katmanlar.append({
        "Katman": "✅ Final Hibrit Model",
        "MS 1 (%)": round(res["p1"] * 100.0, 1),
        "MS X (%)": round(res["px"] * 100.0, 1),
        "MS 2 (%)": round(res["p2"] * 100.0, 1),
    })

    nedenler: list[str] = []
    if pd_ms is not None:
        fark_1 = (res["p1"] - float(pd_ms[0])) * 100.0
        fark_2 = (res["p2"] - float(pd_ms[2])) * 100.0
        if fark_1 >= 2.5:
            nedenler.append(f"Model ev sahibini piyasadan **+%{fark_1:.1f}** daha şanslı görüyor.")
        elif fark_2 >= 2.5:
            nedenler.append(f"Model deplasmanı piyasadan **+%{fark_2:.1f}** daha şanslı görüyor.")
        else:
            nedenler.append("Model ile Sharp piyasa arasında 1-X-2 tarafında büyük ayrışma yok.")

    pi_fark = float(res.get("ev_pi", 0.0)) - float(res.get("dep_pi", 0.0))
    if abs(pi_fark) >= 0.45:
        taraf = "ev sahibi" if pi_fark > 0 else "deplasman"
        nedenler.append(f"Pi-Rating farkı ({pi_fark:+.2f}) belirgin biçimde **{taraf}** lehine.")

    din_fark = float(res.get("d_ev", 7.0)) - float(res.get("d_dep", 7.0))
    if abs(din_fark) >= 3.0:
        din_taraf = "Ev sahibi" if din_fark > 0 else "Deplasman"
        nedenler.append(f"{din_taraf} rakibine göre **{abs(int(din_fark))} gün daha dinlenmiş** durumda.")

    if res.get("npxg_kullanildi"):
        nedenler.append("Understat gerçek penaltısız xG (NPxG) verisi gol beklentisine harmanlandı.")
    if res.get("meta_kullanildi"):
        nedenler.append("Out-of-sample onaylı L2 ML Meta-Model olasılıkları kalibre etti.")

    return {"katmanlar": katmanlar, "nedenler": nedenler}
