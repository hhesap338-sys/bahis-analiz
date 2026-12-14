"""Haftalık Auto-ML kalibrasyon betiği (Sıfır Veri Sızıntısı + MS/AU Birleşik Kayıp + Pinnacle Benchmark)."""

from __future__ import annotations

import datetime
import json
import logging

from scipy.optimize import minimize

from quantbet.backtest import walk_forward_skorla
from quantbet.config import (
    ONAYLI_LIG_KODLARI,
    PARAMS_FILE,
    ogrenilen_parametreleri_yukle,
)
from quantbet.data_loader import tek_lig_indir

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

VAL_PENCERE = 60  # Tamamen dışarıda tutulan (strict out-of-sample) doğrulama penceresi
OPT_PENCERE = 85  # Doğrulama setinden hemen önceki optimizasyon penceresi (sıfır örtüşme)


def main() -> None:
    kayit = ogrenilen_parametreleri_yukle(PARAMS_FILE)
    bugun = datetime.date.today().isoformat()
    ozet_satir = {"tarih": bugun, "skorlar": {}}

    # Overfitting korumalı güvenli parametre sınırları
    bounds = [
        (0.0015, 0.0080),  # decay_gun
        (0.30, 0.75),      # xg_payi
        (0.30, 0.72),      # piyasa_payi
        (-0.15, 0.02),     # rho
        (4.0, 12.0),       # prior_mac
        (0.05, 0.35),      # pi_payi (Pi-Rating hibrit ağırlığı)
        (0.80, 1.30),      # sicaklik (Temperature Scaling)
    ]

    for lig in ONAYLI_LIG_KODLARI:
        logger.info("--- %s kalibrasyonu başlıyor ---", lig)
        _, df, _, _ = tek_lig_indir(lig)
        if df.empty or len(df) < VAL_PENCERE + OPT_PENCERE + 150:
            logger.warning("%s: Yeterli veri yok (%d maç), atlandı.", lig, len(df))
            continue

        eski = kayit["ligler"][lig]
        aktif = eski.get("aktif", ["MS", "AU"])
        x0 = [
            float(eski.get("decay_gun", 0.0036)),
            float(eski.get("xg_payi", 0.55)),
            float(eski.get("piyasa_payi", 0.50)),
            float(eski.get("rho", -0.08)),
            float(eski.get("prior_mac", 7.0)),
            float(eski.get("pi_payi", 0.18)),
            float(eski.get("sicaklik", 1.00)),
        ]

        # Sıfır veri sızıntısı: optimizasyon yalnızca son VAL_PENCERE maçtan ÖNCEKİ veride yapılır.
        df_opt = df.iloc[:-VAL_PENCERE].reset_index(drop=True)

        eski_skor = walk_forward_skorla(df, x0, test_pencere=VAL_PENCERE, aktif_piyasalar=aktif)

        res = minimize(
            lambda p: walk_forward_skorla(
                df_opt, p, test_pencere=OPT_PENCERE, aktif_piyasalar=aktif
            )["birlesik_logloss"],
            x0=x0,
            method="Powell",
            bounds=bounds,
            options={"maxiter": 22, "ftol": 1e-3},
        )
        aday = [float(v) for v in res.x]
        aday_skor = walk_forward_skorla(df, aday, test_pencere=VAL_PENCERE, aktif_piyasalar=aktif)

        eski_ll = eski_skor["birlesik_logloss"]
        aday_ll = aday_skor["birlesik_logloss"]
        mkt_ll = eski_skor["piyasa_birlesik_logloss"]

        logger.info(
            "%s (%s) | Eski LL: %.4f -> Aday LL: %.4f | Piyasa Benchmark LL: %.4f",
            lig, "/".join(aktif), eski_ll, aday_ll, mkt_ll,
        )

        durum = "Korundu"
        secilen_skor = eski_skor

        if aday_ll < eski_ll - 0.0005:
            ema = [0.70 * e + 0.30 * y for e, y in zip(x0, aday)]
            ema_skor = walk_forward_skorla(df, ema, test_pencere=VAL_PENCERE, aktif_piyasalar=aktif)
            # EMA adayı da gerçekten eski modelden daha iyi olmalı
            if ema_skor["birlesik_logloss"] < eski_ll:
                eski["decay_gun"] = round(float(ema[0]), 5)
                eski["xg_payi"] = round(float(ema[1]), 3)
                eski["piyasa_payi"] = round(float(ema[2]), 3)
                eski["rho"] = round(float(ema[3]), 4)
                eski["prior_mac"] = round(float(ema[4]), 2)
                eski["pi_payi"] = round(float(ema[5]), 3)
                eski["sicaklik"] = round(float(ema[6]), 3)
                secilen_skor = ema_skor
                durum = "Guncellendi (EMA)"

        eski["son_logloss"] = round(secilen_skor["birlesik_logloss"], 4)
        eski["son_ms_logloss"] = round(secilen_skor["ms_logloss"], 4)
        eski["son_au_logloss"] = round(secilen_skor["au_logloss"], 4)
        eski["son_brier"] = round(secilen_skor["ms_brier"], 4)
        eski["piyasa_logloss"] = round(secilen_skor["piyasa_birlesik_logloss"], 4)
        eski["piyasa_brier"] = round(secilen_skor["piyasa_ms_brier"], 4)

        ozet_satir["skorlar"][lig] = {
            "logloss": eski["son_logloss"],
            "piyasa_logloss": eski["piyasa_logloss"],
            "brier": eski["son_brier"],
            "durum": durum,
        }

    kayit["son_guncelleme"] = bugun
    kayit["egitim_notu"] = (
        "Auto-ML v2 (Strict OOS + MS/AU Birleşik Kayıp + Pi-Rating Regresyon + Pinnacle Benchmark)"
    )
    kayit.setdefault("gecmis", []).append(ozet_satir)
    kayit["gecmis"] = kayit["gecmis"][-20:]

    with open(PARAMS_FILE, "w", encoding="utf-8") as f:
        json.dump(kayit, f, ensure_ascii=False, indent=2)
    logger.info("Kalibrasyon tamamlandı ve %s güncellendi.", PARAMS_FILE)


if __name__ == "__main__":
    main()
