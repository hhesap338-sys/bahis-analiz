"""QuantBet Pro çekirdek motoru için birim testleri."""

from __future__ import annotations

import datetime
import unittest

import numpy as np
import pandas as pd

from quantbet.backtest import gercek_walk_forward_karne, walk_forward_skorla
from quantbet.config import dinamik_sezonlar, isim_normalize_et, takim_eslestir
from quantbet.math_engine import (
    buro_marji_hesapla,
    dixon_coles_matrisi,
    hibrit_olasilik_hesapla,
    iteratif_katsayi_hesapla,
    kelly_bahis_hesapla,
    pi_rating_hesapla,
    pi_rating_olasilik,
    portfoy_risk_olcekle,
    power_devig,
    sicaklik_kalibre_et,
    winsorize_gol,
)


def _sentetik_lig_df(n_mac: int = 240, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    takimlar = [f"Takim_{i}" for i in range(10)]
    satirlar = []
    baslangic = pd.Timestamp("2024-08-15")
    for idx in range(n_mac):
        ev = takimlar[idx % len(takimlar)]
        dep = takimlar[(idx * 3 + 1) % len(takimlar)]
        if ev == dep:
            dep = takimlar[(idx + 2) % len(takimlar)]
        tarih = baslangic + pd.Timedelta(days=int(idx * 2.5))
        sezon = "2425" if idx < n_mac // 2 else "2526"
        hg = int(rng.poisson(1.55))
        ag = int(rng.poisson(1.15))
        satirlar.append({
            "Tarih": tarih,
            "Sezon": sezon,
            "HomeTeam": ev,
            "AwayTeam": dep,
            "FTHG": hg,
            "FTAG": ag,
            "HTHG": min(hg, int(rng.poisson(0.7))),
            "HTAG": min(ag, int(rng.poisson(0.5))),
            "HS": 12.0,
            "AS": 9.0,
            "HST": 5.0,
            "AST": 3.0,
            "HC": 5.0,
            "AC": 4.0,
            "HR": 0.0,
            "AR": 0.0,
            "O1": 2.05,
            "OX": 3.40,
            "O2": 3.70,
            "OUst": 1.92,
            "OAlt": 1.92,
            "Sharp1": 2.02,
            "SharpX": 3.45,
            "Sharp2": 3.85,
            "SharpUst": 1.95,
            "SharpAlt": 1.95,
        })
    return pd.DataFrame(satirlar)


class TestConfigAndMatching(unittest.TestCase):
    def test_dinamik_sezonlar(self) -> None:
        self.assertEqual(
            dinamik_sezonlar(4, referans_tarih=datetime.date(2026, 12, 14)),
            ["2324", "2425", "2526", "2627"],
        )
        self.assertEqual(
            dinamik_sezonlar(4, referans_tarih=datetime.date(2026, 4, 10)),
            ["2223", "2324", "2425", "2526"],
        )

    def test_takim_eslestir_turkce_ve_ekler(self) -> None:
        havuz = {"Fenerbahce", "Galatasaray", "Besiktas", "Buyuksehyr", "Ath Madrid"}
        self.assertEqual(takim_eslestir("Fenerbahçe SK", havuz), ("Fenerbahce", True))
        self.assertEqual(takim_eslestir("Atlético Madrid", havuz), ("Ath Madrid", True))
        self.assertEqual(takim_eslestir("Bilinmeyen Kulüp XYZ", havuz), ("Bilinmeyen Kulüp XYZ", False))
        self.assertEqual(isim_normalize_et("1. FC Köln"), "koln")


class TestMathEngine(unittest.TestCase):
    def test_power_devig_toplam_bir_ve_gecersiz_oran(self) -> None:
        probs = power_devig([2.0, 3.4, 3.8])
        self.assertIsNotNone(probs)
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=6)
        self.assertIsNone(power_devig([1.0, 3.4, 3.8]))
        self.assertIsNone(power_devig([np.nan, 3.4, 3.8]))

    def test_buro_marji(self) -> None:
        marj = buro_marji_hesapla([2.0, 2.0])
        self.assertIsNotNone(marj)
        self.assertAlmostEqual(marj, 0.0, places=6)
        marj_yuksek = buro_marji_hesapla([1.80, 1.80])
        self.assertIsNotNone(marj_yuksek)
        self.assertGreater(marj_yuksek, 10.0)

    def test_winsorize_ve_sicaklik(self) -> None:
        w = winsorize_gol([1.0, 3.0, 5.0], tavan=3.0, asim_agirlik=0.5)
        np.testing.assert_allclose(w, [1.0, 3.0, 4.0])
        cal = sicaklik_kalibre_et([0.6, 0.25, 0.15], sicaklik=1.2)
        self.assertAlmostEqual(float(np.sum(cal)), 1.0, places=6)
        self.assertLess(cal[0], 0.6)

    def test_dixon_coles_ve_hibrit_olasilik(self) -> None:
        mat = dixon_coles_matrisi(1.8, 1.1, rho=-0.08, max_gol=10)
        self.assertEqual(mat.shape, (10, 10))
        self.assertAlmostEqual(float(np.sum(mat)), 1.0, places=6)
        self.assertTrue(np.all(mat >= 0.0))

        ol = hibrit_olasilik_hesapla(
            1.7, 1.2, -0.07, 0.50,
            2.05, 3.40, 3.70, 1.90, 1.95,
            ev_pi=0.4, dep_pi=-0.2,
        )
        self.assertAlmostEqual(ol["p1"] + ol["px"] + ol["p2"], 1.0, places=6)
        self.assertAlmostEqual(ol["pust"] + ol["palt"], 1.0, places=6)
        self.assertAlmostEqual(ol["pkg_var"] + ol["pkg_yok"], 1.0, places=6)
        self.assertEqual(len(ol["top3_skor"]), 3)

    def test_iteratif_katsayi_ve_pi_rating(self) -> None:
        df = _sentetik_lig_df(160)
        ort_ev, ort_dep, kats = iteratif_katsayi_hesapla(df)
        self.assertGreater(ort_ev, 0.5)
        self.assertGreater(ort_dep, 0.5)
        self.assertEqual(len(kats), 10)
        for ev_h, ev_s, dep_h, dep_s in kats.values():
            for val in (ev_h, ev_s, dep_h, dep_s):
                self.assertGreaterEqual(val, 0.40)
                self.assertLessEqual(val, 2.50)

        pi_map = pi_rating_hesapla(df, sezon_regresyon=0.25)
        self.assertEqual(len(pi_map), 10)
        p1, px, p2 = pi_rating_olasilik(0.5, -0.3)
        self.assertAlmostEqual(p1 + px + p2, 1.0, places=6)

    def test_kelly_ve_portfoy_risk_tavan(self) -> None:
        # Küçük kasada %2.5 tavanı aşılmamalı
        bahis_kucuk = kelly_bahis_hesapla(kasa=200.0, deger=0.12, oran=2.0)
        self.assertLessEqual(bahis_kucuk, 200.0 * 0.025 + 1e-6)

        # Portföy tavanı aşıldığında oransal ölçekleme yapılmalı
        oyna = [{"karar": {"bahis_tl": 50.0}, "bahis_tl": 50.0} for _ in range(5)]
        olcekli, flag, carpan = portfoy_risk_olcekle(oyna, kasa=1000.0, max_toplam_risk_oran=0.12)
        self.assertTrue(flag)
        self.assertAlmostEqual(carpan, 120.0 / 250.0, places=5)
        toplam = sum(x["karar"]["bahis_tl"] for x in olcekli)
        self.assertAlmostEqual(toplam, 120.0, places=4)


class TestBacktest(unittest.TestCase):
    def test_walk_forward_skorla_ve_karne(self) -> None:
        df = _sentetik_lig_df(240)
        params = [0.0036, 0.55, 0.50, -0.07, 7.0, 0.18, 1.00]
        skor = walk_forward_skorla(df, params, test_pencere=40, adim=20, aktif_piyasalar=("MS", "AU"))
        self.assertLess(skor["birlesik_logloss"], 2.0)
        self.assertLess(skor["piyasa_birlesik_logloss"], 2.0)

        ayar = {
            "ad": "Test Ligi",
            "ikon": "⚽",
            "decay_gun": 0.0036,
            "xg_payi": 0.55,
            "piyasa_payi": 0.50,
            "rho": -0.07,
            "prior_mac": 7.0,
            "pi_payi": 0.18,
            "sicaklik": 1.00,
            "aktif": ["MS", "AU"],
        }
        kayitlar, ozet = gercek_walk_forward_karne(ayar, df, baslangic_kasa=1000.0, mac_sayisi=40, retrain_adim=20)
        self.assertIsInstance(kayitlar, list)
        self.assertIn("yield_pct", ozet)
        self.assertIn("max_drawdown_pct", ozet)
        self.assertIn("model_logloss", ozet)


if __name__ == "__main__":
    unittest.main()
