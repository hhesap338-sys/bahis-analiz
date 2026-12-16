"""QuantBet Pro çekirdek motoru için birim testleri."""

from __future__ import annotations

import datetime
import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from quantbet.backtest import gercek_walk_forward_karne, walk_forward_skorla
from quantbet.config import dinamik_sezonlar, isim_normalize_et, takim_eslestir
from quantbet.context_analytics import (
    aciklanabilirlik_parcala,
    h2h_analizi,
    motivasyon_analizi,
    puan_durumu_hesapla,
)
from quantbet.external_data import (
    clubelo_csv_ayristir,
    clubelo_takim_bul,
    elo_mac_olasilik,
    sakatlik_etkisi_hesapla,
    understat_teams_json_ayristir,
)
from quantbet.line_movement import oran_hareketi_guncelle_ve_analiz, steam_uyum_kontrolu
from quantbet.markets import (
    asya_handikap_sonuc,
    genisletilmis_piyasalar_hesapla,
    korner_ve_kart_tahmini,
    lig_iy_gol_payi_hesapla,
)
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
from quantbet.meta_model import MetaStackingModel, meta_ozellik_vektoru
from quantbet.risk_lab import (
    bahis_defteri_ozeti,
    kalibrasyon_egri_hesapla,
    kombine_ev_hesapla,
    monte_carlo_simulasyon,
    oran_bandi_analizi,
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
            "HY": 2.0,
            "AY": 2.0,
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


class TestFreeSignalLayers(unittest.TestCase):
    def test_clubelo_ayristirma_ve_olasilik(self) -> None:
        csv_ornek = (
            "Rank,Club,Country,Level,Elo,From,To\n"
            "1,Man City,ENG,1,2010.5,2026-12-01,2026-12-14\n"
            "2,Arsenal,ENG,1,1975.0,2026-12-01,2026-12-14\n"
            "3,Liverpool,ENG,1,1960.0,2026-12-01,2026-12-14\n"
            "4,Chelsea,ENG,1,1850.0,2026-12-01,2026-12-14\n"
            "5,Tottenham,ENG,1,1820.0,2026-12-01,2026-12-14\n"
            "6,Newcastle,ENG,1,1810.0,2026-12-01,2026-12-14\n"
            "7,Galatasaray,TUR,1,1730.0,2026-12-01,2026-12-14\n"
        )
        elo_map, kalite = clubelo_csv_ayristir(csv_ornek)
        self.assertAlmostEqual(elo_map["Man City"], 2010.5)
        self.assertEqual(clubelo_takim_bul("Galatasaray", elo_map), 1730.0)
        self.assertIn("E0", kalite)

        p1, px, p2 = elo_mac_olasilik(1980.0, 1730.0)
        self.assertAlmostEqual(p1 + px + p2, 1.0, places=6)
        self.assertGreater(p1, p2)

    def test_understat_json_ve_html_ayristirma(self) -> None:
        payload = {
            "89": {
                "title": "Arsenal",
                "history": [
                    {"h_a": "h", "npxG": 2.1, "npxGA": 0.7, "scored": 3, "missed": 0},
                    {"h_a": "a", "npxG": 1.6, "npxGA": 0.9, "scored": 2, "missed": 1},
                ],
            }
        }
        # Doğrudan JSON
        res_json = understat_teams_json_ayristir(json.dumps(payload))
        self.assertIn("Arsenal", res_json)
        self.assertGreater(res_json["Arsenal"]["ev_npxg_att"], 1.5)

        # HTML gömülü script
        raw_str = json.dumps(payload).replace('"', '\\"')
        html_ornek = f"<script>var teamsData = JSON.parse('{raw_str}');</script>"
        res_html = understat_teams_json_ayristir(html_ornek)
        self.assertIn("Arsenal", res_html)

    def test_sakatlik_etkisi_sinirli(self) -> None:
        h0, s0 = sakatlik_etkisi_hesapla(1)
        self.assertAlmostEqual(h0, 1.0)
        self.assertAlmostEqual(s0, 1.0)
        h6, s6 = sakatlik_etkisi_hesapla(8)
        self.assertGreaterEqual(h6, 0.92)
        self.assertLessEqual(s6, 1.08)

    def test_oran_hareketi_ve_steam_uyumu(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dosya = os.path.join(tmpdir, "odds_history.json")
            mac_acilis = [{
                "org": "E0", "tarih": pd.Timestamp("2026-12-20"),
                "ev": "Arsenal", "dep": "Chelsea",
                "o1": 2.10, "ox": 3.40, "o2": 3.50,
                "sharp_o1": 2.10, "sharp_ox": 3.40, "sharp_o2": 3.50,
            }]
            h1 = oran_hareketi_guncelle_ve_analiz(mac_acilis, dosya_yolu=dosya)
            anahtar = next(iter(h1.keys()))
            self.assertFalse(h1[anahtar]["steam_var"])

            # Sharp oran MS 1 lehine keskin düşüş (olasılık artışı)
            mac_sonra = [{
                "org": "E0", "tarih": pd.Timestamp("2026-12-20"),
                "ev": "Arsenal", "dep": "Chelsea",
                "o1": 1.85, "ox": 3.55, "o2": 4.20,
                "sharp_o1": 1.85, "sharp_ox": 3.55, "sharp_o2": 4.20,
            }]
            h2 = oran_hareketi_guncelle_ve_analiz(mac_sonra, dosya_yolu=dosya)
            self.assertTrue(h2[anahtar]["steam_var"])
            self.assertEqual(h2[anahtar]["steam_yon"], "MS 1")

            carpan_ok, not_ok = steam_uyum_kontrolu("MS 1", h2[anahtar])
            self.assertGreater(carpan_ok, 1.0)
            self.assertIsNotNone(not_ok)

            carpan_zit, not_zit = steam_uyum_kontrolu("MS 2", h2[anahtar])
            self.assertLess(carpan_zit, 1.0)
            self.assertIsNotNone(not_zit)

    def test_meta_stacking_model(self) -> None:
        df = _sentetik_lig_df(260, seed=7)
        ayar = {
            "decay_gun": 0.0036, "xg_payi": 0.55, "piyasa_payi": 0.50,
            "rho": -0.07, "prior_mac": 7.0, "pi_payi": 0.18, "sicaklik": 1.00,
        }
        mm = MetaStackingModel(reg_lambda=2.5).egit_walk_forward(df, ayar, pencere_max=180, adim=30)
        self.assertIsNotNone(mm.oos_base_ll)
        self.assertIsNotNone(mm.oos_meta_ll)
        self.assertGreater(mm.ornek_sayisi, 90)

        feat = meta_ozellik_vektoru(
            0.48, 0.27, 0.25, 0.3, -0.2, 0.50, 0.26, 0.24,
            ["G", "G", "B", "G", "M"], ["M", "B", "M", "G", "M"],
            7.0, 4.0, 1.75, 1.05,
        )
        self.assertEqual(feat.shape, (10,))
        if mm.aktif:
            probs = mm.predict_proba(feat)
            self.assertIsNotNone(probs)
            self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=5)


class TestExtendedMarketsContextAndRiskLab(unittest.TestCase):
    def test_asya_handikap_ve_genisletilmis_piyasalar(self) -> None:
        mat = dixon_coles_matrisi(1.9, 1.1, rho=-0.07, max_gol=10)
        dnb = asya_handikap_sonuc(mat, 0.0)
        self.assertAlmostEqual(dnb["ev_kazan"] + dnb["iade"] + dnb["dep_kazan"], 1.0, places=3)
        self.assertGreater(dnb["ev_efektif_p"], 0.5)

        q_line = asya_handikap_sonuc(mat, -0.25)
        self.assertAlmostEqual(q_line["ev_kazan"] + q_line["iade"] + q_line["dep_kazan"], 1.0, places=3)

        gp = genisletilmis_piyasalar_hesapla(mat, 1.9, 1.1)
        self.assertEqual(gp["skor_heatmap"].shape, (6, 6))
        self.assertAlmostEqual(gp["alt_ust"]["1.5 ÜST"]["p"] + gp["alt_ust"]["1.5 ALT"]["p"], 1.0, places=5)
        iy = gp["ilk_yari"]
        self.assertAlmostEqual(iy["iy_1"] + iy["iy_x"] + iy["iy_2"], 1.0, places=5)

    def test_korner_kart_puan_durumu_motivasyon_ve_h2h(self) -> None:
        df = _sentetik_lig_df(200, seed=11)
        iy_ev, iy_dep = lig_iy_gol_payi_hesapla(df)
        self.assertGreaterEqual(iy_ev, 0.36)
        self.assertLessEqual(iy_dep, 0.50)

        kk = korner_ve_kart_tahmini(df, "Takim_0", "Takim_1")
        self.assertTrue(kk["korner_mevcut"])
        self.assertTrue(kk["kart_mevcut"])
        self.assertGreater(kk["bek_toplam_korner"], 5.0)
        self.assertGreater(kk["bek_toplam_kart"], 2.0)

        puan_df = puan_durumu_hesapla(df)
        self.assertEqual(len(puan_df), 10)
        self.assertEqual(int(puan_df.iloc[0]["Sıra"]), 1)

        mot = motivasyon_analizi("Takim_0", "Takim_9", puan_df)
        self.assertTrue(mot["mevcut"])
        self.assertGreaterEqual(mot["ev_xg_carpan"], 0.97)
        self.assertLessEqual(mot["ev_xg_carpan"], 1.03)

        h2h = h2h_analizi(df, "Takim_0", "Takim_1")
        self.assertGreaterEqual(h2h["mac_sayisi"], 1)

        ol = hibrit_olasilik_hesapla(1.8, 1.1, -0.07, 0.50, 1.95, 3.40, 3.90, 1.85, 1.95)
        acik = aciklanabilirlik_parcala({**ol, "ev_pi": 0.5, "dep_pi": -0.2, "d_ev": 7.0, "d_dep": 3.0})
        self.assertGreaterEqual(len(acik["katmanlar"]), 3)
        self.assertGreaterEqual(len(acik["nedenler"]), 1)

    def test_kalibrasyon_monte_carlo_kombine_ve_defter(self) -> None:
        df = _sentetik_lig_df(240, seed=19)
        ayar = {
            "decay_gun": 0.0036, "xg_payi": 0.55, "piyasa_payi": 0.50,
            "rho": -0.07, "prior_mac": 7.0, "pi_payi": 0.18, "sicaklik": 1.00,
        }
        kal, ece = kalibrasyon_egri_hesapla(df, ayar, mac_sayisi=60, retrain_adim=20)
        self.assertGreater(len(kal), 0)
        self.assertIsNotNone(ece)

        bant, piyasa = oran_bandi_analizi([
            {"oran": 1.65, "secim": "MS 1", "bahis": 20.0, "tuttu": True, "net": 13.0},
            {"oran": 2.25, "secim": "2.5 ÜST", "bahis": 20.0, "tuttu": False, "net": -20.0},
        ])
        self.assertEqual(len(bant), 2)
        self.assertEqual(len(piyasa), 2)

        mc = monte_carlo_simulasyon(1000.0, bahis_sayisi=100, ort_oran=2.0, beklenen_edge_pct=5.0, senaryo_sayisi=500)
        self.assertGreater(mc["medyan_kasa"], 1000.0)
        self.assertEqual(len(mc["egri_df"]), 101)

        komb = kombine_ev_hesapla([
            {"oran": 2.0, "olasilik": 0.55, "marj_pct": 8.0},
            {"oran": 2.0, "olasilik": 0.55, "marj_pct": 8.0},
        ], kasa=1000.0)
        self.assertAlmostEqual(komb["toplam_oran"], 4.0)
        self.assertGreater(komb["ev_pct"], 15.0)
        self.assertGreater(komb["bilesik_marj_pct"], 16.0)

        oz = bahis_defteri_ozeti([
            {"oran": 2.0, "kapanis_oran": 1.90, "bahis": 50.0, "durum": "TUTTU"},
            {"oran": 1.8, "kapanis_oran": 1.85, "bahis": 50.0, "durum": "TUTMADI"},
            {"oran": 2.1, "kapanis_oran": None, "bahis": 25.0, "durum": "BEKLIYOR"},
        ], baslangic_kasa=1000.0)
        self.assertEqual(oz["tutan"], 1)
        self.assertEqual(oz["tutmaz"], 1)
        self.assertEqual(oz["bekleyen"], 1)
        self.assertAlmostEqual(oz["net_kar"], 0.0)
        self.assertIsNotNone(oz["ort_clv_pct"])


if __name__ == "__main__":
    unittest.main()
