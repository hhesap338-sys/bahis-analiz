"""QuantBet Pro | Value Bet & UEFA Analiz Terminali (Streamlit Arayüzü)."""

from __future__ import annotations

import html
import json
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from quantbet.backtest import gercek_walk_forward_karne
from quantbet.config import (
    LIG_KALITE_CARPANI,
    UEFA_KUPALARI,
    ogrenilen_parametreleri_yukle,
    organizasyonlari_olustur,
)
from quantbet.context_analytics import (
    aciklanabilirlik_parcala,
    h2h_analizi,
    puan_durumu_hesapla,
)
from quantbet.data_loader import (
    fikstur_cek_football_data,
    fikstur_cek_odds_api,
    tum_avrupa_verilerini_indir,
)
from quantbet.external_data import (
    api_football_sakatlik_cek,
    clubelo_takim_bul,
    clubelo_verisi_cek,
    understat_tum_ligler_cek,
)
from quantbet.line_movement import _mac_anahtari, oran_hareketi_guncelle_ve_analiz
from quantbet.markets import korner_ve_kart_tahmini, lig_iy_gol_payi_hesapla
from quantbet.math_engine import (
    iteratif_katsayi_hesapla,
    mac_analiz_motoru,
    pi_rating_hesapla,
    portfoy_risk_olcekle,
)
from quantbet.meta_model import MetaStackingModel
from quantbet.risk_lab import (
    bahis_defteri_kaydet,
    bahis_defteri_ozeti,
    bahis_defteri_yukle,
    kalibrasyon_egri_hesapla,
    kombine_ev_hesapla,
    monte_carlo_simulasyon,
    oran_bandi_analizi,
)

# ==========================================================
# SAYFA AYARLARI
# ==========================================================
st.set_page_config(
    page_title="QuantBet Pro | Value Bet & UEFA Analiz Terminali",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================================
# ÖZEL KOYU SPOR ANALİTİĞİ TEMASI (CSS)
# ==========================================================
CUSTOM_CSS = """
<style>
.stApp {
    background: radial-gradient(circle at top right, #111c33 0%, #090e1a 55%, #060911 100%);
    color: #e2e8f0;
}
[data-testid="stSidebar"] {
    background-color: #0b1222;
    border-right: 1px solid #1e293b;
}
[data-testid="stHeader"] {
    background-color: rgba(9, 14, 26, 0.75);
    backdrop-filter: blur(8px);
}
.hero-box {
    background: linear-gradient(135deg, #111c35 0%, #0f172a 65%, #0a2220 100%);
    border: 1px solid #1e3a5f;
    border-radius: 16px;
    padding: 22px 26px;
    margin-bottom: 18px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
}
.hero-title {
    font-size: 1.85rem;
    font-weight: 800;
    letter-spacing: -0.5px;
    color: #f8fafc;
    margin: 0;
}
.hero-sub {
    color: #94a3b8;
    font-size: 0.92rem;
    margin-top: 6px;
    margin-bottom: 12px;
}
.pill-row { display: flex; flex-wrap: wrap; gap: 8px; }
.pill {
    display: inline-block;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    border: 1px solid #334155;
    background: rgba(30, 41, 59, 0.7);
    color: #cbd5e1;
}
.pill-green { border-color: #10b981; background: rgba(16, 185, 129, 0.14); color: #34d399; }
.pill-gold  { border-color: #f59e0b; background: rgba(245, 158, 11, 0.14); color: #fbbf24; }
.pill-blue  { border-color: #3b82f6; background: rgba(59, 130, 246, 0.14); color: #60a5fa; }
.pill-warn  { border-color: #f97316; background: rgba(249, 115, 22, 0.16); color: #fdba74; }
.pill-red   { border-color: #ef4444; background: rgba(239, 68, 68, 0.16); color: #fca5a5; }

.kpi-card {
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 14px;
    padding: 15px 17px;
    text-align: left;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
}
.kpi-label { font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.6px; color: #94a3b8; font-weight: 600; }
.kpi-val { font-size: 1.55rem; font-weight: 800; color: #f8fafc; margin-top: 4px; }
.kpi-sub { font-size: 0.76rem; color: #94a3b8; margin-top: 2px; }
.kpi-val-green { color: #34d399; }
.kpi-val-red { color: #f87171; }

.form-badge {
    display: inline-block; width: 20px; height: 20px; line-height: 20px;
    text-align: center; border-radius: 5px; font-size: 0.72rem; font-weight: 800; margin-right: 3px;
}
.f-g { background: rgba(16, 185, 129, 0.22); color: #34d399; border: 1px solid #10b981; }
.f-b { background: rgba(148, 163, 184, 0.22); color: #cbd5e1; border: 1px solid #64748b; }
.f-m { background: rgba(239, 68, 68, 0.22); color: #f87171; border: 1px solid #ef4444; }

.bet-card {
    background: linear-gradient(180deg, #111b30 0%, #0d1526 100%);
    border: 1px solid #1e3a5f;
    border-left: 4px solid #10b981;
    border-radius: 14px;
    padding: 16px 18px;
    margin-bottom: 14px;
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.3);
}
.bet-card-uefa { border-left-color: #f59e0b; }
.bet-top {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 8px; font-size: 0.78rem; color: #94a3b8; flex-wrap: wrap; gap: 6px;
}
.bet-league { font-weight: 700; color: #e2e8f0; }
.bet-teams { font-size: 1.15rem; font-weight: 800; color: #ffffff; margin-bottom: 8px; }
.bet-meta { display: flex; gap: 12px; flex-wrap: wrap; font-size: 0.8rem; color: #94a3b8; margin-bottom: 8px; }
.score-chip {
    display: inline-block; background: rgba(59, 130, 246, 0.14);
    border: 1px solid rgba(59, 130, 246, 0.35); color: #93c5fd;
    padding: 2px 8px; border-radius: 6px; font-size: 0.74rem; font-weight: 700; margin-right: 5px;
}
.prob-bar-wrap {
    display: flex; height: 8px; border-radius: 6px; overflow: hidden;
    background: #1e293b; margin-bottom: 6px; margin-top: 8px;
}
.prob-1 { background: #3b82f6; }
.prob-x { background: #64748b; }
.prob-2 { background: #ef4444; }
.prob-labels { display: flex; justify-content: space-between; font-size: 0.74rem; color: #94a3b8; margin-bottom: 10px; }
.bet-action {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
    background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.35);
    border-radius: 10px; padding: 10px 14px;
}
.bet-pick { font-size: 1.0rem; font-weight: 800; color: #34d399; }
.bet-numbers { font-size: 0.82rem; color: #d1fae5; font-weight: 600; }

.stTabs [data-baseweb="tab-list"] {
    gap: 8px; background-color: #0f172a; padding: 6px; border-radius: 12px; border: 1px solid #1e293b;
}
.stTabs [data-baseweb="tab"] { border-radius: 8px; color: #94a3b8; font-weight: 600; padding: 8px 16px; }
.stTabs [aria-selected="true"] { background-color: #1d4ed8 !important; color: #ffffff !important; }

.decision-play {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(6, 78, 59, 0.35));
    border: 1px solid #10b981; border-radius: 14px; padding: 18px 20px; margin-top: 14px;
}
.decision-pass {
    background: rgba(51, 65, 85, 0.35); border: 1px solid #475569;
    border-radius: 14px; padding: 18px 20px; margin-top: 14px;
}
.market-box {
    background: #0f172a; border: 1px solid #1e293b; border-radius: 12px; padding: 14px 16px; margin-top: 12px;
}
.disclaimer-bar {
    margin-top: 28px;
    padding: 12px 16px;
    border-radius: 10px;
    border: 1px solid #1e293b;
    background: rgba(15, 23, 42, 0.65);
    color: #94a3b8;
    font-size: 0.78rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

MODEL_PARAMS = ogrenilen_parametreleri_yukle()
ONAYLI_LIGLER, TUM_ORGANIZASYONLAR, TUM_VERI_LIGLERI = organizasyonlari_olustur(MODEL_PARAMS)


def _adil_oran(olasilik: float) -> float:
    return 1.0 / max(float(olasilik), 1e-6)


# ==========================================================
# CACHE'Lİ VERİ + MODEL EĞİTİM PİPELINE'I
# ==========================================================
@st.cache_data(ttl=21600, show_spinner=False)
def sistem_verilerini_yukle_ve_egit(model_params_imza: str) -> dict[str, Any]:
    """
    Tüm Avrupa liglerini indirir, İteratif Güç ve Pi-Rating modellerini cache'li olarak eğitir.
    UI etkileşimlerinde modellerin gereksiz yere baştan eğitilmesini engeller.
    """
    lig_params = json.loads(model_params_imza)
    lig_verileri, son_mac_haritasi, son5_form_haritasi, eksik_ligler = tum_avrupa_verilerini_indir(
        list(TUM_VERI_LIGLERI.keys())
    )

    lig_modelleri: dict[str, Any] = {}
    lig_pi_haritasi: dict[str, Any] = {}
    lig_takimlari: dict[str, set[str]] = {}
    avrupa_takim_indeksi: dict[str, dict[str, Any]] = {}
    toplam_mac_sayisi = 0

    for kod, df_l in lig_verileri.items():
        toplam_mac_sayisi += len(df_l)
        lig_p = lig_params.get(kod, {})
        ort_ev, ort_dep, kats = iteratif_katsayi_hesapla(
            df_l,
            decay_gun=float(lig_p.get("decay_gun", 0.0036)),
            prior_mac=float(lig_p.get("prior_mac", 7.0)),
            xg_payi=float(lig_p.get("xg_payi", 0.55)),
            iterasyon=16,
        )
        pi_map = pi_rating_hesapla(df_l)
        lig_modelleri[kod] = (ort_ev, ort_dep, kats)
        lig_pi_haritasi[kod] = pi_map
        lig_takimlari[kod] = set(df_l["HomeTeam"]).union(set(df_l["AwayTeam"]))

        son_sezon = df_l["Sezon"].max()
        aktif_takimlar = set(df_l[df_l["Sezon"] == son_sezon]["HomeTeam"]).union(
            set(df_l[df_l["Sezon"] == son_sezon]["AwayTeam"])
        )
        for t in aktif_takimlar:
            ev_h, ev_s, dep_h, dep_s = kats.get(t, (1.0, 1.0, 1.0, 1.0))
            pi_ev, pi_dep = pi_map.get(t, (0.0, 0.0))
            avrupa_takim_indeksi[t] = {
                "lig": kod,
                "lig_ad": TUM_VERI_LIGLERI[kod],
                "ev_h": ev_h,
                "ev_s": ev_s,
                "dep_h": dep_h,
                "dep_s": dep_s,
                "pi_ev": pi_ev,
                "pi_dep": pi_dep,
            }

    clubelo_haritasi, dinamik_lig_kalite, clubelo_aktif = clubelo_verisi_cek()
    understat_haritasi = understat_tum_ligler_cek(lig_takimlari)

    meta_modeller: dict[str, MetaStackingModel] = {}
    lig_puan_tablolari: dict[str, pd.DataFrame] = {}
    lig_iy_paylari: dict[str, tuple[float, float]] = {}

    for kod, df_l in lig_verileri.items():
        lig_puan_tablolari[kod] = puan_durumu_hesapla(df_l)
        lig_iy_paylari[kod] = lig_iy_gol_payi_hesapla(df_l)

    for kod in ONAYLI_LIGLER.keys():
        if kod in lig_verileri:
            mm = MetaStackingModel(reg_lambda=2.5).egit_walk_forward(
                lig_verileri[kod], ONAYLI_LIGLER[kod]
            )
            meta_modeller[kod] = mm

    return {
        "lig_verileri": lig_verileri,
        "son_mac_haritasi": son_mac_haritasi,
        "son5_form_haritasi": son5_form_haritasi,
        "eksik_ligler": eksik_ligler,
        "lig_modelleri": lig_modelleri,
        "lig_pi_haritasi": lig_pi_haritasi,
        "lig_takimlari": lig_takimlari,
        "avrupa_takim_indeksi": avrupa_takim_indeksi,
        "toplam_mac_sayisi": toplam_mac_sayisi,
        "clubelo_haritasi": clubelo_haritasi,
        "dinamik_lig_kalite": dinamik_lig_kalite,
        "clubelo_aktif": clubelo_aktif,
        "understat_haritasi": understat_haritasi,
        "meta_modeller": meta_modeller,
        "lig_puan_tablolari": lig_puan_tablolari,
        "lig_iy_paylari": lig_iy_paylari,
    }


@st.cache_data(ttl=21600, show_spinner=False)
def cached_kalibrasyon(
    lig_kodu: str,
    _df_lig: pd.DataFrame,
    mac_sayisi: int = 100,
) -> tuple[list[dict[str, Any]], float | None]:
    return kalibrasyon_egri_hesapla(_df_lig, ONAYLI_LIGLER[lig_kodu], mac_sayisi=mac_sayisi)


def skor_heatmap_html(heatmap: np.ndarray, ev_ad: str, dep_ad: str) -> str:
    """0-5 x 0-5 skor olasılığı matrisini koyu tema ısı haritası (HTML tablo) olarak üretir."""
    max_val = max(float(np.max(heatmap)), 1.0)
    baslik_cols = "".join(
        f'<th style="padding:5px 8px;color:#94a3b8;font-size:0.75rem;">{c}</th>'
        for c in range(heatmap.shape[1])
    )
    satirlar_html = []
    for r in range(heatmap.shape[0]):
        hucreler = [f'<th style="padding:5px 8px;color:#94a3b8;font-size:0.75rem;">{r}</th>']
        for c in range(heatmap.shape[1]):
            val = float(heatmap[r, c])
            yogunluk = min(1.0, val / max_val)
            alpha = 0.08 + 0.72 * yogunluk
            bg = f"rgba(16, 185, 129, {alpha:.2f})" if r > c else (
                f"rgba(100, 116, 139, {alpha:.2f})" if r == c else f"rgba(59, 130, 246, {alpha:.2f})"
            )
            txt_color = "#ffffff" if yogunluk > 0.35 else "#cbd5e1"
            hucreler.append(
                f'<td style="background:{bg};color:{txt_color};text-align:center;'
                f'padding:6px 8px;border-radius:6px;font-size:0.76rem;font-weight:700;">'
                f'%{val:.1f}</td>'
            )
        satirlar_html.append("<tr>" + "".join(hucreler) + "</tr>")

    return (
        '<div class="market-box">'
        f'<div style="font-size:0.82rem;color:#94a3b8;font-weight:700;margin-bottom:8px;">'
        f'🌡️ SKOR OLASILIĞI ISI HARİTASI (Satır: {html.escape(ev_ad)} | Sütun: {html.escape(dep_ad)})'
        '</div>'
        '<table style="width:100%;border-collapse:separate;border-spacing:4px;">'
        f'<thead><tr><th style="color:#64748b;font-size:0.72rem;">E\\D</th>{baslik_cols}</tr></thead>'
        f'<tbody>{"".join(satirlar_html)}</tbody>'
        '</table>'
        '<div style="font-size:0.72rem;color:#64748b;margin-top:6px;">'
        'Yeşil: Ev Galibiyeti &nbsp;|&nbsp; Gri: Beraberlik &nbsp;|&nbsp; Mavi: Deplasman Galibiyeti'
        '</div></div>'
    )


@st.cache_data(ttl=7200, show_spinner=False)
def cached_sakatlik_verisi(
    api_key: str,
    org_kodlari: tuple[str, ...],
    lig_takimlari_haritasi: dict[str, set[str]],
    avrupa_havuzu: set[str],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    return api_football_sakatlik_cek(api_key, list(org_kodlari), lig_takimlari_haritasi, avrupa_havuzu)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_fikstur_football_data(lig_kodlari: tuple[str, ...]) -> tuple[list[dict[str, Any]], str | None]:
    return fikstur_cek_football_data(list(lig_kodlari))


@st.cache_data(ttl=1800, show_spinner=False)
def cached_fikstur_odds_api(
    api_key: str,
    secili_orglar: tuple[str, ...],
    lig_takimlari_haritasi: dict[str, set[str]],
    avrupa_havuzu: set[str],
) -> tuple[list[dict[str, Any]], list[str], str | None]:
    return fikstur_cek_odds_api(
        api_key,
        list(secili_orglar),
        TUM_ORGANIZASYONLAR,
        lig_takimlari_haritasi,
        avrupa_havuzu,
    )


@st.cache_data(ttl=21600, show_spinner=False)
def cached_gecmis_karne(
    lig_kodu: str,
    _df_lig: pd.DataFrame,
    baslangic_kasa: float = 1000.0,
    mac_sayisi: int = 60,
    retrain_adim: int = 15,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    return gercek_walk_forward_karne(
        ONAYLI_LIGLER[lig_kodu],
        _df_lig,
        baslangic_kasa=baslangic_kasa,
        mac_sayisi=mac_sayisi,
        retrain_adim=retrain_adim,
    )


# ==========================================================
# GÜVENLİ (XSS KORUMALI) ARAYÜZ BİLEŞENLERİ
# ==========================================================
def animasyonlu_karne_bileseni(kayitlar: list[dict[str, Any]], baslangic_kasa: float) -> None:
    veri_json = json.dumps(kayitlar, ensure_ascii=False).replace("</", "<\\/")
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <style>
      * {{ box-sizing: border-box; font-family: 'Segoe UI', system-ui, sans-serif; }}
      body {{ margin: 0; padding: 6px; background: transparent; color: #e2e8f0; }}
      .wrap {{
        background: linear-gradient(180deg, #0f172a 0%, #090f1d 100%);
        border: 1px solid #1e3a5f; border-radius: 16px; padding: 18px;
        box-shadow: 0 12px 30px rgba(0,0,0,0.4);
      }}
      .top-bar {{
        display: flex; justify-content: space-between; align-items: center;
        flex-wrap: wrap; gap: 10px; margin-bottom: 14px;
      }}
      .title {{ font-size: 1.05rem; font-weight: 800; color: #f8fafc; }}
      .controls {{ display: flex; gap: 8px; align-items: center; }}
      .btn {{
        background: #1d4ed8; color: #fff; border: none; border-radius: 8px;
        padding: 7px 14px; font-weight: 700; font-size: 0.82rem; cursor: pointer;
        transition: transform 0.15s, background 0.2s;
      }}
      .btn:hover {{ background: #2563eb; transform: translateY(-1px); }}
      .btn-sec {{ background: #1e293b; border: 1px solid #334155; color: #cbd5e1; }}
      .btn-sec:hover {{ background: #334155; }}
      .stats-grid {{
        display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 14px;
      }}
      .stat {{
        background: #111c33; border: 1px solid #1e293b; border-radius: 12px; padding: 12px;
      }}
      .stat-lbl {{ font-size: 0.7rem; text-transform: uppercase; color: #94a3b8; font-weight: 700; }}
      .stat-val {{ font-size: 1.35rem; font-weight: 800; margin-top: 3px; transition: color 0.3s; }}
      .green {{ color: #34d399; }}
      .red {{ color: #f87171; }}
      .progress-outer {{
        height: 10px; background: #1e293b; border-radius: 999px; overflow: hidden; margin-bottom: 14px;
        display: flex;
      }}
      .bar-win {{ background: linear-gradient(90deg, #059669, #34d399); transition: width 0.35s ease; }}
      .bar-loss {{ background: linear-gradient(90deg, #dc2626, #f87171); transition: width 0.35s ease; }}
      .spark-wrap {{
        background: #0b1222; border: 1px solid #1e293b; border-radius: 12px;
        padding: 10px 12px; margin-bottom: 14px;
      }}
      .spark-title {{ font-size: 0.72rem; color: #94a3b8; font-weight: 700; margin-bottom: 6px; display:flex; justify-content:space-between; }}
      canvas {{ width: 100%; height: 90px; display: block; }}
      .feed {{
        max-height: 310px; overflow-y: auto; display: flex; flex-direction: column; gap: 8px;
        padding-right: 4px;
      }}
      .card {{
        display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
        padding: 10px 14px; border-radius: 10px; border: 1px solid #1e293b;
        background: #111b30; opacity: 0; transform: translateY(-10px) scale(0.98);
        animation: popIn 0.38s forwards ease-out;
      }}
      .card.win {{ border-left: 4px solid #10b981; box-shadow: 0 0 14px rgba(16, 185, 129, 0.14); }}
      .card.loss {{ border-left: 4px solid #ef4444; box-shadow: 0 0 14px rgba(239, 68, 68, 0.12); }}
      @keyframes popIn {{ to {{ opacity: 1; transform: translateY(0) scale(1); }} }}
      .badge {{ padding: 4px 10px; border-radius: 999px; font-size: 0.76rem; font-weight: 800; }}
      .badge-win {{ background: rgba(16,185,129,0.18); color: #34d399; border: 1px solid #10b981; }}
      .badge-loss {{ background: rgba(239,68,68,0.18); color: #f87171; border: 1px solid #ef4444; }}
      .m-left {{ display: flex; flex-direction: column; gap: 2px; }}
      .m-teams {{ font-weight: 800; font-size: 0.92rem; color: #f8fafc; }}
      .m-score {{ color: #60a5fa; font-size: 0.85rem; margin-left: 6px; }}
      .m-sub {{ font-size: 0.75rem; color: #94a3b8; }}
      .m-right {{ display: flex; align-items: center; gap: 10px; }}
      .net-txt {{ font-weight: 800; font-size: 0.88rem; min-width: 68px; text-align: right; }}
    </style>
    </head>
    <body>
    <div class="wrap">
      <div class="top-bar">
        <div class="title">🎬 Canlı Tahmin Sonuç Akışı &amp; Kasa Simülasyonu</div>
        <div class="controls">
          <button class="btn" onclick="startAnim()">▶ Tekrar Oynat</button>
          <button class="btn btn-sec" onclick="showAll()">⏭ Tümünü Göster</button>
        </div>
      </div>

      <div class="stats-grid">
        <div class="stat"><div class="stat-lbl">İşlenen Öneri</div><div class="stat-val" id="st-count">0 / 0</div></div>
        <div class="stat"><div class="stat-lbl">Tutan / Tutmaz</div><div class="stat-val"><span class="green" id="st-win">0</span> / <span class="red" id="st-loss">0</span></div></div>
        <div class="stat"><div class="stat-lbl">İsabet Oranı</div><div class="stat-val green" id="st-rate">%0.0</div></div>
        <div class="stat"><div class="stat-lbl">Canlı Kasa</div><div class="stat-val" id="st-kasa">{baslangic_kasa:.0f} ₺</div></div>
      </div>

      <div class="progress-outer">
        <div class="bar-win" id="bar-win" style="width:0%"></div>
        <div class="bar-loss" id="bar-loss" style="width:0%"></div>
      </div>

      <div class="spark-wrap">
        <div class="spark-title"><span>📈 Canlı Kasa Eğrisi</span><span id="st-pnl">Net: 0.0 ₺</span></div>
        <canvas id="kasaCanvas" width="900" height="90"></canvas>
      </div>

      <div class="feed" id="feed"></div>
    </div>

    <script>
      const DATA = {veri_json};
      const START_KASA = {float(baslangic_kasa)};
      let timer = null, idx = 0, wins = 0, losses = 0, kasaHistory = [START_KASA];

      function drawChart() {{
        const c = document.getElementById("kasaCanvas");
        const ctx = c.getContext("2d");
        const w = c.width, h = c.height;
        ctx.clearRect(0, 0, w, h);

        const minV = Math.min(...kasaHistory, START_KASA) * 0.985;
        const maxV = Math.max(...kasaHistory, START_KASA) * 1.015;
        const span = Math.max(maxV - minV, 1);

        const baseY = h - ((START_KASA - minV) / span) * (h - 16) - 8;
        ctx.strokeStyle = "rgba(148,163,184,0.35)";
        ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.moveTo(0, baseY); ctx.lineTo(w, baseY); ctx.stroke();
        ctx.setLineDash([]);

        if (kasaHistory.length < 2) return;
        const lastVal = kasaHistory[kasaHistory.length - 1];
        ctx.strokeStyle = lastVal >= START_KASA ? "#34d399" : "#f87171";
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        kasaHistory.forEach((v, i) => {{
          const x = (i / Math.max(DATA.length, 1)) * (w - 16) + 8;
          const y = h - ((v - minV) / span) * (h - 16) - 8;
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }});
        ctx.stroke();
      }}

      function appendItem(item) {{
        if (item.tuttu) wins++; else losses++;
        kasaHistory.push(item.kasa);

        const total = wins + losses;
        const rate = ((wins / total) * 100).toFixed(1);
        const pnlNum = item.kasa - START_KASA;
        const pnl = pnlNum.toFixed(1);

        document.getElementById("st-count").textContent = `${{total}} / ${{DATA.length}}`;
        document.getElementById("st-win").textContent = wins;
        document.getElementById("st-loss").textContent = losses;
        document.getElementById("st-rate").textContent = `%${{rate}}`;
        const kEl = document.getElementById("st-kasa");
        kEl.textContent = `${{item.kasa.toFixed(0)}} ₺`;
        kEl.className = "stat-val " + (item.kasa >= START_KASA ? "green" : "red");

        const pEl = document.getElementById("st-pnl");
        pEl.textContent = `Net: ${{pnlNum >= 0 ? "+" : ""}}${{pnl}} ₺`;
        pEl.style.color = pnlNum >= 0 ? "#34d399" : "#f87171";

        document.getElementById("bar-win").style.width = `${{(wins / Math.max(DATA.length, 1)) * 100}}%`;
        document.getElementById("bar-loss").style.width = `${{(losses / Math.max(DATA.length, 1)) * 100}}%`;

        const feed = document.getElementById("feed");
        const card = document.createElement("div");
        card.className = "card " + (item.tuttu ? "win" : "loss");

        const left = document.createElement("div");
        left.className = "m-left";

        const teams = document.createElement("div");
        teams.className = "m-teams";
        teams.textContent = item.mac;

        const scoreSpan = document.createElement("span");
        scoreSpan.className = "m-score";
        scoreSpan.textContent = `(${{item.skor}})`;
        teams.appendChild(scoreSpan);

        const sub = document.createElement("div");
        sub.className = "m-sub";
        const clvTxt = item.clv !== null && item.clv !== undefined ? ` • CLV: ${{item.clv >= 0 ? "+" : ""}}%${{item.clv}}` : "";
        sub.textContent = `${{item.tarih}} • Öneri: ${{item.secim}} @${{item.oran}} • Value: +%${{item.value}}${{clvTxt}} • Bahis: ${{item.bahis}} ₺`;

        left.appendChild(teams);
        left.appendChild(sub);

        const right = document.createElement("div");
        right.className = "m-right";

        const badge = document.createElement("span");
        badge.className = "badge " + (item.tuttu ? "badge-win" : "badge-loss");
        badge.textContent = item.tuttu ? "✅ TUTTU" : "❌ TUTMADI";

        const netSpan = document.createElement("span");
        netSpan.className = "net-txt " + (item.tuttu ? "green" : "red");
        const sign = item.net >= 0 ? "+" : "";
        netSpan.textContent = `${{sign}}${{item.net}} ₺`;

        right.appendChild(badge);
        right.appendChild(netSpan);

        card.appendChild(left);
        card.appendChild(right);
        feed.prepend(card);
        drawChart();
      }}

      function resetState() {{
        if (timer) clearInterval(timer);
        idx = 0; wins = 0; losses = 0; kasaHistory = [START_KASA];
        document.getElementById("feed").replaceChildren();
        document.getElementById("st-count").textContent = `0 / ${{DATA.length}}`;
        document.getElementById("st-win").textContent = "0";
        document.getElementById("st-loss").textContent = "0";
        document.getElementById("st-rate").textContent = "%0.0";
        document.getElementById("st-kasa").textContent = `${{START_KASA.toFixed(0)}} ₺`;
        document.getElementById("bar-win").style.width = "0%";
        document.getElementById("bar-loss").style.width = "0%";
        drawChart();
      }}

      function startAnim() {{
        resetState();
        if (!DATA.length) return;
        timer = setInterval(() => {{
          if (idx >= DATA.length) {{ clearInterval(timer); return; }}
          appendItem(DATA[idx]);
          idx++;
        }}, 450);
      }}

      function showAll() {{
        resetState();
        DATA.forEach(item => appendItem(item));
      }}

      startAnim();
    </script>
    </body>
    </html>
    """
    components.html(html_code, height=620, scrolling=False)


def form_html_uret(form_listesi: list[str]) -> str:
    if not form_listesi:
        return '<span style="color:#64748b;font-size:0.74rem;">Veri yok</span>'
    parcalar = []
    for f in form_listesi:
        cls = "f-g" if f == "G" else ("f-b" if f == "B" else "f-m")
        parcalar.append(f'<span class="form-badge {cls}">{html.escape(str(f))}</span>')
    return "".join(parcalar)


def render_bet_card(item: dict[str, Any]) -> None:
    is_uefa = item["tip"] == "uefa"
    card_cls = "bet-card bet-card-uefa" if is_uefa else "bet-card"
    lig_lbl = html.escape(f"{item['ikon']} {item['lig']}")
    mac_lbl = html.escape(item["mac"])
    not_lbl = html.escape(item["veri_notu"])
    k = item["karar"]
    p1_w = int(round(item["p1"] * 100))
    px_w = int(round(item["px"] * 100))
    p2_w = max(0, 100 - p1_w - px_w)

    skor_html = "".join(
        f'<span class="score-chip">{html.escape(s)} (%{p:.0f})</span>' for s, p in item["top3_skor"]
    )
    badges = ""
    if item["eksik_eslesme"]:
        badges += '<span class="pill pill-warn" style="padding:2px 8px;font-size:0.7rem;">⚠️ Eksik Eşleşme</span> '
    if item.get("yuksek_belirsizlik"):
        badges += f'<span class="pill pill-red" style="padding:2px 8px;font-size:0.7rem;">⚠️ Yüksek Piyasa Belirsizliği (±{item["belirsizlik"]:.1f}%)</span> '
    if k.get("steam_not"):
        steam_cls = "pill-green" if "Onaylı" in str(k["steam_not"]) else "pill-warn"
        badges += f'<span class="pill {steam_cls}" style="padding:2px 8px;font-size:0.7rem;">{html.escape(str(k["steam_not"]))}</span> '
    if item.get("sakat_ozet"):
        badges += f'<span class="pill pill-warn" style="padding:2px 8px;font-size:0.7rem;">🏥 {html.escape(str(item["sakat_ozet"]))}</span>'

    card_html = (
        f'<div class="{card_cls}">'
        f'<div class="bet-top">'
        f'<span class="bet-league">{lig_lbl} {badges}</span>'
        f'<span>📅 {html.escape(str(item["tarih"]))} &nbsp;|&nbsp; ⏱️ {html.escape(str(item["dinlenme"]))}</span>'
        f'</div>'
        f'<div class="bet-teams">{mac_lbl}</div>'
        f'<div class="bet-meta">'
        f'<span>🎯 xG: <b>{html.escape(str(item["xg"]))}</b></span>'
        f'<span>📈 2.5 Ü/A: <b>{html.escape(str(item["au_pct"]))}</b></span>'
        f'<span>⚽ KG Var: <b>%{item["pkg_var"]*100:.0f}</b></span>'
        f'<span>🛡️ 1X / X2: <b>%{item["cs_1x"]*100:.0f} / %{item["cs_x2"]*100:.0f}</b></span>'
        f'</div>'
        f'<div class="bet-meta">'
        f'<span>🔮 Olası Skorlar: {skor_html}</span>'
        f'<span>🧠 {not_lbl}</span>'
        f'</div>'
        f'<div class="prob-bar-wrap">'
        f'<div class="prob-1" style="width:{p1_w}%"></div>'
        f'<div class="prob-x" style="width:{px_w}%"></div>'
        f'<div class="prob-2" style="width:{p2_w}%"></div>'
        f'</div>'
        f'<div class="prob-labels">'
        f'<span>MS1 %{p1_w}</span><span>MSX %{px_w}</span><span>MS2 %{p2_w}</span>'
        f'</div>'
        f'<div class="bet-action">'
        f'<span class="bet-pick">✅ {html.escape(str(k["secim"]))} @{k["oran"]:.2f}</span>'
        f'<span class="bet-numbers">Adil: {k["adil"]:.2f} &nbsp;|&nbsp; Value: +%{k["value"]:.1f} &nbsp;|&nbsp; Kelly: {k["bahis_tl"]:.0f} ₺</span>'
        f'</div>'
        f'</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)


# ==========================================================
# VERİLERİ YÜKLE VE MODELLERİ CACHE'Lİ EĞİT
# ==========================================================
with st.spinner("Avrupa ligleri, ClubElo, Understat NPxG, Pi-Rating ve ML Meta-Model yükleniyor..."):
    imza = json.dumps(MODEL_PARAMS.get("ligler", {}), sort_keys=True)
    sistem = sistem_verilerini_yukle_ve_egit(imza)

lig_verileri = sistem["lig_verileri"]
son_mac_haritasi = sistem["son_mac_haritasi"]
son5_form_haritasi = sistem["son5_form_haritasi"]
eksik_ligler = sistem["eksik_ligler"]
lig_modelleri = sistem["lig_modelleri"]
lig_pi_haritasi = sistem["lig_pi_haritasi"]
lig_takimlari = sistem["lig_takimlari"]
avrupa_takim_indeksi = sistem["avrupa_takim_indeksi"]
toplam_mac_sayisi = sistem["toplam_mac_sayisi"]
clubelo_haritasi = sistem["clubelo_haritasi"]
dinamik_lig_kalite = sistem["dinamik_lig_kalite"]
clubelo_aktif = sistem["clubelo_aktif"]
understat_haritasi = sistem["understat_haritasi"]
meta_modeller = sistem["meta_modeller"]
lig_puan_tablolari = sistem["lig_puan_tablolari"]
lig_iy_paylari = sistem["lig_iy_paylari"]
avrupa_havuzu = set(avrupa_takim_indeksi.keys())

aktif_ml_sayisi = sum(1 for m in meta_modeller.values() if m.aktif)
understat_lig_sayisi = len(understat_haritasi)

# ==========================================================
# ÜST HERO BAŞLIK
# ==========================================================
clubelo_pill = (
    f'<span class="pill pill-green">🌍 ClubElo Aktif ({len(clubelo_haritasi)} Kulüp)</span>'
    if clubelo_aktif
    else '<span class="pill">🌍 ClubElo Yedek Mod</span>'
)
npxg_pill = (
    f'<span class="pill pill-blue">🎯 Understat NPxG ({understat_lig_sayisi}/5 Lig)</span>'
    if understat_lig_sayisi > 0
    else '<span class="pill">🎯 Şut Bazlı Vekil xG</span>'
)
ml_pill = f'<span class="pill pill-gold">🧠 ML Meta-Model ({aktif_ml_sayisi}/{len(meta_modeller)} Lig Onaylı)</span>'

hero_html = (
    '<div class="hero-box">'
    '<div class="hero-title">⚽ QuantBet Pro v2.1 — Value Bet &amp; UEFA Analiz Terminali</div>'
    '<div class="hero-sub">Dixon-Coles 10×10 + Pi-Rating + ClubElo + Understat Gerçek NPxG + Sharp Steam Radarı + L2 ML Stacking</div>'
    '<div class="pill-row">'
    f'<span class="pill pill-green">● Motor Aktif ({toplam_mac_sayisi:,} Maç)</span>'
    f'{clubelo_pill}'
    f'{npxg_pill}'
    f'{ml_pill}'
    f'<span class="pill">Son Kalibrasyon: {html.escape(str(MODEL_PARAMS.get("son_guncelleme", "-")))}</span>'
    '</div>'
    '</div>'
)
st.markdown(hero_html, unsafe_allow_html=True)

if eksik_ligler:
    eksik_adlar = ", ".join(TUM_VERI_LIGLERI.get(k, k) for k in eksik_ligler)
    st.warning(f"⚠️ Bazı lig verileri şu an indirilemedi ({eksik_adlar}). Diğer ligler normal çalışmaya devam ediyor.")

# ==========================================================
# SOL KONTROL PANELİ (SIDEBAR)
# ==========================================================
with st.sidebar:
    st.markdown("### ⚙️ Kontrol Paneli")
    kasa = st.number_input("💰 Güncel Kasa (₺)", min_value=100.0, value=1000.0, step=100.0)

    max_bulten_risk = st.slider(
        "🛡️ Maks. Bülten Risk Tavanı (%)",
        min_value=5,
        max_value=25,
        value=12,
        step=1,
        help="Aynı gün çok fazla Value fırsatı çıkarsa toplam bahis tutarını kasanın bu yüzdesiyle oransal olarak sınırlar.",
    )
    iddaa_iskonto = st.slider(
        "📉 İddaa Oran İskontosu (%)",
        min_value=0,
        max_value=15,
        value=0,
        step=1,
        help="Avrupa büro oranları İddaa'ya göre ortalama %5-%8 yüksektir. Canlı bültende İddaa'ya göre süzmek için %5-%7 yapabilirsiniz.",
    )
    eksik_veri_engelle = st.toggle(
        "🛡️ Eksik Eşleşmeli Maçları Engelle",
        value=True,
        help="Veritabanında karşılığı bulunmayan UEFA/dış lig takımlarına yanlışlıkla 'OYNA' sinyali üretilmesini önler.",
    )

    st.divider()
    st.markdown("**🚀 Ücretsiz Tahmin Katmanları**")
    clubelo_kullan = st.toggle("🌍 ClubElo Canlı Avrupa Gücü", value=True)
    understat_kullan = st.toggle("🎯 Understat Gerçek NPxG (Top 5)", value=True)
    ml_meta_kullan = st.toggle("🧠 ML Meta-Model (L2 Stacking)", value=True)

    varsayilan_af_key = ""
    try:
        varsayilan_af_key = st.secrets.get("API_FOOTBALL_KEY", "")
    except Exception:
        pass
    api_football_key = st.text_input(
        "🏥 API-Football Anahtarı (Opsiyonel, 100/gün ücretsiz)",
        value=varsayilan_af_key,
        type="password",
        help="Girildiğinde maç günündeki sakat ve cezalı oyuncuları çekerek xG ve uyarılara yansıtır.",
    )

    st.divider()
    veri_kaynagi = st.radio(
        "📡 Fikstür & Oran Kaynağı",
        ["The Odds API (Canlı + UEFA)", "Football-Data (Ücretsiz Ligler)"],
    )

    varsayilan_api_key = ""
    try:
        varsayilan_api_key = st.secrets.get("ODDS_API_KEY", "")
    except Exception:
        pass

    odds_api_key = ""
    secili_api_orglar = list(TUM_ORGANIZASYONLAR.keys())
    if veri_kaynagi == "The Odds API (Canlı + UEFA)":
        odds_api_key = st.text_input(
            "🔑 The Odds API Anahtarı",
            value=varsayilan_api_key,
            type="password",
            help="Secrets kısmına kaydettiyseniz otomatik dolu gelir.",
        )
        secili_api_orglar = st.multiselect(
            "🎯 Taranacak Organizasyonlar",
            options=list(TUM_ORGANIZASYONLAR.keys()),
            default=list(TUM_ORGANIZASYONLAR.keys()),
            format_func=lambda k: f"{TUM_ORGANIZASYONLAR[k]['ikon']} {TUM_ORGANIZASYONLAR[k]['ad']}",
        )

    if st.button("🔄 Verileri Şimdi Yenile", width="stretch"):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.markdown("**📌 Onaylı Ligler (Auto-ML)**")
    for kod, ayar in ONAYLI_LIGLER.items():
        st.caption(
            f"{ayar['ikon']} **{ayar['ad']}** — {', '.join(ayar['aktif'])} "
            f"(Piyasa %{int(ayar['piyasa_payi']*100)} | Pi %{int(ayar.get('pi_payi',0.18)*100)})"
        )

    st.markdown("**🏆 UEFA Kupaları (Çapraz-Lig)**")
    for kod, ayar in UEFA_KUPALARI.items():
        st.caption(f"{ayar['ikon']} **{ayar['ad']}** — {', '.join(ayar['aktif'])}")


# ==========================================================
# ANA SEKMELER
# ==========================================================
sekme1, sekme2, sekme3, sekme4, sekme5 = st.tabs([
    "🔥 Canlı Bülten & Fırsatlar",
    "🧮 Manuel İddaa Hesaplayıcı",
    "🎬 Tahmin Karnesi & Kalibrasyon",
    "📊 Güç Endeksi, Puan Durumu & Auto-ML",
    "🧪 Risk Laboratuvarı & Bahis Defteri",
])

# ----------------------------------------------------------
# SEKME 1: CANLI BÜLTEN & VALUE FIRSATLARI
# ----------------------------------------------------------
with sekme1:
    mac_listesi: list[dict[str, Any]] = []
    if veri_kaynagi == "Football-Data (Ücretsiz Ligler)":
        mac_listesi, hata = cached_fikstur_football_data(tuple(ONAYLI_LIGLER.keys()))
        if hata:
            st.warning(f"Fikstür uyarısı: {hata}")
        st.caption("ℹ️ Not: UEFA Kupaları fikstürü için sol menüden **The Odds API** seçin.")
    else:
        if not odds_api_key:
            st.info("🔑 Canlı lig ve UEFA oranlarını çekmek için sol menüden **The Odds API** anahtarınızı girin.")
        elif not secili_api_orglar:
            st.warning("Lütfen sol menüden en az bir lig veya UEFA kupası seçin.")
        else:
            mac_listesi, hatalar, kalan_kota = cached_fikstur_odds_api(
                odds_api_key, tuple(secili_api_orglar), lig_takimlari, avrupa_havuzu
            )
            if kalan_kota is not None:
                st.caption(f"📡 The Odds API kalan aylık istek hakkı: **{kalan_kota}**")
            for h in hatalar:
                st.warning(h)

    if iddaa_iskonto > 0:
        st.info(f"📉 **İddaa Marjı Filtresi Aktif:** Bülten oranlarına **-%{iddaa_iskonto}** iskonto uygulanarak Value hesabı yapılıyor.")

    if not mac_listesi:
        st.info(
            "Seçili kaynakta şu an yaklaşan maç bulunamadı. "
            "Hemen analiz yapmak için **🧮 Manuel İddaa Hesaplayıcı** veya **🎬 Tahmin Karnesi & Animasyon** sekmelerini inceleyebilirsiniz."
        )
    else:
        oran_hareket_haritasi = oran_hareketi_guncelle_ve_analiz(mac_listesi)
        sakatlik_haritasi: dict[str, dict[str, Any]] = {}
        if api_football_key:
            aktif_org_set = tuple(sorted({m["org"] for m in mac_listesi}))
            sakatlik_haritasi, af_hatalar = cached_sakatlik_verisi(
                api_football_key, aktif_org_set, lig_takimlari, avrupa_havuzu
            )
            for ah in af_hatalar:
                st.caption(f"ℹ️ {ah}")

        aktif_clubelo = clubelo_haritasi if clubelo_kullan else None
        aktif_kalite = dinamik_lig_kalite if clubelo_kullan else None
        aktif_understat = understat_haritasi if understat_kullan else None

        tum_analizler: list[dict[str, Any]] = []
        for m in mac_listesi:
            kod = m["org"]
            ayar = TUM_ORGANIZASYONLAR[kod]
            tarih = m["tarih"] if pd.notna(m["tarih"]) else pd.Timestamp.today()
            m_key = _mac_anahtari(kod, tarih, m["ev"], m["dep"])
            hareket = oran_hareket_haritasi.get(m_key)
            mm_lig = meta_modeller.get(kod) if (ml_meta_kullan and ayar["tip"] == "lig") else None

            res = mac_analiz_motoru(
                kod, m["ev"], m["dep"], tarih,
                m["o1"], m["ox"], m["o2"], m["oust"], m["oalt"],
                TUM_ORGANIZASYONLAR,
                lig_modelleri, lig_pi_haritasi, avrupa_takim_indeksi,
                son_mac_haritasi, son5_form_haritasi, kasa,
                sharp_o1=m.get("sharp_o1"), sharp_ox=m.get("sharp_ox"), sharp_o2=m.get("sharp_o2"),
                sharp_oust=m.get("sharp_oust"), sharp_oalt=m.get("sharp_oalt"),
                sharp_kaynak=m.get("sharp_kaynak", "Piyasa"),
                belirsizlik=m.get("belirsizlik", 0.0),
                iddaa_iskonto_pct=iddaa_iskonto,
                ev_eslesti=m.get("ev_eslesti", True),
                dep_eslesti=m.get("dep_eslesti", True),
                eksik_veri_engelle=eksik_veri_engelle,
                dinamik_lig_kalite=aktif_kalite,
                clubelo_haritasi=aktif_clubelo,
                understat_haritasi=aktif_understat,
                sakatlik_haritasi=sakatlik_haritasi or None,
                oran_hareketi=hareket,
                meta_model=mm_lig,
                puan_tablosu=lig_puan_tablolari.get(kod) if ayar["tip"] == "lig" else None,
                iy_gol_payi=lig_iy_paylari.get(kod, (0.44, 0.43)),
            )
            karar = res["karar"]
            top_skor_str = " | ".join(f"{s} (%{p:.0f})" for s, p in res["top3_skor"])
            bel_str = (
                f"⚠️ ±{res['belirsizlik']:.1f}%"
                if res["yuksek_belirsizlik"]
                else (f"±{res['belirsizlik']:.1f}%" if res["belirsizlik"] > 0 else "Net")
            )
            ev_sk = res["ev_sakat"]["sayisi"] if res.get("ev_sakat") else 0
            dep_sk = res["dep_sakat"]["sayisi"] if res.get("dep_sakat") else 0
            sakat_ozet = f"Eksik: {ev_sk} - {dep_sk}" if (ev_sk >= 2 or dep_sk >= 2) else ""
            steam_str = hareket["etiket"] if hareket else "-"

            tum_analizler.append({
                "kod": kod, "tip": ayar["tip"], "ikon": ayar["ikon"], "lig": ayar["ad"],
                "tarih": tarih.strftime("%Y-%m-%d"),
                "mac": f"{m['ev']} - {m['dep']}",
                "dinlenme": f"{int(res['d_ev'])}g vs {int(res['d_dep'])}g",
                "xg": f"{res['ev_xg']:.2f} - {res['dep_xg']:.2f}",
                "p1": res["p1"], "px": res["px"], "p2": res["p2"],
                "pkg_var": res["pkg_var"], "cs_1x": res["cs_1x"], "cs_x2": res["cs_x2"],
                "top3_skor": res["top3_skor"], "top_skor_str": top_skor_str,
                "ms_pct": f"{res['p1']*100:.0f}/{res['px']*100:.0f}/{res['p2']*100:.0f}",
                "au_pct": f"{res['pust']*100:.0f}/{res['palt']*100:.0f}",
                "kg_pct": f"%{res['pkg_var']*100:.0f} (Adil {_adil_oran(res['pkg_var']):.2f})",
                "cs_pct": f"1X %{res['cs_1x']*100:.0f} | X2 %{res['cs_x2']*100:.0f}",
                "belirsizlik": res["belirsizlik"],
                "yuksek_belirsizlik": res["yuksek_belirsizlik"],
                "belirsizlik_str": bel_str,
                "steam_str": steam_str,
                "sakat_ozet": sakat_ozet,
                "durum": "OYNA" if karar else "PAS",
                "karar": karar,
                "bahis_tl": round(karar["bahis_tl"], 1) if karar else 0.0,
                "value": karar["value"] if karar else 0.0,
                "veri_notu": res["veri_notu"],
                "eksik_eslesme": res["eksik_eslesme"],
            })

        f_col1, f_col2 = st.columns([2, 1])
        filtre_grup = f_col1.radio(
            "Görünüm Filtresi",
            ["Tümü", "🏆 Sadece UEFA Kupaları", "🏟️ Sadece Ligler"],
            horizontal=True, label_visibility="collapsed",
        )
        sadece_oyna = f_col2.toggle("Sadece OYNA Fırsatları", value=False)

        filtrelenmis = tum_analizler
        if filtre_grup == "🏆 Sadece UEFA Kupaları":
            filtrelenmis = [x for x in filtrelenmis if x["tip"] == "uefa"]
        elif filtre_grup == "🏟️ Sadece Ligler":
            filtrelenmis = [x for x in filtrelenmis if x["tip"] == "lig"]

        oyna_listesi = sorted(
            [x for x in filtrelenmis if x["durum"] == "OYNA"],
            key=lambda x: x["value"], reverse=True,
        )
        oyna_listesi, portfoy_olceklendi, olcek_orani = portfoy_risk_olcekle(
            oyna_listesi, kasa, max_toplam_risk_oran=max_bulten_risk / 100.0
        )

        # Portföy ölçeklemesi sonrası karar metinlerini güncel tutarlarla oluştur
        for x in filtrelenmis:
            k_obj = x["karar"]
            x["karar_metni"] = (
                f"✅ {k_obj['secim']} @{k_obj['oran']:.2f} (Adil: {k_obj['adil']:.2f} | +%{k_obj['value']:.1f} | {k_obj['bahis_tl']:.0f}₺)"
                if k_obj else ("🛡️ PAS (Eksik Eşleşme)" if (eksik_veri_engelle and x["eksik_eslesme"]) else "PAS")
            )

        if portfoy_olceklendi:
            st.warning(
                f"🛡️ **Portföy Risk Koruması Devrede:** Toplam bahis kasanın %{max_bulten_risk} tavanını aştığı için "
                f"tüm öneri tutarları oransal olarak **×{olcek_orani:.2f}** ölçeklendi."
            )

        eksik_sayisi = sum(1 for x in filtrelenmis if x["eksik_eslesme"])
        belirsiz_sayisi = sum(1 for x in filtrelenmis if x["yuksek_belirsizlik"])
        toplam_bahis = sum(x["bahis_tl"] for x in oyna_listesi)
        ort_val = float(np.mean([x["value"] for x in oyna_listesi])) if oyna_listesi else 0.0

        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Taranan Maç</div><div class="kpi-val">{len(filtrelenmis)}</div><div class="kpi-sub">Eksik: {eksik_sayisi} | Belirsiz: {belirsiz_sayisi}</div></div>',
            unsafe_allow_html=True,
        )
        k2.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Value Fırsat (OYNA)</div><div class="kpi-val kpi-val-green">{len(oyna_listesi)}</div><div class="kpi-sub">İskonto: -%{iddaa_iskonto}</div></div>',
            unsafe_allow_html=True,
        )
        k3.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Toplam Kelly Bahsi</div><div class="kpi-val">{toplam_bahis:.0f} ₺</div><div class="kpi-sub">Tavan: %{max_bulten_risk} ({kasa * max_bulten_risk / 100:.0f} ₺)</div></div>',
            unsafe_allow_html=True,
        )
        k4.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Ort. Value Avantajı</div><div class="kpi-val kpi-val-green">+%{ort_val:.1f}</div><div class="kpi-sub">Poisson + Pi-Rating Hibrit</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)

        if oyna_listesi:
            st.markdown("#### 🎯 Öne Çıkan Value Fırsatları (OYNA)")
            col_a, col_b = st.columns(2)
            for idx, item in enumerate(oyna_listesi):
                with col_a if idx % 2 == 0 else col_b:
                    render_bet_card(item)
        else:
            st.info("Bu filtrede şu an eşik üstü (+%4/+%5) Value fırsatı yakalanmadı.")

        st.markdown("#### 📋 Tüm Bülten Detay Tablosu")
        tablo_kaynak = oyna_listesi if sadece_oyna else filtrelenmis
        if tablo_kaynak:
            df_goster = pd.DataFrame([
                {
                    "Organizasyon": f"{x['ikon']} {x['lig']}",
                    "Tarih": x["tarih"],
                    "Maç": x["mac"],
                    "xG": x["xg"],
                    "1/X/2 %": x["ms_pct"],
                    "2.5 Ü/A %": x["au_pct"],
                    "KG Var": x["kg_pct"],
                    "Çifte Şans": x["cs_pct"],
                    "Olası Skorlar": x["top_skor_str"],
                    "Oran Hareketi": x["steam_str"],
                    "Piyasa Netliği": x["belirsizlik_str"],
                    "Model": x["veri_notu"],
                    "Sistem Kararı": x["karar_metni"],
                }
                for x in tablo_kaynak
            ])
            st.dataframe(df_goster, width="stretch", hide_index=True)


# ----------------------------------------------------------
# SEKME 2: MANUEL İDDAA HESAPLAYICI
# ----------------------------------------------------------
with sekme2:
    st.markdown("#### 🧮 Anlık İddaa / Büro Oranı Value Hesaplayıcı")
    st.caption(
        "Hibrit (Dixon-Coles 10×10 + Pi-Rating), Power Devig, büro marjı (vig) göstergesi, "
        "opsiyonel Sharp/Pinnacle çıpalama, KG Var/Yok, Çifte Şans ve ilk 3 skor."
    )

    mevcut_orglar = [
        k for k, v in TUM_ORGANIZASYONLAR.items()
        if v["tip"] == "uefa" or k in lig_verileri
    ]

    if not mevcut_orglar:
        st.error("Lig verileri indirilemediği için manuel hesaplayıcı şu an kullanılamıyor.")
    else:
        secili_org = st.selectbox(
            "Organizasyon Seçin",
            options=mevcut_orglar,
            format_func=lambda k: (
                f"{TUM_ORGANIZASYONLAR[k]['ikon']} {TUM_ORGANIZASYONLAR[k]['ad']} "
                f"— Aktif: {', '.join(TUM_ORGANIZASYONLAR[k]['aktif'])}"
            ),
        )

        ayar_m = TUM_ORGANIZASYONLAR[secili_org]
        if ayar_m["tip"] == "lig":
            df_secili = lig_verileri[secili_org]
            son_sez = df_secili["Sezon"].max()
            secim_takimlari = sorted(
                set(df_secili[df_secili["Sezon"] == son_sez]["HomeTeam"]).union(
                    set(df_secili[df_secili["Sezon"] == son_sez]["AwayTeam"])
                )
            )
            etiket_fn = lambda t: t
        else:
            secim_takimlari = sorted(avrupa_havuzu)
            etiket_fn = lambda t: f"{t} ({avrupa_takim_indeksi[t]['lig_ad']})"

        if len(secim_takimlari) < 2:
            st.warning("Bu organizasyon için yeterli takım verisi bulunamadı.")
        else:
            col_ev, col_dep, col_tar = st.columns([2, 2, 1.3])
            ev_sec = col_ev.selectbox("🏠 Ev Sahibi", secim_takimlari, index=0, format_func=etiket_fn)
            dep_sec = col_dep.selectbox("✈️ Deplasman", secim_takimlari, index=1, format_func=etiket_fn)
            mac_tarihi = col_tar.date_input("📅 Maç Tarihi", value=pd.Timestamp.today().date())

            st.markdown("**Oynayacağınız Büro / İddaa Oranları** *(KG Var/Yok opsiyoneldir; 0 bırakılırsa sadece adil oran hesaplanır)*")
            o1_c, o2_c, o3_c, o4_c, o5_c, o6_c, o7_c = st.columns(7)
            o1_in = o1_c.number_input("MS 1", min_value=1.01, value=1.85, step=0.05)
            ox_in = o2_c.number_input("MS X", min_value=1.01, value=3.40, step=0.05)
            o2_in = o3_c.number_input("MS 2", min_value=1.01, value=3.80, step=0.05)
            oust_in = o4_c.number_input("2.5 ÜST", min_value=1.01, value=1.75, step=0.05)
            oalt_in = o5_c.number_input("2.5 ALT", min_value=1.01, value=1.95, step=0.05)
            okgv_in = o6_c.number_input("KG VAR", min_value=0.0, value=0.0, step=0.05)
            okgy_in = o7_c.number_input("KG YOK", min_value=0.0, value=0.0, step=0.05)

            ayri_sharp = st.toggle(
                "🎯 Sharp / Pinnacle Referans Oranını Ayrı Gir (Önerilir)",
                value=False,
                help="İddaa gibi yüksek marjlı (%10+ vig) oranları hem hedef hem de piyasa çıpası olarak kullanmak Value sinyalini bastırır. Pinnacle oranlarını ayrı girerek daha gerçekçi ölçüm yapabilirsiniz.",
            )
            s_o1_arg = s_ox_arg = s_o2_arg = s_oust_arg = s_oalt_arg = None
            sharp_etiket = "Power Devig (Girilen Oran)"
            if ayri_sharp:
                sc1, sc2, sc3, sc4, sc5 = st.columns(5)
                s_o1_arg = sc1.number_input("Sharp MS 1", min_value=1.01, value=round(o1_in * 1.05, 2), step=0.05)
                s_ox_arg = sc2.number_input("Sharp MS X", min_value=1.01, value=round(ox_in * 1.05, 2), step=0.05)
                s_o2_arg = sc3.number_input("Sharp MS 2", min_value=1.01, value=round(o2_in * 1.05, 2), step=0.05)
                s_oust_arg = sc4.number_input("Sharp 2.5 ÜST", min_value=1.01, value=round(oust_in * 1.05, 2), step=0.05)
                s_oalt_arg = sc5.number_input("Sharp 2.5 ALT", min_value=1.01, value=round(oalt_in * 1.05, 2), step=0.05)
                sharp_etiket = "Ayrı Sharp Çıpa"

            st.markdown("**🏥 Manuel Kadro / Sakatlık / Rotasyon Etkisi** *(Son dakika eksik veya rotasyon haberlerini xG'ye anında yansıtın)*")
            kadro_c1, kadro_c2 = st.columns(2)
            manuel_ev_etki = kadro_c1.slider(
                f"Ev ({ev_sec}) Kadro Etkisi (%)",
                min_value=-15, max_value=10, value=0, step=1,
                help="Önemli golcü/oyun kurucu eksikse -%5 ile -%12 arası seçebilirsiniz.",
            )
            manuel_dep_etki = kadro_c2.slider(
                f"Deplasman ({dep_sec}) Kadro Etkisi (%)",
                min_value=-15, max_value=10, value=0, step=1,
                help="Önemli eksik veya rotasyon varsa -%5 ile -%12 arası seçebilirsiniz.",
            )

            if st.button("🔍 Maçı Analiz Et", type="primary", width="stretch"):
                if ev_sec == dep_sec:
                    st.error("Ev sahibi ve deplasman takımı aynı olamaz.")
                else:
                    kgv_arg = okgv_in if okgv_in > 1.01 else np.nan
                    kgy_arg = okgy_in if okgy_in > 1.01 else np.nan
                    sakat_m: dict[str, dict[str, Any]] | None = None
                    if api_football_key:
                        sakat_m, _ = cached_sakatlik_verisi(
                            api_football_key, (secili_org,), lig_takimlari, avrupa_havuzu
                        )

                    res = mac_analiz_motoru(
                        secili_org, ev_sec, dep_sec, pd.Timestamp(mac_tarihi),
                        o1_in, ox_in, o2_in, oust_in, oalt_in,
                        TUM_ORGANIZASYONLAR,
                        lig_modelleri, lig_pi_haritasi, avrupa_takim_indeksi,
                        son_mac_haritasi, son5_form_haritasi, kasa,
                        sharp_o1=s_o1_arg, sharp_ox=s_ox_arg, sharp_o2=s_o2_arg,
                        sharp_oust=s_oust_arg, sharp_oalt=s_oalt_arg,
                        sharp_kaynak=sharp_etiket,
                        okg_var=kgv_arg, okg_yok=kgy_arg,
                        iddaa_iskonto_pct=0.0,
                        eksik_veri_engelle=False,
                        dinamik_lig_kalite=dinamik_lig_kalite if clubelo_kullan else None,
                        clubelo_haritasi=clubelo_haritasi if clubelo_kullan else None,
                        understat_haritasi=understat_haritasi if understat_kullan else None,
                        sakatlik_haritasi=sakat_m or None,
                        manuel_ev_etki_pct=float(manuel_ev_etki),
                        manuel_dep_etki_pct=float(manuel_dep_etki),
                        meta_model=meta_modeller.get(secili_org) if (ml_meta_kullan and ayar_m["tip"] == "lig") else None,
                        puan_tablosu=lig_puan_tablolari.get(secili_org) if ayar_m["tip"] == "lig" else None,
                        iy_gol_payi=lig_iy_paylari.get(secili_org, (0.44, 0.43)),
                    )

                    if res.get("ms_marj_pct") is not None:
                        marj_val = res["ms_marj_pct"]
                        if marj_val >= 8.0 and not ayri_sharp:
                            st.info(
                                f"ℹ️ Girilen MS oranlarının büro marjı (Vig): **%{marj_val:.1f}**. "
                                "Yüksek marjlı büro oranları çıpa olarak kullanıldığında gerçek Value gizlenebilir; mümkünse Pinnacle oranlarını ayrı girin."
                            )
                        else:
                            st.caption(f"📊 Girilen MS Büro Marjı (Overround / Vig): **%{marj_val:.2f}**")

                    elo_sub = (
                        f" | Elo: {res['ev_elo']:.0f} vs {res['dep_elo']:.0f}"
                        if (res.get("ev_elo") is not None and res.get("dep_elo") is not None) else ""
                    )
                    m1, m2, m3, m4 = st.columns(4)
                    m1.markdown(
                        f'<div class="kpi-card"><div class="kpi-label">Beklenen Gol (xG)</div><div class="kpi-val">{res["ev_xg"]:.2f} - {res["dep_xg"]:.2f}</div><div class="kpi-sub">Pi: {res["ev_pi"]:+.2f} vs {res["dep_pi"]:+.2f}{elo_sub}</div></div>',
                        unsafe_allow_html=True,
                    )
                    m2.markdown(
                        f'<div class="kpi-card"><div class="kpi-label">MS 1 / X / 2</div><div class="kpi-val">{res["p1"]*100:.0f} / {res["px"]*100:.0f} / {res["p2"]*100:.0f}%</div><div class="kpi-sub">Adil: {_adil_oran(res["p1"]):.2f} / {_adil_oran(res["px"]):.2f} / {_adil_oran(res["p2"]):.2f}</div></div>',
                        unsafe_allow_html=True,
                    )
                    m3.markdown(
                        f'<div class="kpi-card"><div class="kpi-label">2.5 ÜST / ALT</div><div class="kpi-val">{res["pust"]*100:.0f} / {res["palt"]*100:.0f}%</div><div class="kpi-sub">Adil: {_adil_oran(res["pust"]):.2f} / {_adil_oran(res["palt"]):.2f}</div></div>',
                        unsafe_allow_html=True,
                    )
                    m4.markdown(
                        f'<div class="kpi-card"><div class="kpi-label">KG VAR / YOK</div><div class="kpi-val">{res["pkg_var"]*100:.0f} / {res["pkg_yok"]*100:.0f}%</div><div class="kpi-sub">Adil: {_adil_oran(res["pkg_var"]):.2f} / {_adil_oran(res["pkg_yok"]):.2f}</div></div>',
                        unsafe_allow_html=True,
                    )

                    f_c1, f_c2 = st.columns(2)
                    with f_c1:
                        st.markdown(
                            f'<div class="market-box">'
                            f'<div style="font-size:0.82rem;color:#94a3b8;font-weight:700;margin-bottom:8px;">📈 SON 5 LİG MAÇI FORMU &amp; DİNLENME</div>'
                            f'<div style="margin-bottom:6px;"><b>{html.escape(ev_sec)}</b> ({int(res["d_ev"])}g): &nbsp; {form_html_uret(res["ev_form"])}</div>'
                            f'<div><b>{html.escape(dep_sec)}</b> ({int(res["d_dep"])}g): &nbsp; {form_html_uret(res["dep_form"])}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                    with f_c2:
                        skor_rozet = "".join(
                            f'<span class="score-chip" style="font-size:0.85rem;padding:4px 10px;">{html.escape(s)} (%{p:.1f})</span>'
                            for s, p in res["top3_skor"]
                        )
                        st.markdown(
                            f'<div class="market-box">'
                            f'<div style="font-size:0.82rem;color:#94a3b8;font-weight:700;margin-bottom:8px;">🔮 EN OLASI 3 SKOR &amp; ÇİFTE ŞANS ADİL ORANLAR</div>'
                            f'<div style="margin-bottom:8px;">{skor_rozet}</div>'
                            f'<div style="font-size:0.84rem;color:#cbd5e1;">'
                            f'<b>1X:</b> %{res["cs_1x"]*100:.0f} (Adil {_adil_oran(res["cs_1x"]):.2f}) &nbsp;|&nbsp; '
                            f'<b>X2:</b> %{res["cs_x2"]*100:.0f} (Adil {_adil_oran(res["cs_x2"]):.2f}) &nbsp;|&nbsp; '
                            f'<b>12:</b> %{res["cs_12"]*100:.0f} (Adil {_adil_oran(res["cs_12"]):.2f})'
                            f'</div></div>',
                            unsafe_allow_html=True,
                        )

                    karar = res["karar"]
                    if karar:
                        st.markdown(
                            f'<div class="decision-play">'
                            f'<div style="font-size:1.2rem;font-weight:800;color:#34d399;">✅ OYNA: {html.escape(str(karar["secim"]))} @{karar["oran"]:.2f}</div>'
                            f'<div style="margin-top:6px;color:#e2e8f0;">'
                            f'Adil Oran: <b>{karar["adil"]:.2f}</b> &nbsp;|&nbsp; '
                            f'Value Avantajı: <b>+%{karar["value"]:.1f}</b> &nbsp;|&nbsp; '
                            f'Önerilen Çeyrek Kelly Bahsi: <b>{karar["bahis_tl"]:.0f} ₺</b> &nbsp;|&nbsp; '
                            f'Model: <i>{html.escape(res["veri_notu"])}</i>'
                            f'</div></div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f'<div class="decision-pass">'
                            f'<div style="font-size:1.1rem;font-weight:800;color:#cbd5e1;">⛔ PAS — Değerli Oran Yok</div>'
                            f'<div style="margin-top:4px;color:#94a3b8;">'
                            f'Onaylı piyasalarda yeterli Value (+%4/+%5) veya güvenli oran aralığı oluşmadı. '
                            f'(Model: {html.escape(res["veri_notu"])})'
                            f'</div></div>',
                            unsafe_allow_html=True,
                        )

                    # ---- PAKET 1 & 2: AÇIKLANABİLİRLİK, ISI HARİTASI, GENİŞ PİYASALAR, H2H & MOTİVASYON ----
                    st.markdown("<br>", unsafe_allow_html=True)
                    det_c1, det_c2 = st.columns([1.15, 1.0])
                    with det_c1:
                        aciklama = aciklanabilirlik_parcala(res)
                        st.markdown("##### 🔍 Neden Bu Tahmin? (Katman Parçalaması)")
                        st.dataframe(pd.DataFrame(aciklama["katmanlar"]), width="stretch", hide_index=True)
                        for madde in aciklama["nedenler"]:
                            st.markdown(f"- {madde}")
                    with det_c2:
                        gp = res["genis_piyasalar"]
                        st.markdown(skor_heatmap_html(gp["skor_heatmap"], ev_sec, dep_sec), unsafe_allow_html=True)

                    with st.expander("📐 Genişletilmiş Piyasalar: Asya Handikap, 1.5/3.5 Alt-Üst, İlk Yarı, Korner & Kart", expanded=True):
                        gp = res["genis_piyasalar"]
                        p_col1, p_col2, p_col3 = st.columns(3)
                        with p_col1:
                            st.markdown("**⚖️ Asya Handikap (Adil Oranlar)**")
                            ah_df = pd.DataFrame([
                                {
                                    "Çizgi (Ev)": f"{x['handikap']:+.2f}" if x["handikap"] != 0 else "0.00 (DNB)",
                                    "Ev %": f"%{x['ev_efektif_p']*100:.1f}",
                                    "Ev Adil": x["ev_adil"],
                                    "Dep Adil": x["dep_adil"],
                                    "İade %": f"%{x['iade']*100:.0f}",
                                }
                                for x in gp["asya_handikap"]
                                if x["handikap"] in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
                            ])
                            st.dataframe(ah_df, width="stretch", hide_index=True)
                        with p_col2:
                            st.markdown("**🎯 Ek Alt/Üst & Takım Golleri**")
                            ek_rows = [
                                {"Piyasa": k_ad, "Olasılık": f"%{v['p']*100:.1f}", "Adil Oran": v["adil"]}
                                for k_ad, v in {**gp["alt_ust"], **gp["takim_gol"]}.items()
                            ]
                            st.dataframe(pd.DataFrame(ek_rows), width="stretch", hide_index=True)
                        with p_col3:
                            iy = gp["ilk_yari"]
                            st.markdown("**⏱️ İlk Yarı (İY) & Korner/Kart**")
                            iy_rows = [
                                {"Piyasa": "İY 1", "Olasılık": f"%{iy['iy_1']*100:.1f}", "Adil Oran": iy["iy_1_adil"]},
                                {"Piyasa": "İY X", "Olasılık": f"%{iy['iy_x']*100:.1f}", "Adil Oran": iy["iy_x_adil"]},
                                {"Piyasa": "İY 2", "Olasılık": f"%{iy['iy_2']*100:.1f}", "Adil Oran": iy["iy_2_adil"]},
                                {"Piyasa": "İY 0.5 ÜST", "Olasılık": f"%{iy['iy_05_ust']*100:.1f}", "Adil Oran": iy["iy_05_adil"]},
                                {"Piyasa": "İY 1.5 ÜST", "Olasılık": f"%{iy['iy_15_ust']*100:.1f}", "Adil Oran": iy["iy_15_adil"]},
                            ]
                            if ayar_m["tip"] == "lig" and secili_org in lig_verileri:
                                kk = korner_ve_kart_tahmini(lig_verileri[secili_org], ev_sec, dep_sec)
                                if kk.get("korner_mevcut"):
                                    iy_rows.append({
                                        "Piyasa": f"Korner 9.5 ÜST (Bek: {kk['bek_toplam_korner']})",
                                        "Olasılık": f"%{kk['korner_95_ust']*100:.1f}",
                                        "Adil Oran": kk["korner_95_adil"],
                                    })
                                if kk.get("kart_mevcut"):
                                    iy_rows.append({
                                        "Piyasa": f"Kart 3.5 ÜST (Bek: {kk['bek_toplam_kart']})",
                                        "Olasılık": f"%{kk['kart_35_ust']*100:.1f}",
                                        "Adil Oran": kk["kart_35_adil"],
                                    })
                            st.dataframe(pd.DataFrame(iy_rows), width="stretch", hide_index=True)

                    if ayar_m["tip"] == "lig" and secili_org in lig_verileri:
                        mot = res.get("motivasyon", {})
                        h2h = h2h_analizi(lig_verileri[secili_org], ev_sec, dep_sec)
                        hm1, hm2 = st.columns(2)
                        with hm1:
                            if mot.get("mevcut"):
                                st.markdown(
                                    f'<div class="market-box">'
                                    f'<div style="font-size:0.82rem;color:#94a3b8;font-weight:700;margin-bottom:8px;">🏆 PUAN DURUMU &amp; MOTİVASYON (Sezon %{mot["sezon_ilerleyis_pct"]:.0f})</div>'
                                    f'<div style="margin-bottom:6px;"><b>{html.escape(ev_sec)}</b>: #{mot["ev_sira"]} ({mot["ev_puan"]} puan) — {html.escape(mot["ev_durum"])}</div>'
                                    f'<div><b>{html.escape(dep_sec)}</b>: #{mot["dep_sira"]} ({mot["dep_puan"]} puan) — {html.escape(mot["dep_durum"])}</div>'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )
                        with hm2:
                            if h2h.get("mac_sayisi", 0) > 0:
                                son_h2h_str = " &nbsp;|&nbsp; ".join(
                                    f'{html.escape(x["mac"])}' for x in h2h["son_maclar"][:3]
                                )
                                st.markdown(
                                    f'<div class="market-box">'
                                    f'<div style="font-size:0.82rem;color:#94a3b8;font-weight:700;margin-bottom:8px;">⚔️ KAFA KAFAYA (H2H — Son {h2h["mac_sayisi"]} Maç)</div>'
                                    f'<div style="margin-bottom:6px;">Galibiyet: <b>{h2h["ev_galibiyet"]}G - {h2h["beraberlik"]}B - {h2h["dep_galibiyet"]}M</b> &nbsp;|&nbsp; Ort. Gol: <b>{h2h["ort_gol"]}</b> &nbsp;|&nbsp; 2.5 Üst: <b>%{h2h["ust25_pct"]:.0f}</b> &nbsp;|&nbsp; KG Var: <b>%{h2h["kg_var_pct"]:.0f}</b></div>'
                                    f'<div style="font-size:0.78rem;color:#cbd5e1;">{son_h2h_str}</div>'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )


# ----------------------------------------------------------
# SEKME 3: ANİMASYONLU GERÇEK WALK-FORWARD TAHMİN KARNESİ
# ----------------------------------------------------------
with sekme3:
    st.markdown("#### 🎬 Gerçek Expanding Walk-Forward Tahmin Karnesi")
    st.caption(
        "Model ve Pi-Rating her 15 maçta yalnızca geçmiş verilerle yeniden eğitilir; dinlenme günü canlı motorla birebir uygulanır. "
        "Not: `model_params.json` hiperparametreleri haftalık olarak geçmiş veride kalibre edildiği için çok kısa pencerelerde hafif hiperparametre yanlılığı bulunabilir."
    )

    karne_secenekler = [k for k in ONAYLI_LIGLER.keys() if k in lig_verileri]
    if not karne_secenekler:
        st.warning("Onaylı lig verileri indirilemediği için karne oluşturulamadı.")
    else:
        c_l, c_m = st.columns([2, 1])
        karne_lig = c_l.selectbox(
            "Karne Ligi Seçin",
            options=karne_secenekler,
            format_func=lambda k: f"{ONAYLI_LIGLER[k]['ikon']} {ONAYLI_LIGLER[k]['ad']}",
        )
        karne_pencere = c_m.slider("Taranacak Son Maç Sayısı", min_value=30, max_value=120, value=60, step=10)

        kayitlar, ozet = cached_gecmis_karne(
            karne_lig, lig_verileri[karne_lig], baslangic_kasa=kasa, mac_sayisi=karne_pencere
        )
        if not kayitlar:
            st.info("Bu pencerede sistemin eşik üstü 'OYNA' önerisi verdiği maç bulunamadı. Maç sayısını artırmayı deneyin.")
        else:
            yield_cls = "kpi-val-green" if ozet["yield_pct"] >= 0 else "kpi-val-red"
            clv_val = ozet.get("ort_clv_pct")
            clv_txt = f"{clv_val:+.2f}%" if clv_val is not None else "-"
            clv_cls = "kpi-val-green" if (clv_val is not None and clv_val >= 0) else "kpi-val-red"

            mod_ll = ozet.get("model_logloss")
            mkt_ll = ozet.get("piyasa_logloss")
            mod_ll_txt = f"{mod_ll:.4f}" if mod_ll is not None else "-"
            ll_sub = (
                f"Piyasa: {mkt_ll:.4f} (Fark: {mod_ll - mkt_ll:+.4f})"
                if (mod_ll is not None and mkt_ll is not None) else "Benchmark bekleniyor"
            )
            ll_cls = "kpi-val-green" if (mod_ll is not None and mkt_ll is not None and mod_ll <= mkt_ll) else ""

            b1, b2, b3, b4 = st.columns(4)
            b1.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Yield (Ciro Getirisi)</div><div class="kpi-val {yield_cls}">{ozet["yield_pct"]:+.2f}%</div><div class="kpi-sub">ROI: {ozet["roi_pct"]:+.1f}% | Ciro: {ozet["toplam_yatirilan"]:.0f} ₺</div></div>',
                unsafe_allow_html=True,
            )
            b2.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Maks. Drawdown</div><div class="kpi-val kpi-val-red">-{ozet["max_drawdown_pct"]:.1f}%</div><div class="kpi-sub">Zirveden en derin düşüş</div></div>',
                unsafe_allow_html=True,
            )
            b3.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Ort. Kapanış Değeri (CLV)</div><div class="kpi-val {clv_cls}">{clv_txt}</div><div class="kpi-sub">Pinnacle kapanışına göre</div></div>',
                unsafe_allow_html=True,
            )
            b4.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Walk-Forward Log-Loss</div><div class="kpi-val {ll_cls}">{mod_ll_txt}</div><div class="kpi-sub">{ll_sub}</div></div>',
                unsafe_allow_html=True,
            )

            st.markdown("<br>", unsafe_allow_html=True)
            animasyonlu_karne_bileseni(kayitlar, kasa)

            with st.expander("📋 Tüm Karne Satırlarını Tablo Olarak Gör"):
                df_k = pd.DataFrame(kayitlar)
                df_k["Sonuç"] = df_k["tuttu"].map({True: "✅ TUTTU", False: "❌ TUTMADI"})
                st.dataframe(
                    df_k[["tarih", "mac", "skor", "secim", "oran", "value", "clv", "bahis", "Sonuç", "net", "kasa"]],
                    width="stretch",
                    hide_index=True,
                )

            st.divider()
            st.markdown("#### 📐 Model Kalibrasyon Eğrisi & Oran Bandı Kârlılık Analizi")
            kc1, kc2 = st.columns(2)
            with kc1:
                kal_tablo, ece_val = cached_kalibrasyon(karne_lig, lig_verileri[karne_lig], mac_sayisi=max(80, karne_pencere))
                if kal_tablo:
                    ece_txt = f"ECE (Beklenen Kalibrasyon Hatası): **%{ece_val:.2f}** *(düşük iyidir)*" if ece_val is not None else ""
                    st.caption(f"Modelin olasılık güvenilirliği — {ece_txt}")
                    df_kal = pd.DataFrame(kal_tablo)
                    st.dataframe(df_kal, width="stretch", hide_index=True)
                    st.line_chart(df_kal.set_index("Olasılık Dilimi")[["Model Tahmini (%)", "Gerçekleşen (%)"]])
            with kc2:
                bant_tablo, piyasa_tablo = oran_bandi_analizi(kayitlar)
                st.caption("Hangi oran bandı ve piyasa kâr/zarar üretiyor?")
                if bant_tablo:
                    st.markdown("**Oran Bandına Göre Kârlılık**")
                    st.dataframe(pd.DataFrame(bant_tablo), width="stretch", hide_index=True)
                if piyasa_tablo:
                    st.markdown("**Piyasa Türüne Göre Kârlılık**")
                    st.dataframe(pd.DataFrame(piyasa_tablo), width="stretch", hide_index=True)


# ----------------------------------------------------------
# SEKME 4: GÜÇ ENDEKSİ & AUTO-ML KALİBRASYON GEÇMİŞİ
# ----------------------------------------------------------
with sekme4:
    st.markdown("#### 📊 Avrupa Genel & Lig Bazlı Güç Endeksi (İteratif + Pi-Rating)")
    mevcut_guc_secenekler = ["AVRUPA_TOP"] + [k for k in TUM_VERI_LIGLERI.keys() if k in lig_verileri]
    guc_secim = st.selectbox(
        "Sıralama Kapsamı",
        options=mevcut_guc_secenekler,
        format_func=lambda k: "🏆 Avrupa Genel Top 30 (UEFA Katsayı Düzeltmeli)" if k == "AVRUPA_TOP" else f"{TUM_VERI_LIGLERI[k]} ({k})",
    )

    if guc_secim == "AVRUPA_TOP":
        liste = []
        kalite_ref = dinamik_lig_kalite if clubelo_kullan else LIG_KALITE_CARPANI
        for t, info in avrupa_takim_indeksi.items():
            h_ort = (info["ev_h"] + info["dep_h"]) / 2.0
            s_ort = (info["ev_s"] + info["dep_s"]) / 2.0
            pi_ort = (info["pi_ev"] + info["pi_dep"]) / 2.0
            q = kalite_ref.get(info["lig"], 0.85)
            avrupa_puani = (h_ort / max(s_ort, 1e-6)) * (q ** 1.5) * 100.0
            form_str = "".join(son5_form_haritasi.get(info["lig"], {}).get(t, [])) or "-"
            elo_val = clubelo_takim_bul(t, clubelo_haritasi) if clubelo_haritasi else None
            liste.append({
                "Takım": t, "Lig": info["lig_ad"], "Son 5": form_str,
                "Hücum": round(h_ort, 2), "Savunma (Düşük İyi)": round(s_ort, 2),
                "Pi-Rating": round(pi_ort, 2),
                "ClubElo": round(elo_val, 0) if elo_val is not None else "-",
                "Avrupa Güç Endeksi": round(avrupa_puani, 1),
            })
        if liste:
            df_guc = pd.DataFrame(liste).sort_values("Avrupa Güç Endeksi", ascending=False).head(30)
            st.dataframe(df_guc, width="stretch", hide_index=True)
            st.bar_chart(df_guc.head(15).set_index("Takım")["Avrupa Güç Endeksi"])
        else:
            st.info("Henüz takım verisi yüklenmedi.")
    else:
        df_g = lig_verileri[guc_secim]
        son_sez = df_g["Sezon"].max()
        aktif_t = sorted(
            set(df_g[df_g["Sezon"] == son_sez]["HomeTeam"]).union(
                set(df_g[df_g["Sezon"] == son_sez]["AwayTeam"])
            )
        )
        _, _, kats = lig_modelleri[guc_secim]
        pi_map = lig_pi_haritasi.get(guc_secim, {})
        guc_list = []
        for t in aktif_t:
            ev_h, ev_s, dep_h, dep_s = kats.get(t, (1.0, 1.0, 1.0, 1.0))
            pi_e, pi_d = pi_map.get(t, (0.0, 0.0))
            h_ort = (ev_h + dep_h) / 2.0
            s_ort = (ev_s + dep_s) / 2.0
            form_str = "".join(son5_form_haritasi.get(guc_secim, {}).get(t, [])) or "-"
            guc_list.append({
                "Takım": t, "Son 5": form_str,
                "Hücum Katsayısı": round(h_ort, 2), "Savunma (Düşük İyi)": round(s_ort, 2),
                "Pi-Rating (Ev/Dep)": f"{pi_e:+.2f} / {pi_d:+.2f}",
                "Net Güç Endeksi": round((h_ort / max(s_ort, 1e-6)) * 100.0, 1),
            })
        df_guc = pd.DataFrame(guc_list).sort_values("Net Güç Endeksi", ascending=False)
        st.dataframe(df_guc, width="stretch", hide_index=True)
        st.bar_chart(df_guc.set_index("Takım")["Net Güç Endeksi"])

        p_tablo = lig_puan_tablolari.get(guc_secim)
        if p_tablo is not None and not p_tablo.empty:
            st.markdown(f"#### 🏆 {TUM_VERI_LIGLERI[guc_secim]} Güncel Puan Durumu")
            st.dataframe(p_tablo, width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### 🧠 Auto-ML Haftalık Kalibrasyon Durumu & Piyasa Benchmark")
    st.caption(f"Son Güncelleme: **{MODEL_PARAMS.get('son_guncelleme', '-')}** — {MODEL_PARAMS.get('egitim_notu', '')}")

    param_tablo = []
    for k, v in MODEL_PARAMS.get("ligler", {}).items():
        if k not in ONAYLI_LIGLER:
            continue
        mod_ll = v.get("son_logloss")
        mkt_ll = v.get("piyasa_logloss")
        fark_str = (
            f"{(mod_ll - mkt_ll):+.4f}"
            if (mod_ll is not None and mkt_ll is not None) else "-"
        )
        param_tablo.append({
            "Lig": f"{ONAYLI_LIGLER[k]['ikon']} {ONAYLI_LIGLER[k]['ad']}",
            "Aktif": ", ".join(v.get("aktif", [])),
            "Gün Decay": v.get("decay_gun"),
            "xG Payı": v.get("xg_payi"),
            "Piyasa Payı": v.get("piyasa_payi"),
            "Pi-Rating Payı": v.get("pi_payi", 0.18),
            "Sıcaklık (T)": v.get("sicaklik", 1.00),
            "Dixon-Coles Rho": v.get("rho"),
            "Model Log-Loss": mod_ll if mod_ll is not None else "İlk eğitimi bekliyor",
            "Piyasa Log-Loss": mkt_ll if mkt_ll is not None else "Sonraki eğitimde",
            "Fark (Negatif İyi)": fark_str,
            "Son Brier": v.get("son_brier") if v.get("son_brier") is not None else "-",
        })
    st.dataframe(pd.DataFrame(param_tablo), width="stretch", hide_index=True)

    if meta_modeller:
        st.markdown("#### 🤖 ML Meta-Model (L2 Stacking) Out-of-Sample Performansı")
        st.caption(
            "Her ligde L2-Regularized Multinomial Stacking modeli katı zamansal walk-forward ile eğitilir; "
            "yalnızca out-of-sample Log-Loss'ta baz hibrit modeli geçerse otomatik aktif olur."
        )
        ml_satirlar = []
        for k, mm in meta_modeller.items():
            if k not in ONAYLI_LIGLER:
                continue
            ml_satirlar.append({
                "Lig": f"{ONAYLI_LIGLER[k]['ikon']} {ONAYLI_LIGLER[k]['ad']}",
                "Durum": f"✅ Aktif (%{int(mm.meta_agirlik * 100)} Ağırlık)" if mm.aktif else "⏸️ Pasif (Baz Daha İyi)",
                "OOS Baz Log-Loss": mm.oos_base_ll if mm.oos_base_ll is not None else "-",
                "OOS ML Log-Loss": mm.oos_meta_ll if mm.oos_meta_ll is not None else "-",
                "OOS Piyasa Log-Loss": mm.oos_piyasa_ll if mm.oos_piyasa_ll is not None else "-",
                "Eğitim Örneği": mm.ornek_sayisi,
            })
        st.dataframe(pd.DataFrame(ml_satirlar), width="stretch", hide_index=True)

    if understat_haritasi:
        st.markdown("#### 🎯 Understat Gerçek NPxG — Şans / Regresyon Radarı (Top 5 Lig)")
        st.caption(
            "Son 10 maçta gerçek golü ile penaltısız xG'si (NPxG) arasında en büyük sapma olan takımlar. "
            "Yüksek (+) sapma aşırı verimlilik (düşüş riski), yüksek (-) sapma şanssızlık (toparlanma adayı) sinyali verir."
        )
        reg_liste = []
        for l_kod, takim_sozluk in understat_haritasi.items():
            l_ad = TUM_VERI_LIGLERI.get(l_kod, l_kod)
            for t_ad, met in takim_sozluk.items():
                net_sapma = round(met["sans_hucum_10"] + met["sans_savunma_10"], 2)
                reg_liste.append({
                    "Lig": l_ad,
                    "Takım": t_ad,
                    "Ort. NPxG (Atılan)": met["ort_npxg_att"],
                    "Ort. NPxGA (Yenilen)": met["ort_npxg_con"],
                    "Son 10 Hücum Sapması": met["sans_hucum_10"],
                    "Son 10 Savunma Sapması": met["sans_savunma_10"],
                    "Net Şans Sapması": net_sapma,
                    "Yorum": "🔻 Düşüş Adayı" if net_sapma >= 3.0 else ("🔺 Toparlanma Adayı" if net_sapma <= -3.0 else "Dengeli"),
                })
        if reg_liste:
            df_reg = pd.DataFrame(reg_liste)
            df_reg["abs_s"] = df_reg["Net Şans Sapması"].abs()
            df_reg = df_reg.sort_values("abs_s", ascending=False).drop(columns=["abs_s"]).head(20)
            st.dataframe(df_reg, width="stretch", hide_index=True)

    gecmis = MODEL_PARAMS.get("gecmis", [])
    if gecmis:
        st.markdown("**Haftalık Öğrenme Geçmişi**")
        st.json(gecmis[-5:])


# ----------------------------------------------------------
# SEKME 5: RİSK LABORATUVARI, KOMBİNE EV & KİŞİSEL BAHİS DEFTERİ
# ----------------------------------------------------------
with sekme5:
    st.markdown("#### 🎲 Monte Carlo Kasa & Batma Riski Simülatörü")
    st.caption(
        "Seçtiğiniz ortalama oran, beklenen avantaj (Value/Edge) ve bahis yüzdesiyle 5.000 paralel senaryoda "
        "kasa büyüme aralığını ve maksimum düşüş (drawdown) riskini görün."
    )
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc_bahis_sayisi = mc1.slider("Toplam Bahis Sayısı", min_value=50, max_value=500, value=200, step=25)
    mc_ort_oran = mc2.number_input("Ortalama Oran", min_value=1.20, max_value=5.00, value=1.95, step=0.05)
    mc_edge = mc3.slider("Beklenen Value / Edge (%)", min_value=-5.0, max_value=12.0, value=4.0, step=0.5)
    mc_stake_pct = mc4.slider("Bahis Başına Kasa (%)", min_value=0.5, max_value=5.0, value=2.0, step=0.5)

    mc_res = monte_carlo_simulasyon(
        baslangic_kasa=kasa,
        bahis_sayisi=mc_bahis_sayisi,
        ort_oran=mc_ort_oran,
        beklenen_edge_pct=mc_edge,
        bahis_kasa_orani=mc_stake_pct / 100.0,
    )
    mk1, mk2, mk3, mk4 = st.columns(4)
    med_cls = "kpi-val-green" if mc_res["medyan_kasa"] >= kasa else "kpi-val-red"
    mk1.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Medyan Son Kasa (%50)</div><div class="kpi-val {med_cls}">{mc_res["medyan_kasa"]:.0f} ₺</div><div class="kpi-sub">İyi %95: {mc_res["en_iyi_95_kasa"]:.0f} ₺</div></div>',
        unsafe_allow_html=True,
    )
    mk2.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Kârda Bitirme Olasılığı</div><div class="kpi-val">{mc_res["kar_olasiligi_pct"]:.1f}%</div><div class="kpi-sub">Gereken isabet: %{mc_res["gercek_kazanma_olasiligi_pct"]:.1f}</div></div>',
        unsafe_allow_html=True,
    )
    mk3.markdown(
        f'<div class="kpi-card"><div class="kpi-label">En Kötü %5 Senaryo</div><div class="kpi-val kpi-val-red">{mc_res["en_kotu_5_kasa"]:.0f} ₺</div><div class="kpi-sub">Ort. Max DD: -%{mc_res["ort_max_dd_pct"]:.1f}</div></div>',
        unsafe_allow_html=True,
    )
    mk4.markdown(
        f'<div class="kpi-card"><div class="kpi-label">%30+ Düşüş Riski</div><div class="kpi-val kpi-val-red">{mc_res["dd30_risk_pct"]:.1f}%</div><div class="kpi-sub">Batma (<%25 kasa): %{mc_res["batma_risk_pct"]:.2f}</div></div>',
        unsafe_allow_html=True,
    )
    st.line_chart(mc_res["egri_df"].set_index("Adım"))

    st.divider()
    st.markdown("#### 🧾 Kombine / Kupon EV & Bileşik Marj Hesaplayıcı")
    st.caption("Kombine kuponda büro marjının nasıl katlandığını ve gerçek Beklenen Değeri (EV) ölçün.")
    bacak_sayisi = st.slider("Kombine Maç Sayısı", min_value=2, max_value=5, value=3, step=1)
    bacaklar: list[dict[str, Any]] = []
    for i in range(bacak_sayisi):
        bc1, bc2, bc3 = st.columns(3)
        b_oran = bc1.number_input(f"Maç {i+1} Büro Oranı", min_value=1.05, max_value=15.0, value=1.80, step=0.05, key=f"k_o_{i}")
        b_olas = bc2.slider(f"Maç {i+1} Model Olasılığı (%)", min_value=10, max_value=90, value=58, step=1, key=f"k_p_{i}")
        b_marj = bc3.number_input(f"Maç {i+1} Büro Marjı (%)", min_value=0.0, max_value=25.0, value=8.0, step=0.5, key=f"k_m_{i}")
        bacaklar.append({"oran": b_oran, "olasilik": b_olas / 100.0, "marj_pct": b_marj})

    k_res = kombine_ev_hesapla(bacaklar, kasa=kasa)
    ev_cls = "kpi-val-green" if k_res["ev_pct"] >= 4.0 else ("kpi-val-red" if k_res["ev_pct"] < 0 else "")
    kc_1, kc_2, kc_3, kc_4 = st.columns(4)
    kc_1.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Kombine Oran / Adil</div><div class="kpi-val">{k_res["toplam_oran"]:.2f}</div><div class="kpi-sub">Adil: {k_res["adil_oran"]:.2f} (%{k_res["kazanma_olasiligi_pct"]:.1f})</div></div>',
        unsafe_allow_html=True,
    )
    kc_2.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Kombine Beklenen Değer (EV)</div><div class="kpi-val {ev_cls}">{k_res["ev_pct"]:+.2f}%</div><div class="kpi-sub">{k_res["karar"]}</div></div>',
        unsafe_allow_html=True,
    )
    kc_3.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Bileşik Büro Marjı</div><div class="kpi-val kpi-val-red">%{k_res["bilesik_marj_pct"]:.1f}</div><div class="kpi-sub">{bacak_sayisi} maçta katlanan komisyon</div></div>',
        unsafe_allow_html=True,
    )
    kc_4.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Önerilen Maks. Kelly</div><div class="kpi-val">{k_res["kelly_tl"]:.0f} ₺</div><div class="kpi-sub">Kombine tavanı: %1.5 kasa</div></div>',
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("#### 📒 Kişisel Kasa & Bahis Defteri (Gerçek ROI & CLV Takibi)")
    st.caption("Kendi oynadığınız bahisleri kaydedin, sonuçlandırın ve kapanış oranıyla gerçek CLV performansınızı izleyin.")

    if "bahis_defteri" not in st.session_state:
        st.session_state["bahis_defteri"] = bahis_defteri_yukle()

    defter: list[dict[str, Any]] = st.session_state["bahis_defteri"]

    with st.form("yeni_bahis_form", clear_on_submit=True):
        f1, f2, f3, f4, f5, f6 = st.columns([2.2, 1.2, 1.0, 1.0, 1.0, 1.1])
        f_mac = f1.text_input("Maç", placeholder="Örn: Arsenal - Chelsea")
        f_secim = f2.text_input("Seçim", placeholder="MS 1 / 2.5 ÜST")
        f_oran = f3.number_input("Oynanan Oran", min_value=1.01, value=1.95, step=0.05)
        f_kapanis = f4.number_input("Kapanış Oranı (Ops.)", min_value=0.0, value=0.0, step=0.05)
        f_bahis = f5.number_input("Bahis (₺)", min_value=1.0, value=25.0, step=5.0)
        f_durum = f6.selectbox("Durum", ["BEKLIYOR", "TUTTU", "TUTMADI", "IADE"])
        ekle_btn = st.form_submit_button("➕ Deftere Kaydet", type="primary")
        if ekle_btn and f_mac.strip() and f_secim.strip():
            defter.append({
                "tarih": pd.Timestamp.today().strftime("%Y-%m-%d"),
                "mac": f_mac.strip(),
                "secim": f_secim.strip(),
                "oran": round(float(f_oran), 2),
                "kapanis_oran": round(float(f_kapanis), 2) if f_kapanis > 1.0 else None,
                "bahis": round(float(f_bahis), 1),
                "durum": f_durum,
            })
            bahis_defteri_kaydet(defter)
            st.rerun()

    ozet_d = bahis_defteri_ozeti(defter, baslangic_kasa=kasa)
    dk1, dk2, dk3, dk4 = st.columns(4)
    d_y_cls = "kpi-val-green" if ozet_d["yield_pct"] >= 0 else "kpi-val-red"
    dk1.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Güncel Gerçek Kasa</div><div class="kpi-val">{ozet_d["guncel_kasa"]:.1f} ₺</div><div class="kpi-sub">Net: {ozet_d["net_kar"]:+.1f} ₺ (ROI {ozet_d["roi_pct"]:+.1f}%)</div></div>',
        unsafe_allow_html=True,
    )
    dk2.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Gerçek Yield</div><div class="kpi-val {d_y_cls}">{ozet_d["yield_pct"]:+.2f}%</div><div class="kpi-sub">Toplam Ciro: {ozet_d["ciro"]:.0f} ₺</div></div>',
        unsafe_allow_html=True,
    )
    dk3.markdown(
        f'<div class="kpi-card"><div class="kpi-label">İsabet (Tutan / Tutmaz)</div><div class="kpi-val">%{ozet_d["isabet_pct"]:.1f}</div><div class="kpi-sub">{ozet_d["tutan"]}G / {ozet_d["tutmaz"]}M / {ozet_d["bekleyen"]} Bekleyen</div></div>',
        unsafe_allow_html=True,
    )
    d_clv = ozet_d["ort_clv_pct"]
    d_clv_txt = f"{d_clv:+.2f}%" if d_clv is not None else "-"
    dk4.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Gerçek Ort. CLV</div><div class="kpi-val">{d_clv_txt}</div><div class="kpi-sub">Oynanan / Kapanış Oranı</div></div>',
        unsafe_allow_html=True,
    )

    if defter:
        df_def = pd.DataFrame(defter)
        st.dataframe(df_def, width="stretch", hide_index=True)

        duz_c1, duz_c2, duz_c3, duz_c4 = st.columns([2, 1.2, 1, 1])
        sec_idx = duz_c1.selectbox(
            "Kayıt Güncelle / Sil",
            options=list(range(len(defter))),
            format_func=lambda i: f"#{i+1} {defter[i]['tarih']} — {defter[i]['mac']} ({defter[i]['secim']} @{defter[i]['oran']}) [{defter[i]['durum']}]",
        )
        yeni_durum = duz_c2.selectbox("Yeni Durum", ["TUTTU", "TUTMADI", "IADE", "BEKLIYOR"], key="def_yeni_d")
        if duz_c3.button("✅ Güncelle", width="stretch"):
            defter[sec_idx]["durum"] = yeni_durum
            bahis_defteri_kaydet(defter)
            st.rerun()
        if duz_c4.button("🗑️ Sil", width="stretch"):
            defter.pop(sec_idx)
            bahis_defteri_kaydet(defter)
            st.rerun()

        csv_data = df_def.to_csv(index=False).encode("utf-8-sig")
        st.download_button("⬇️ Defteri CSV Olarak İndir", data=csv_data, file_name="quantbet_bahis_defteri.csv", mime="text/csv")
    else:
        st.info("Defterde henüz kayıtlı bahis yok. Yukarıdaki formdan ilk kaydınızı ekleyebilirsiniz.")

st.markdown(
    '<div class="disclaimer-bar">'
    '⚠️ <b>Yasal Uyarı:</b> QuantBet Pro yalnızca istatistiksel spor analitiği ve eğitim amaçlı bir yazılımdır. '
    'Hiçbir matematiksel model gelecekteki spor müsabakası sonuçlarını garanti edemez; finansal veya bahis tavsiyesi niteliği taşımaz.'
    '</div>',
    unsafe_allow_html=True,
)
