import datetime
import io
import json
import os
import numpy as np
import pandas as pd
import requests
from scipy.optimize import brentq, minimize
from scipy.stats import poisson

SEZONLAR = ["2324", "2425", "2526", "2627"]
HEADERS = {"User-Agent": "Mozilla/5.0"}
PARAMS_FILE = "model_params.json"
ONAYLI_LIGLER = ["T1", "E0", "D1", "I1"]


def power_devig(oranlar):
    """Favorite-longshot bias duzeltmeli Power Devig yontemi."""
    arr = np.array(oranlar, dtype=float)
    if np.any(np.isnan(arr)) or np.any(arr <= 1.0):
        return None
    inv = 1.0 / arr
    if np.sum(inv) <= 1.0:
        return inv / np.sum(inv)
    try:
        k = brentq(lambda x: np.sum(inv ** x) - 1.0, 0.5, 5.0, maxiter=50)
        probs = inv ** k
        return probs / np.sum(probs)
    except Exception:
        return inv / np.sum(inv)


def winsorize_gol(seri, tavan=3.0, asim_agirlik=0.50):
    """Uc skor kirpmasi: tavan ustundeki cop dakika gol/xG katkisini yumusatir."""
    arr = np.asarray(seri, dtype=float)
    return np.where(arr > tavan, tavan + (arr - tavan) * asim_agirlik, arr)


def sicaklik_kalibre_et(probs, sicaklik=1.0):
    """Olasilik Sicaklik Kalibrasyonu (Temperature Scaling): p_i' ~ p_i^(1/T)."""
    arr = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0)
    t = float(np.clip(sicaklik, 0.65, 1.65))
    scaled = arr ** (1.0 / t)
    return scaled / np.sum(scaled)


def pi_rating_hesapla(df, lr=0.055, gamma=0.70):
    """
    Constantinou & Fenton yaklasimli Ev/Deplasman ayrimli Pi-Rating.
    Her takim icin (ev_rating, dep_rating) uretir.
    """
    r_ev = {}
    r_dep = {}
    c_scale = 3.0

    for row in df.itertuples():
        ev, dep = row.HomeTeam, row.AwayTeam
        hg, ag = float(row.FTHG), float(row.FTAG)
        re = r_ev.get(ev, 0.0)
        rd = r_dep.get(dep, 0.0)

        # Beklenen gol farki
        bek_fark = (10.0 ** (abs(re) / c_scale) - 1.0) * (1.0 if re >= 0 else -1.0) - (
            (10.0 ** (abs(rd) / c_scale) - 1.0) * (1.0 if rd >= 0 else -1.0)
        )
        gercek_fark = float(np.clip(hg - ag, -4.0, 4.0))
        hata = gercek_fark - bek_fark
        psi = c_scale * np.log10(1.0 + abs(hata)) * (1.0 if hata >= 0 else -1.0)

        # Ev sahibi guncellemesi
        yeni_re = re + lr * psi
        r_ev[ev] = yeni_re
        r_dep[ev] = r_dep.get(ev, 0.0) + lr * gamma * (yeni_re - re)

        # Deplasman guncellemesi
        yeni_rd = rd - lr * psi
        r_dep[dep] = yeni_rd
        r_ev[dep] = r_ev.get(dep, 0.0) + lr * gamma * (yeni_rd - rd)

    takimlar = set(r_ev.keys()).union(set(r_dep.keys()))
    return {t: (float(r_ev.get(t, 0.0)), float(r_dep.get(t, 0.0))) for t in takimlar}


def pi_rating_olasilik(ev_rating, dep_rating, ev_avantaj=0.22):
    """Pi-Rating farkindan 1-X-2 olasilik dagilimi (Ordered Logistic yaklasimi)."""
    fark = (ev_rating - dep_rating) + ev_avantaj
    # Beraberlik olasiligi fark 0'a yakinken zirve yapar
    px = float(np.clip(0.29 * np.exp(-0.45 * (fark ** 2)), 0.14, 0.34))
    p_ev_kosullu = 1.0 / (1.0 + np.exp(-1.15 * fark))
    p1 = (1.0 - px) * p_ev_kosullu
    p2 = (1.0 - px) * (1.0 - p_ev_kosullu)
    return float(p1), float(px), float(p2)


def lig_verisi_cek(lig_kodu):
    parcalar = []
    gerekli = [
        "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HTHG", "HTAG",
        "HS", "AS", "HST", "AST", "HC", "AC", "HR", "AR",
        "B365H", "B365D", "B365A", "AvgH", "AvgD", "AvgA",
        "PSH", "PSD", "PSA",
        "B365>2.5", "B365<2.5", "Avg>2.5", "Avg<2.5", "P>2.5", "P<2.5",
    ]
    for sezon in SEZONLAR:
        url = f"https://www.football-data.co.uk/mmz4281/{sezon}/{lig_kodu}.csv"
        try:
            r = requests.get(url, headers=HEADERS, timeout=15)
            if r.status_code == 200:
                df_raw = pd.read_csv(io.BytesIO(r.content), encoding="utf-8-sig")
                df_raw.columns = df_raw.columns.str.strip()
                mevcut = [c for c in gerekli if c in df_raw.columns]
                df_t = df_raw[mevcut].copy()
                for c in gerekli:
                    if c not in df_t.columns:
                        df_t[c] = np.nan
                df_t = df_t.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
                parcalar.append(df_t)
        except Exception:
            pass

    if not parcalar:
        return pd.DataFrame()

    df = pd.concat(parcalar, ignore_index=True).copy()
    df["Tarih"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Tarih"]).sort_values("Tarih").reset_index(drop=True)

    df["Sharp1"] = df["PSH"].fillna(df["AvgH"]).fillna(df["B365H"])
    df["SharpX"] = df["PSD"].fillna(df["AvgD"]).fillna(df["B365D"])
    df["Sharp2"] = df["PSA"].fillna(df["AvgA"]).fillna(df["B365A"])
    df["SharpUst"] = df["P>2.5"].fillna(df["Avg>2.5"]).fillna(df["B365>2.5"])
    df["SharpAlt"] = df["P<2.5"].fillna(df["Avg<2.5"]).fillna(df["B365<2.5"])
    return df


def iteratif_katsayi_hesapla(df, decay_gun=0.0036, prior_mac=7.0, xg_payi=0.55, iterasyon=15):
    fthg = df["FTHG"].to_numpy(dtype=float)
    ftag = df["FTAG"].to_numpy(dtype=float)
    hthg = df["HTHG"].to_numpy(dtype=float) if "HTHG" in df.columns else np.full(len(df), np.nan)
    htag = df["HTAG"].to_numpy(dtype=float) if "HTAG" in df.columns else np.full(len(df), np.nan)
    hs = df["HS"].to_numpy(dtype=float)
    as_ = df["AS"].to_numpy(dtype=float)
    hst = df["HST"].to_numpy(dtype=float)
    ast = df["AST"].to_numpy(dtype=float)
    hc = df["HC"].to_numpy(dtype=float)
    ac = df["AC"].to_numpy(dtype=float)
    hr = df["HR"].fillna(0).to_numpy(dtype=float)
    ar = df["AR"].fillna(0).to_numpy(dtype=float)

    has_stats = (
        ~np.isnan(hst) & ~np.isnan(hs) & ~np.isnan(hc)
        & ~np.isnan(ast) & ~np.isnan(as_) & ~np.isnan(ac)
    )
    raw_ev = 0.72 * hst + 0.18 * np.maximum(hs - hst, 0) + 0.10 * hc
    raw_dep = 0.72 * ast + 0.18 * np.maximum(as_ - ast, 0) + 0.10 * ac

    if np.any(has_stats):
        ev_olcek = np.nanmean(fthg[has_stats]) / max(np.nanmean(raw_ev[has_stats]), 1e-6)
        dep_olcek = np.nanmean(ftag[has_stats]) / max(np.nanmean(raw_dep[has_stats]), 1e-6)
        xg_ev = np.where(has_stats, raw_ev * ev_olcek, fthg)
        xg_dep = np.where(has_stats, raw_dep * dep_olcek, ftag)
    else:
        xg_ev, xg_dep = fthg, ftag

    # Ilk yari skor durumu (Game-State) duzeltmesi:
    # Ilk yari 2+ farkla kopmus maclarda yapay xG agirligi yariya duser
    has_ht = ~np.isnan(hthg) & ~np.isnan(htag)
    kopuk_mac = has_ht & (np.abs(hthg - htag) >= 2.0)
    ef_xg_payi = np.where(kopuk_mac, xg_payi * 0.50, xg_payi)

    # Uc skor kirpmasi (Winsorization)
    ef_ev = winsorize_gol((1.0 - ef_xg_payi) * fthg + ef_xg_payi * xg_ev)
    ef_dep = winsorize_gol((1.0 - ef_xg_payi) * ftag + ef_xg_payi * xg_dep)

    # Gercek takvim gunune gore decay + Kirmizi kart gurultu filtresi
    son_tarih = df["Tarih"].max()
    gun_farki = (son_tarih - df["Tarih"]).dt.days.to_numpy(dtype=float)
    w = np.exp(-decay_gun * np.maximum(gun_farki, 0.0))
    w = np.where((hr + ar) > 0, w * 0.50, w)

    w_sum = max(np.sum(w), 1e-9)
    ort_ev = np.sum(ef_ev * w) / w_sum
    ort_dep = np.sum(ef_dep * w) / w_sum

    h_arr = df["HomeTeam"].to_numpy()
    a_arr = df["AwayTeam"].to_numpy()
    takimlar = sorted(set(h_arr).union(set(a_arr)))
    t_idx = {t: i for i, t in enumerate(takimlar)}
    h_i = np.array([t_idx[t] for t in h_arr])
    a_i = np.array([t_idx[t] for t in a_arr])
    n_t = len(takimlar)

    ev_h = np.ones(n_t)
    ev_s = np.ones(n_t)
    dep_h = np.ones(n_t)
    dep_s = np.ones(n_t)

    for _ in range(iterasyon):
        yeni_ev_h = np.ones(n_t)
        yeni_ev_s = np.ones(n_t)
        yeni_dep_h = np.ones(n_t)
        yeni_dep_s = np.ones(n_t)

        for i in range(n_t):
            m_ev = (h_i == i)
            m_dep = (a_i == i)
            we = np.sum(w[m_ev])
            wd = np.sum(w[m_dep])

            if we > 0:
                bek_ev_h = np.sum(w[m_ev] * ort_ev * dep_s[a_i[m_ev]])
                bek_ev_s = np.sum(w[m_ev] * ort_dep * dep_h[a_i[m_ev]])
                yeni_ev_h[i] = (np.sum(w[m_ev] * ef_ev[m_ev]) + prior_mac * ort_ev) / (bek_ev_h + prior_mac * ort_ev)
                yeni_ev_s[i] = (np.sum(w[m_ev] * ef_dep[m_ev]) + prior_mac * ort_dep) / (bek_ev_s + prior_mac * ort_dep)
            if wd > 0:
                bek_dep_h = np.sum(w[m_dep] * ort_dep * ev_s[h_i[m_dep]])
                bek_dep_s = np.sum(w[m_dep] * ort_ev * ev_h[h_i[m_dep]])
                yeni_dep_h[i] = (np.sum(w[m_dep] * ef_dep[m_dep]) + prior_mac * ort_dep) / (bek_dep_h + prior_mac * ort_dep)
                yeni_dep_s[i] = (np.sum(w[m_dep] * ef_ev[m_dep]) + prior_mac * ort_ev) / (bek_dep_s + prior_mac * ort_ev)

        ev_h = np.clip(yeni_ev_h / np.mean(yeni_ev_h), 0.40, 2.50)
        ev_s = np.clip(yeni_ev_s / np.mean(yeni_ev_s), 0.40, 2.50)
        dep_h = np.clip(yeni_dep_h / np.mean(yeni_dep_h), 0.40, 2.50)
        dep_s = np.clip(yeni_dep_s / np.mean(yeni_dep_s), 0.40, 2.50)

    kats = {
        t: (float(ev_h[i]), float(ev_s[i]), float(dep_h[i]), float(dep_s[i]))
        for t, i in t_idx.items()
    }
    return float(ort_ev), float(ort_dep), kats


def walk_forward_skorla(df, params, test_pencere=100):
    decay_gun, xg_payi, piyasa_payi, rho, prior_mac, pi_payi, sicaklik = params
    n = len(df)
    if n < test_pencere + 150:
        return 9.99, 9.99

    basla = n - test_pencere
    adim = 25
    log_losses = []
    briers = []

    for start in range(basla, n, adim):
        end = min(start + adim, n)
        df_egitim = df.iloc[:start]
        ort_ev, ort_dep, kats = iteratif_katsayi_hesapla(
            df_egitim, decay_gun=decay_gun, prior_mac=prior_mac, xg_payi=xg_payi, iterasyon=12
        )
        pi_map = pi_rating_hesapla(df_egitim)

        df_test = df.iloc[start:end]
        for row in df_test.itertuples():
            if pd.isna(row.Sharp1) or pd.isna(row.SharpX) or pd.isna(row.Sharp2):
                continue
            ev_h, ev_s, _, _ = kats.get(row.HomeTeam, (1.0, 1.0, 1.0, 1.0))
            _, _, dep_h, dep_s = kats.get(row.AwayTeam, (1.0, 1.0, 1.0, 1.0))
            ev_xg = float(np.clip(ev_h * dep_s * ort_ev, 0.25, 4.0))
            dep_xg = float(np.clip(dep_h * ev_s * ort_dep, 0.20, 3.8))

            ev_p = [poisson.pmf(k, ev_xg) for k in range(7)]
            dep_p = [poisson.pmf(k, dep_xg) for k in range(7)]
            mat = np.outer(ev_p, dep_p)
            mat[0, 0] = max(0.0, mat[0, 0] * (1 - ev_xg * dep_xg * rho))
            mat[0, 1] = max(0.0, mat[0, 1] * (1 + ev_xg * rho))
            mat[1, 0] = max(0.0, mat[1, 0] * (1 + dep_xg * rho))
            mat[1, 1] = max(0.0, mat[1, 1] * (1 - rho))
            mat /= np.sum(mat)

            ms1 = np.sum(np.tril(mat, -1))
            msx = np.sum(np.diag(mat))
            ms2 = np.sum(np.triu(mat, 1))

            # Pi-Rating Hibrit Ensemble
            ev_pi = pi_map.get(row.HomeTeam, (0.0, 0.0))[0]
            dep_pi = pi_map.get(row.AwayTeam, (0.0, 0.0))[1]
            pi1, pix, pi2 = pi_rating_olasilik(ev_pi, dep_pi)

            hib_1 = (1.0 - pi_payi) * ms1 + pi_payi * pi1
            hib_x = (1.0 - pi_payi) * msx + pi_payi * pix
            hib_2 = (1.0 - pi_payi) * ms2 + pi_payi * pi2

            pd_probs = power_devig([row.Sharp1, row.SharpX, row.Sharp2])
            if pd_probs is None:
                continue

            p1 = (1.0 - piyasa_payi) * hib_1 + piyasa_payi * pd_probs[0]
            px = (1.0 - piyasa_payi) * hib_x + piyasa_payi * pd_probs[1]
            p2 = (1.0 - piyasa_payi) * hib_2 + piyasa_payi * pd_probs[2]

            # Sicaklik kalibrasyonu
            probs = sicaklik_kalibre_et([p1, px, p2], sicaklik=sicaklik)

            if row.FTHG > row.FTAG:
                y = np.array([1.0, 0.0, 0.0])
            elif row.FTHG == row.FTAG:
                y = np.array([0.0, 1.0, 0.0])
            else:
                y = np.array([0.0, 0.0, 1.0])

            log_losses.append(-float(np.sum(y * np.log(probs))))
            briers.append(float(np.sum((probs - y) ** 2)))

    if not log_losses:
        return 9.99, 9.99
    return float(np.mean(log_losses)), float(np.mean(briers))


def main():
    if os.path.exists(PARAMS_FILE):
        with open(PARAMS_FILE, "r", encoding="utf-8") as f:
            kayit = json.load(f)
    else:
        print("model_params.json bulunamadi.")
        return

    bugun = datetime.date.today().isoformat()
    ozet_satir = {"tarih": bugun, "skorlar": {}}

    # Overfitting korumali guvenli sinirlar
    bounds = [
        (0.0015, 0.0080),  # decay_gun
        (0.30, 0.75),      # xg_payi
        (0.30, 0.72),      # piyasa_payi
        (-0.15, 0.02),     # rho
        (4.0, 12.0),       # prior_mac
        (0.05, 0.35),      # pi_payi (Pi-Rating hibrit agirligi)
        (0.80, 1.30),      # sicaklik (Temperature Scaling)
    ]

    for lig in ONAYLI_LIGLER:
        print(f"--- {lig} kalibrasyonu basliyor ---")
        df = lig_verisi_cek(lig)
        if df.empty or len(df) < 300:
            print(f"{lig}: Yeterli veri yok, atlandi.")
            continue

        eski = kayit["ligler"][lig]
        x0 = [
            eski.get("decay_gun", 0.0036),
            eski.get("xg_payi", 0.55),
            eski.get("piyasa_payi", 0.50),
            eski.get("rho", -0.08),
            eski.get("prior_mac", 7.0),
            eski.get("pi_payi", 0.18),
            eski.get("sicaklik", 1.00),
        ]

        df_opt = df.iloc[:-60].reset_index(drop=True)
        eski_ll, eski_br = walk_forward_skorla(df, x0, test_pencere=80)

        res = minimize(
            lambda p: walk_forward_skorla(df_opt, p, test_pencere=85)[0],
            x0=x0,
            method="Powell",
            bounds=bounds,
            options={"maxiter": 22, "ftol": 1e-3},
        )
        aday = list(res.x)
        aday_ll, aday_br = walk_forward_skorla(df, aday, test_pencere=80)

        print(f"{lig} | Eski LL: {eski_ll:.4f} -> Aday LL: {aday_ll:.4f}")

        if aday_ll < eski_ll - 0.0005:
            ema = [0.70 * e + 0.30 * y for e, y in zip(x0, aday)]
            ema_ll, ema_br = walk_forward_skorla(df, ema, test_pencere=80)
            eski["decay_gun"] = round(float(ema[0]), 5)
            eski["xg_payi"] = round(float(ema[1]), 3)
            eski["piyasa_payi"] = round(float(ema[2]), 3)
            eski["rho"] = round(float(ema[3]), 4)
            eski["prior_mac"] = round(float(ema[4]), 2)
            eski["pi_payi"] = round(float(ema[5]), 3)
            eski["sicaklik"] = round(float(ema[6]), 3)
            eski["son_logloss"] = round(ema_ll, 4)
            eski["son_brier"] = round(ema_br, 4)
            durum = "Guncellendi (EMA)"
        else:
            eski.setdefault("pi_payi", 0.18)
            eski.setdefault("sicaklik", 1.00)
            eski["son_logloss"] = round(eski_ll, 4)
            eski["son_brier"] = round(eski_br, 4)
            durum = "Korundu"

        ozet_satir["skorlar"][lig] = {
            "logloss": eski["son_logloss"],
            "brier": eski["son_brier"],
            "durum": durum,
        }

    kayit["son_guncelleme"] = bugun
    kayit["egitim_notu"] = "Auto-ML (Pi-Rating + Winsorization + Game-State + Temperature Scaling)"
    kayit.setdefault("gecmis", []).append(ozet_satir)
    kayit["gecmis"] = kayit["gecmis"][-20:]

    with open(PARAMS_FILE, "w", encoding="utf-8") as f:
        json.dump(kayit, f, ensure_ascii=False, indent=2)
    print("Kalibrasyon tamamlandi ve model_params.json guncellendi.")


if __name__ == "__main__":
    main()
