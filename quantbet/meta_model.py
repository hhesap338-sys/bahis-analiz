"""Kalibre L2-Regularized Multinomial Logistic Stacking (ML Meta-Model) katmanı."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from quantbet.math_engine import (
    dinlenme_gunu_hesapla,
    dixon_coles_matrisi,
    hibrit_olasilik_hesapla,
    iteratif_katsayi_hesapla,
    pi_rating_hesapla,
    power_devig,
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def _form_puani(son5: list[str]) -> float:
    if not son5:
        return 0.5
    puan = sum(1.0 if s == "G" else (0.33 if s == "B" else 0.0) for s in son5)
    return puan / len(son5)


def meta_ozellik_vektoru(
    dc_ms1: float,
    dc_msx: float,
    dc_ms2: float,
    ev_pi: float,
    dep_pi: float,
    mkt_p1: float,
    mkt_px: float,
    mkt_p2: float,
    ev_form: list[str],
    dep_form: list[str],
    d_ev: float,
    d_dep: float,
    ev_xg: float,
    dep_xg: float,
) -> np.ndarray:
    """Tek bir maç için 10 boyutlu sayısal meta-model özellik vektörü üretir."""
    dc_arr = np.clip(np.array([dc_ms1, dc_msx, dc_ms2], dtype=float), 1e-4, 1.0)
    mkt_arr = np.clip(np.array([mkt_p1, mkt_px, mkt_p2], dtype=float), 1e-4, 1.0)
    return np.array([
        float(np.log(dc_arr[0])),
        float(np.log(dc_arr[1])),
        float(np.log(dc_arr[2])),
        float(ev_pi - dep_pi),
        float(np.log(mkt_arr[0])),
        float(np.log(mkt_arr[1])),
        float(np.log(mkt_arr[2])),
        float(_form_puani(ev_form) - _form_puani(dep_form)),
        float(np.clip((d_ev - d_dep) / 7.0, -1.0, 1.0)),
        float((ev_xg + dep_xg) - 2.65),
    ], dtype=float)


class MetaStackingModel:
    """
    Dixon-Coles, Pi-Rating, Sharp Piyasa, form ve dinlenme özelliklerini birleştiren
    L2-regularized Multinomial Logistic Stacking modeli.
    Yalnızca out-of-sample Log-Loss'u baz modelden daha iyiyse aktif olur.
    """

    def __init__(self, reg_lambda: float = 2.5) -> None:
        self.reg_lambda = float(reg_lambda)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.aktif: bool = False
        self.meta_agirlik: float = 0.0
        self.oos_base_ll: float | None = None
        self.oos_meta_ll: float | None = None
        self.oos_piyasa_ll: float | None = None
        self.ornek_sayisi: int = 0

    def _fit_weights(self, X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        Xn = (X - mean) / std
        n, d = Xn.shape
        X_aug = np.hstack([Xn, np.ones((n, 1), dtype=float)])
        lam = self.reg_lambda / max(n, 1)

        def loss_and_grad(w_flat: np.ndarray) -> tuple[float, np.ndarray]:
            W = w_flat.reshape((d + 1, 3))
            probs = np.clip(_softmax(X_aug @ W), 1e-7, 1.0)
            ce = -float(np.sum(Y * np.log(probs))) / n
            W_no_bias = W.copy()
            W_no_bias[-1, :] = 0.0
            reg = 0.5 * lam * float(np.sum(W_no_bias ** 2))
            grad = (X_aug.T @ (probs - Y)) / n + lam * W_no_bias
            return ce + reg, grad.ravel()

        w0 = np.zeros((d + 1) * 3, dtype=float)
        res = minimize(loss_and_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": 120})
        return mean, std, res.x.reshape((d + 1, 3))

    def _predict_with(self, X: np.ndarray, mean: np.ndarray, std: np.ndarray, W: np.ndarray) -> np.ndarray:
        Xn = (X - mean) / std
        X_aug = np.hstack([Xn, np.ones((Xn.shape[0], 1), dtype=float)])
        return _softmax(X_aug @ W)

    def predict_proba(self, feature_vec: np.ndarray) -> np.ndarray | None:
        if not self.aktif or self.mean_ is None or self.std_ is None or self.weights_ is None:
            return None
        X = np.atleast_2d(np.asarray(feature_vec, dtype=float))
        probs = self._predict_with(X, self.mean_, self.std_, self.weights_)[0]
        return np.clip(probs, 1e-5, 1.0) / float(np.sum(np.clip(probs, 1e-5, 1.0)))

    def egit_walk_forward(
        self,
        df: pd.DataFrame,
        lig_ayar: dict[str, Any],
        pencere_max: int = 260,
        adim: int = 25,
    ) -> "MetaStackingModel":
        """
        Katı zamansal walk-forward ile baz model özelliklerini toplar,
        son %25'te out-of-sample doğrular ve yalnızca baz modeli geçerse aktif olur.
        """
        n = len(df)
        if n < 220:
            return self

        basla = max(120, n - pencere_max)
        decay_gun = float(lig_ayar.get("decay_gun", 0.0036))
        prior_mac = float(lig_ayar.get("prior_mac", 7.0))
        xg_payi = float(lig_ayar.get("xg_payi", 0.55))
        rho = float(lig_ayar.get("rho", -0.07))
        piyasa_payi = float(lig_ayar.get("piyasa_payi", 0.50))
        pi_payi = float(lig_ayar.get("pi_payi", 0.18))
        sicaklik = float(lig_ayar.get("sicaklik", 1.00))

        son_tarih: dict[str, pd.Timestamp] = {}
        form_kayit: dict[str, list[str]] = {}
        for row in df.iloc[:basla].itertuples():
            ev_t, dep_t = row.HomeTeam, row.AwayTeam
            son_tarih[ev_t] = row.Tarih
            son_tarih[dep_t] = row.Tarih
            hg, ag = float(row.FTHG), float(row.FTAG)
            es, ds = ("G", "M") if hg > ag else (("B", "B") if hg == ag else ("M", "G"))
            form_kayit.setdefault(ev_t, []).append(es)
            form_kayit.setdefault(dep_t, []).append(ds)

        X_rows: list[np.ndarray] = []
        Y_rows: list[np.ndarray] = []
        base_rows: list[np.ndarray] = []
        mkt_rows: list[np.ndarray] = []

        for start in range(basla, n, adim):
            end = min(start + adim, n)
            df_egitim = df.iloc[:start]
            ort_ev, ort_dep, kats = iteratif_katsayi_hesapla(
                df_egitim, decay_gun=decay_gun, prior_mac=prior_mac, xg_payi=xg_payi, iterasyon=10
            )
            pi_map = pi_rating_hesapla(df_egitim)

            for row in df.iloc[start:end].itertuples():
                ev_t, dep_t = row.HomeTeam, row.AwayTeam
                tarih = row.Tarih
                ev_f = form_kayit.get(ev_t, [])[-5:]
                dep_f = form_kayit.get(dep_t, [])[-5:]
                d_ev = dinlenme_gunu_hesapla(tarih, son_tarih.get(ev_t))
                d_dep = dinlenme_gunu_hesapla(tarih, son_tarih.get(dep_t))

                # Gelecek maçlar için geçmişi güncelle (bu maçta sızıntı yok)
                hg, ag = float(row.FTHG), float(row.FTAG)
                son_tarih[ev_t] = tarih
                son_tarih[dep_t] = tarih
                es, ds = ("G", "M") if hg > ag else (("B", "B") if hg == ag else ("M", "G"))
                form_kayit.setdefault(ev_t, []).append(es)
                form_kayit.setdefault(dep_t, []).append(ds)

                if pd.isna(row.Sharp1) or pd.isna(row.SharpX) or pd.isna(row.Sharp2):
                    continue
                pd_ms = power_devig([float(row.Sharp1), float(row.SharpX), float(row.Sharp2)])
                if pd_ms is None:
                    continue

                ev_h, ev_s, _, _ = kats.get(ev_t, (1.0, 1.0, 1.0, 1.0))
                _, _, dep_h, dep_s = kats.get(dep_t, (1.0, 1.0, 1.0, 1.0))
                din_fark = float(np.clip((d_ev - d_dep) * 0.015, -0.06, 0.06))
                ev_xg = float(np.clip(ev_h * dep_s * ort_ev * (1.0 + din_fark), 0.25, 4.00))
                dep_xg = float(np.clip(dep_h * ev_s * ort_dep * (1.0 - din_fark), 0.20, 3.80))
                ev_pi = pi_map.get(ev_t, (0.0, 0.0))[0]
                dep_pi = pi_map.get(dep_t, (0.0, 0.0))[1]

                mat = dixon_coles_matrisi(ev_xg, dep_xg, rho)
                dc1 = float(np.sum(np.tril(mat, -1)))
                dcx = float(np.sum(np.diag(mat)))
                dc2 = float(np.sum(np.triu(mat, 1)))

                ol = hibrit_olasilik_hesapla(
                    ev_xg, dep_xg, rho, piyasa_payi,
                    float(row.Sharp1), float(row.SharpX), float(row.Sharp2),
                    np.nan, np.nan,
                    ev_pi=ev_pi, dep_pi=dep_pi, pi_payi=pi_payi, sicaklik=sicaklik,
                )

                feat = meta_ozellik_vektoru(
                    dc1, dcx, dc2, ev_pi, dep_pi,
                    float(pd_ms[0]), float(pd_ms[1]), float(pd_ms[2]),
                    ev_f, dep_f, d_ev, d_dep, ev_xg, dep_xg,
                )
                y = np.array([1.0, 0.0, 0.0]) if hg > ag else (np.array([0.0, 1.0, 0.0]) if hg == ag else np.array([0.0, 0.0, 1.0]))

                X_rows.append(feat)
                Y_rows.append(y)
                base_rows.append(np.array([ol["p1"], ol["px"], ol["p2"]], dtype=float))
                mkt_rows.append(np.asarray(pd_ms, dtype=float))

        if len(X_rows) < 90:
            return self

        X_all = np.vstack(X_rows)
        Y_all = np.vstack(Y_rows)
        B_all = np.vstack(base_rows)
        M_all = np.vstack(mkt_rows)
        self.ornek_sayisi = len(X_rows)

        # Katı zamansal ayırım: ilk %70 eğitim, son %30 OOS doğrulama
        split = int(len(X_rows) * 0.70)
        mean_tr, std_tr, W_tr = self._fit_weights(X_all[:split], Y_all[:split])
        P_val = self._predict_with(X_all[split:], mean_tr, std_tr, W_tr)
        Y_val = Y_all[split:]
        B_val = np.clip(B_all[split:], 1e-6, 1.0)
        M_val = np.clip(M_all[split:], 1e-6, 1.0)

        base_ll = -float(np.mean(np.sum(Y_val * np.log(B_val), axis=1)))
        mkt_ll = -float(np.mean(np.sum(Y_val * np.log(M_val), axis=1)))
        self.oos_base_ll = round(base_ll, 4)
        self.oos_piyasa_ll = round(mkt_ll, 4)

        en_iyi_ll = base_ll
        en_iyi_w = 0.0
        for w_aday in (0.15, 0.25, 0.35):
            blend = np.clip((1.0 - w_aday) * B_val + w_aday * P_val, 1e-6, 1.0)
            ll = -float(np.mean(np.sum(Y_val * np.log(blend), axis=1)))
            if ll < en_iyi_ll - 0.0005:
                en_iyi_ll = ll
                en_iyi_w = w_aday

        self.oos_meta_ll = round(en_iyi_ll, 4)

        if en_iyi_w > 0.0:
            # OOS'ta gerçekten iyileştirme sağladıysa tüm walk-forward penceresiyle son ağırlıkları eğit
            self.mean_, self.std_, self.weights_ = self._fit_weights(X_all, Y_all)
            self.meta_agirlik = en_iyi_w
            self.aktif = True

        return self
