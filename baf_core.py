"""BW-FRAUD-PRISM Core Library (100% Commercial-Safe, Strictly Causal, Zero TabPFN).

Implements for Official NeurIPS 2022 Feedzai Bank Account Fraud (BAF) Multi-Shift Suite:
  1. CausalBAFFeatureEngine: strictly chronological Months 0..4 training fit, out-of-month
     smoothed target encoding inside train, domain banking velocity/credit/missingness ratios,
     train-only empirical ECDF quantile ranks, strictly causal trailing-month (m-1) covariate-drift
     z-scores, and train-only 16-bin quantile PLE embeddings (0.0 Month 6-7 leakage).
  2. Multi-family commercial-safe fraud models: LogReg (balanced scorecard), Raw_LightGBM (no drift
     features ablation), LightGBM, XGBoost, CatBoost, and Gorishniy MLP_PLE Tabular ResNet.
  3. Val-tuned (Month 5) Logit-Space Simplex Stacking + Prior-Shift Calibration.
  4. Exact Group-Conditional Equalized-FPR Mondrian Conformal Risk Scoring & Fairness-Accuracy
     Pareto Frontier (age >= 50 vs age < 50 Predictive Equality Ratio).
  5. Exact official Feedzai NeurIPS 2022 metrics: TPR@5%FPR, TPR@1%FPR, PR-AUC, ROC-AUC,
     Predictive Equality Ratio (at exact 5% FPR AND at frozen Month-5 deployed threshold).
"""
from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

SENTINEL_NEG1_COLS = [
    "prev_address_months_count",
    "current_address_months_count",
    "intended_balcon_amount",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
]

DRIFT_COLS_BASE = [
    "income",
    "name_email_similarity",
    "customer_age",
    "days_since_request",
    "intended_balcon_amount",
    "zip_count_4w",
    "velocity_6h",
    "velocity_24h",
    "velocity_4w",
    "credit_risk_score",
    "proposed_credit_limit",
    "session_length_in_minutes",
]

CAT_COLS = [
    "payment_type",
    "employment_status",
    "housing_status",
    "source",
    "device_os",
]


def safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6))


class CausalBAFFeatureEngine:
    """Strictly causal temporal feature engine fit ONLY on Months 0..4."""

    def __init__(self, n_ple_bins: int = 12):
        self.n_ple_bins = n_ple_bins
        self.base_num_cols: List[str] = []
        self.drift_cols: List[str] = []
        self.cat_cols: List[str] = []
        self.cat_maps: Dict[str, Dict[str, int]] = {}
        self.cat_freq: Dict[str, Dict[str, float]] = {}
        self.cat_te_full: Dict[str, Dict[str, float]] = {}
        self.cat_te_oom: Dict[int, Dict[str, Dict[str, float]]] = {}
        self.global_prior: float = 0.01
        self.ecdf_grids: Dict[str, np.ndarray] = {}
        self.train_month_stats: Dict[int, Dict[str, Tuple[float, float]]] = {}
        self.feature_names: List[str] = []
        self.raw_feature_names: List[str] = []
        self.std_mean: Optional[np.ndarray] = None
        self.std_scale: Optional[np.ndarray] = None
        self.ple_edges: List[np.ndarray] = []

    def fit(self, df_train: pd.DataFrame, y_train: np.ndarray) -> "CausalBAFFeatureEngine":
        """Fit strictly on Months 0..4 training data."""
        assert int(df_train["month"].max()) <= 4, "Train fit must ONLY see months <= 4!"
        y = np.asarray(y_train, dtype=np.float64)
        self.global_prior = float(np.mean(y))
        months_tr = df_train["month"].to_numpy(dtype=np.int32)

        self.cat_cols = [c for c in CAT_COLS if c in df_train.columns]
        exclude = {"fraud_bool", "month"} | set(self.cat_cols)
        self.base_num_cols = [c for c in df_train.columns if c not in exclude]
        extra_x = [c for c in self.base_num_cols if c.startswith("x")]
        self.drift_cols = [c for c in DRIFT_COLS_BASE if c in df_train.columns] + extra_x

        # 1. Categorical ordinal, frequency, and strictly out-of-month smoothed target encoding
        n = float(len(df_train))
        smooth = 50.0
        for c in self.cat_cols:
            s = df_train[c].astype(str)
            vc = s.value_counts()
            self.cat_maps[c] = {k: i + 1 for i, k in enumerate(vc.index)}
            self.cat_freq[c] = (vc / n).to_dict()
            sums = pd.Series(y).groupby(s.to_numpy()).sum()
            cnts = pd.Series(y).groupby(s.to_numpy()).count()
            self.cat_te_full[c] = {
                k: float((sums[k] + smooth * self.global_prior) / (cnts[k] + smooth))
                for k in cnts.index
            }

        for m in range(5):
            mask = months_tr != m
            ym = y[mask]
            pr = float(np.mean(ym)) if len(ym) > 0 else self.global_prior
            self.cat_te_oom[m] = {}
            for c in self.cat_cols:
                sm = df_train.loc[mask, c].astype(str).to_numpy()
                sums = pd.Series(ym).groupby(sm).sum()
                cnts = pd.Series(ym).groupby(sm).count()
                self.cat_te_oom[m][c] = {
                    k: float((sums[k] + smooth * pr) / (cnts[k] + smooth))
                    for k in cnts.index
                }

        # 2. Train-only ECDF quantile grids (101 quantiles)
        qs = np.linspace(0.0, 1.0, 101)
        for c in self.drift_cols:
            vals = df_train[c].to_numpy(dtype=np.float64)
            self.ecdf_grids[c] = np.quantile(vals, qs)

        # 3. Per-month feature means & stds inside train (months 0..4)
        for m in range(5):
            sub = df_train.loc[months_tr == m]
            self.train_month_stats[m] = {}
            for c in self.drift_cols:
                v = sub[c].to_numpy(dtype=np.float64)
                self.train_month_stats[m][c] = (float(np.mean(v)), max(float(np.std(v)), 1e-6))

        # 4. Fit standardization & PLE quantile edges strictly on Months 0..4 transformed matrix
        X_tr, _ = self.transform_full(df_train, is_train=True, prev_month_stats=None)
        self.std_mean = np.mean(X_tr, axis=0)
        sc = np.std(X_tr, axis=0)
        self.std_scale = np.where(sc > 1e-6, sc, 1.0)

        self.ple_edges = []
        ple_qs = np.linspace(0.0, 1.0, self.n_ple_bins + 1)
        # Subsample 100k train rows deterministically for fast exact quantile edges
        rng = np.random.default_rng(42)
        sub_idx = rng.choice(len(X_tr), size=min(100_000, len(X_tr)), replace=False)
        X_sub = X_tr[sub_idx]
        for j in range(X_tr.shape[1]):
            col = X_sub[:, j]
            if len(np.unique(col[:2000])) <= 4:
                self.ple_edges.append(None)  # binary/low-card passed directly
            else:
                edges = np.unique(np.quantile(col, ple_qs))
                if len(edges) < 2:
                    self.ple_edges.append(None)
                else:
                    self.ple_edges.append(edges.astype(np.float32))
        return self

    def compute_month_stats(self, df_slice: pd.DataFrame) -> Dict[str, Tuple[float, float]]:
        """Compute purely unsupervised feature (mean, std) on a single past month slice (no labels)."""
        st = {}
        for c in self.drift_cols:
            v = df_slice[c].to_numpy(dtype=np.float64)
            st[c] = (float(np.mean(v)), max(float(np.std(v)), 1e-6))
        return st

    def transform_raw_only(self, df: pd.DataFrame) -> np.ndarray:
        """Raw features only (no causal drift / velocity ratios) for Raw_LightGBM & LogReg baselines."""
        parts = []
        names = []
        for c in self.base_num_cols:
            parts.append(df[c].to_numpy(dtype=np.float32).reshape(-1, 1))
            names.append(c)
        for c in self.cat_cols:
            s = df[c].astype(str)
            omap = self.cat_maps[c]
            parts.append(s.map(lambda v: float(omap.get(v, 0))).to_numpy(dtype=np.float32).reshape(-1, 1))
            names.append(f"{c}_ord")
        self.raw_feature_names = names
        return np.hstack(parts).astype(np.float32)

    def transform_full(
        self,
        df: pd.DataFrame,
        is_train: bool = False,
        prev_month_stats: Optional[Dict[int, Dict[str, Tuple[float, float]]]] = None,
    ) -> Tuple[np.ndarray, List[str]]:
        """Build full strictly causal feature matrix (raw + domain ratios + ECDF + trailing-month drift).

        prev_month_stats maps month `m` -> reference (mean, std) computed STRICTLY from month `m-1` (< m).
        """
        n = len(df)
        months = df["month"].to_numpy(dtype=np.int32)
        parts = []
        names = []

        # 1. Raw numerical features + explicit -1 sentinel missing indicators
        for c in self.base_num_cols:
            arr = df[c].to_numpy(dtype=np.float32)
            parts.append(arr.reshape(-1, 1))
            names.append(c)
            if c in SENTINEL_NEG1_COLS:
                parts.append((arr < 0).astype(np.float32).reshape(-1, 1))
                names.append(f"{c}_is_neg1")

        # 2. Categorical ordinal, frequency, and strictly causal smoothed target encoding
        for c in self.cat_cols:
            s = df[c].astype(str)
            omap = self.cat_maps[c]
            fmap = self.cat_freq[c]
            parts.append(s.map(lambda v: float(omap.get(v, 0))).to_numpy(dtype=np.float32).reshape(-1, 1))
            names.append(f"{c}_ord")
            parts.append(s.map(lambda v: fmap.get(v, 0.0)).to_numpy(dtype=np.float32).reshape(-1, 1))
            names.append(f"{c}_freq")

            if is_train:
                te_arr = np.full(n, self.global_prior, dtype=np.float32)
                for m in range(5):
                    mm = months == m
                    if np.any(mm):
                        tmap = self.cat_te_oom[m][c]
                        te_arr[mm] = s.iloc[mm].map(lambda v: tmap.get(v, self.global_prior)).to_numpy(dtype=np.float32)
            else:
                tmap = self.cat_te_full[c]
                te_arr = s.map(lambda v: tmap.get(v, self.global_prior)).to_numpy(dtype=np.float32)
            parts.append(te_arr.reshape(-1, 1))
            names.append(f"{c}_te_causal")

        # 3. Domain banking fraud velocity, credit-stress, and identity-consistency ratios (row-local)
        v6 = np.maximum(df["velocity_6h"].to_numpy(dtype=np.float32), 0.0)
        v24 = np.maximum(df["velocity_24h"].to_numpy(dtype=np.float32), 0.0)
        v4w = np.maximum(df["velocity_4w"].to_numpy(dtype=np.float32), 0.0)
        inc = np.maximum(df["income"].to_numpy(dtype=np.float32), 0.01)
        lim = np.maximum(df["proposed_credit_limit"].to_numpy(dtype=np.float32), 0.0)
        crs = df["credit_risk_score"].to_numpy(dtype=np.float32)
        age = np.maximum(df["customer_age"].to_numpy(dtype=np.float32), 10.0)
        curr_addr = np.maximum(df["current_address_months_count"].to_numpy(dtype=np.float32), 0.0)
        bank_m = np.maximum(df["bank_months_count"].to_numpy(dtype=np.float32), 0.0)
        dev_em = np.maximum(df["device_distinct_emails_8w"].to_numpy(dtype=np.float32), 0.0)
        dob_em = np.maximum(df["date_of_birth_distinct_emails_4w"].to_numpy(dtype=np.float32), 0.0)
        zip_c = np.maximum(df["zip_count_4w"].to_numpy(dtype=np.float32), 0.0)
        free_em = df["email_is_free"].to_numpy(dtype=np.float32)
        fgn = df["foreign_request"].to_numpy(dtype=np.float32)
        ph_h = df["phone_home_valid"].to_numpy(dtype=np.float32)
        ph_m = df["phone_mobile_valid"].to_numpy(dtype=np.float32)
        keep_a = df["keep_alive_session"].to_numpy(dtype=np.float32)
        n_em = df["name_email_similarity"].to_numpy(dtype=np.float32)

        ratios = [
            ("vel_6h_to_24h", v6 / (v24 + 10.0)),
            ("vel_24h_to_4w", v24 / (v4w + 10.0)),
            ("vel_6h_to_4w", v6 / (v4w + 10.0)),
            ("limit_to_income", lim / (inc + 0.05)),
            ("credit_per_age", crs / (age + 10.0)),
            ("addr_to_bank_months", curr_addr / (bank_m + 6.0)),
            ("dev_email_risk", dev_em * (1.0 + free_em) * (1.0 + fgn)),
            ("dob_email_to_zip", dob_em / (zip_c + 1.0)),
            ("phone_valid_sum", ph_h + ph_m),
            ("free_x_foreign", free_em * fgn),
            ("keepalive_x_sim", keep_a * n_em),
            ("age_x_limit", age * np.log1p(lim)),
        ]
        for rname, rarr in ratios:
            parts.append(rarr.astype(np.float32).reshape(-1, 1))
            names.append(rname)

        # 4. Train-fitted ECDF quantile ranks (100% frozen from Months 0..4)
        for c in self.drift_cols:
            arr = df[c].to_numpy(dtype=np.float64)
            grid = self.ecdf_grids[c]
            rk = (np.searchsorted(grid, arr, side="right").astype(np.float32) / 101.0).reshape(-1, 1)
            parts.append(rk)
            names.append(f"{c}_tr_ecdf")

        # 5. Strictly causal trailing-month (m-1) drift z-scores
        ref_map = dict(self.train_month_stats)
        if prev_month_stats:
            ref_map.update(prev_month_stats)

        uniq_m = np.unique(months)
        for c in self.drift_cols:
            arr = df[c].to_numpy(dtype=np.float64)
            z_arr = np.zeros(n, dtype=np.float32)
            for m in uniq_m:
                mm = months == m
                ref_m = 0 if m <= 0 else int(m - 1)
                if ref_m not in ref_map:
                    ref_m = max(k for k in ref_map.keys() if k < m)
                mu, sd = ref_map[ref_m][c]
                z_arr[mm] = np.clip((arr[mm] - mu) / sd, -8.0, 8.0).astype(np.float32)
            parts.append(z_arr.reshape(-1, 1))
            names.append(f"{c}_z_prev_m")

        self.feature_names = names
        return np.hstack(parts).astype(np.float32), names

    def transform_std(self, X_full: np.ndarray) -> np.ndarray:
        Xs = (X_full - self.std_mean[None, :]) / self.std_scale[None, :]
        return np.clip(Xs, -8.0, 8.0).astype(np.float32)

    def transform_ple(self, X_full: np.ndarray) -> np.ndarray:
        """Gorishniy (NeurIPS 2022) Piecewise Linear Embeddings using strictly train-fitted bins."""
        parts = []
        for j, edges in enumerate(self.ple_edges):
            col = X_full[:, j]
            if edges is None:
                c_std = np.clip((col - self.std_mean[j]) / self.std_scale[j], -6.0, 6.0)
                parts.append(c_std.reshape(-1, 1))
            else:
                lo_e = edges[:-1]
                hi_e = edges[1:]
                w = np.maximum(hi_e - lo_e, 1e-6)
                ple = np.clip((col[:, None] - lo_e[None, :]) / w[None, :], 0.0, 1.0)
                parts.append(ple)
        return np.hstack(parts).astype(np.float32)


def fit_predict_mlp_ple_baf(
    X_ple_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ple_va: np.ndarray,
    y_va: np.ndarray,
    X_ple_te: np.ndarray,
    seed: int = 42,
    epochs: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Gorishniy (NeurIPS 2022) PLE Tabular ResNet on RTX 4060 CUDA with Month-5 early stopping."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_tr, d_in = X_ple_tr.shape

    class TabResBlock(nn.Module):
        def __init__(self, w: int, drop: float = 0.20):
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(w),
                nn.Linear(w, w),
                nn.SiLU(),
                nn.Dropout(drop),
                nn.Linear(w, w),
                nn.Dropout(drop * 0.5),
            )

        def forward(self, x):
            return x + self.net(x)

    class BAFPLEResNet(nn.Module):
        def __init__(self, din: int, w: int = 256):
            super().__init__()
            self.in_proj = nn.Linear(din, w)
            self.b1 = TabResBlock(w, 0.20)
            self.b2 = TabResBlock(w, 0.20)
            self.head = nn.Sequential(nn.LayerNorm(w), nn.SiLU(), nn.Linear(w, 1))

        def forward(self, x):
            h = self.in_proj(x)
            h = self.b1(h)
            h = self.b2(h)
            return self.head(h).squeeze(-1)

    model = BAFPLEResNet(d_in, 256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    loss_fn = nn.BCEWithLogitsLoss()

    batch_size = 2048
    best_auc = -1.0
    best_state = None

    def predict_probs(X_np: np.ndarray) -> np.ndarray:
        model.eval()
        out = []
        with torch.no_grad():
            for st in range(0, len(X_np), 8192):
                xb = torch.from_numpy(X_np[st : st + 8192]).to(device)
                out.append(torch.sigmoid(model(xb)).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        model.train()
        order = rng.permutation(n_tr)
        for st in range(0, n_tr, batch_size):
            idx = order[st : st + batch_size]
            xb = torch.from_numpy(X_ple_tr[idx]).to(device)
            yb = torch.from_numpy(y_tr[idx].astype(np.float32)).to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        p_va = predict_probs(X_ple_va)
        va_auc = float(roc_auc_score(y_va, p_va))
        if va_auc > best_auc:
            best_auc = va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    p_va_best = predict_probs(X_ple_va)
    p_te_best = predict_probs(X_ple_te)

    del model, opt, sched
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return p_va_best, p_te_best


def fit_val_logit_stacker(
    P_va: np.ndarray, y_va: np.ndarray, P_te: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Val-tuned (Month 5) convex logit-space simplex stacking + prior-shift intercept/temp calibration."""
    L_va = safe_logit(P_va)
    L_te = safe_logit(P_te)
    m = L_va.shape[1]
    y = np.asarray(y_va, dtype=np.float64)

    def bce_loss(params):
        w = params[:m]
        a = params[m]
        b = params[m + 1]
        z = a * (L_va @ w) + b
        z = np.clip(z, -25.0, 25.0)
        # Stable binary cross-entropy
        return float(np.mean(np.logaddexp(0.0, z) - y * z)) + 1e-6 * float(np.sum(w * w))

    cons = [{"type": "eq", "fun": lambda p: np.sum(p[:m]) - 1.0}]
    bounds = [(0.0, 1.0)] * m + [(0.25, 4.0), (-3.0, 3.0)]
    starts = [np.concatenate([np.full(m, 1.0 / m), [1.0, 0.0]])]
    for i in range(m):
        e = np.zeros(m)
        e[i] = 1.0
        starts.append(np.concatenate([e, [1.0, 0.0]]))

    best_p = starts[0]
    best_v = bce_loss(best_p)
    for p0 in starts:
        res = minimize(bce_loss, p0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 250, "ftol": 1e-10})
        p = res.x.copy()
        p[:m] = np.clip(p[:m], 0.0, 1.0)
        s = float(np.sum(p[:m]))
        p[:m] = p[:m] / s if s > 0 else np.full(m, 1.0 / m)
        v = bce_loss(p)
        if v < best_v:
            best_v = v
            best_p = p

    w = best_p[:m]
    a = float(best_p[m])
    b = float(best_p[m + 1])
    va_prob = expit(a * (L_va @ w) + b)
    te_prob = expit(a * (L_te @ w) + b)
    return va_prob, te_prob, w, a, b


def compute_mondrian_conformal_scores(
    s_va: np.ndarray,
    y_va: np.ndarray,
    g_va: np.ndarray,
    s_te: np.ndarray,
    g_te: np.ndarray,
    lam_fair: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Group-Conditional Mondrian Conformal Risk Score calibrated strictly on Month-5 negatives.

    Maps raw score s(x) to empirical conformal rank r(x) in [0, 1] relative to Month-5 y=0 distribution:
      - lam_fair = 0.0: global conformal rank (unconstrained, identical ranking to s(x))
      - lam_fair = 1.0: pure Mondrian group-conditional conformal rank (equalizes FPR across age >= 50 vs < 50!)
      - 0 < lam_fair < 1: smooth Pareto interpolation between unconstrained & equalized-FPR.
    """
    neg_va = y_va == 0
    ref_all = np.sort(s_va[neg_va])
    ref_g0 = np.sort(s_va[neg_va & (g_va == 0)])
    ref_g1 = np.sort(s_va[neg_va & (g_va == 1)])

    def rank_in(sorted_ref: np.ndarray, vals: np.ndarray) -> np.ndarray:
        return np.searchsorted(sorted_ref, vals, side="right").astype(np.float64) / (len(sorted_ref) + 1.0)

    def apply(scores: np.ndarray, groups: np.ndarray) -> np.ndarray:
        r_glob = rank_in(ref_all, scores)
        r_mond = np.zeros(len(scores), dtype=np.float64)
        m0 = groups == 0
        m1 = groups == 1
        r_mond[m0] = rank_in(ref_g0, scores[m0])
        r_mond[m1] = rank_in(ref_g1, scores[m1])
        return (1.0 - lam_fair) * r_glob + lam_fair * r_mond

    return apply(s_va, g_va), apply(s_te, g_te)


def compute_baf_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    group_ge50: np.ndarray,
    val_scores: Optional[np.ndarray] = None,
    val_y: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Exact Official Feedzai NeurIPS 2022 BAF metrics + FCA Predictive Equality Ratio.

    Evaluates:
      1. ROC-AUC & PR-AUC
      2. Official Exact-5%-FPR operating point: TPR@5%FPR, FPR_old, FPR_yng, Predictive Equality Ratio
      3. Official Exact-1%-FPR operating point: TPR@1%FPR
      4. Frozen Month-5 deployed threshold (oracle-free): deployed TPR, realized FPR, deployed PE Ratio
    """
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(group_ge50, dtype=np.int32)

    roc = float(roc_auc_score(y, s))
    pr = float(average_precision_score(y, s))

    neg = y == 0
    pos = y == 1
    neg_old = neg & (g == 1)
    neg_yng = neg & (g == 0)

    def eval_at_thresh(thr: float):
        pred = s >= thr
        tpr = float(np.mean(pred[pos]))
        fpr = float(np.mean(pred[neg]))
        fpr_old = float(np.mean(pred[neg_old]))
        fpr_yng = float(np.mean(pred[neg_yng]))
        hi = max(fpr_old, fpr_yng)
        lo = min(fpr_old, fpr_yng)
        pe = float(lo / hi) if hi > 1e-12 else 1.0
        return tpr, fpr, fpr_old, fpr_yng, pe

    # Exact 5% FPR & 1% FPR thresholds on test non-fraud distribution (official Feedzai protocol)
    s_neg = np.sort(s[neg])
    idx_5 = min(max(int(np.floor(0.95 * len(s_neg))), 0), len(s_neg) - 1)
    idx_1 = min(max(int(np.floor(0.99 * len(s_neg))), 0), len(s_neg) - 1)
    thr_5 = float(s_neg[idx_5])
    thr_1 = float(s_neg[idx_1])

    tpr5, fpr5, fpr5_old, fpr5_yng, pe5 = eval_at_thresh(thr_5)
    tpr1, fpr1, _, _, _ = eval_at_thresh(thr_1)

    out = {
        "roc_auc": round(roc, 6),
        "pr_auc": round(pr, 6),
        "tpr_at_5fpr": round(tpr5, 6),
        "tpr_at_1fpr": round(tpr1, 6),
        "fpr5_actual": round(fpr5, 6),
        "fpr5_age_ge50": round(fpr5_old, 6),
        "fpr5_age_lt50": round(fpr5_yng, 6),
        "pe_ratio_at_5fpr": round(pe5, 6),
    }

    if val_scores is not None and val_y is not None:
        vs_neg = np.sort(np.asarray(val_scores, dtype=np.float64)[np.asarray(val_y) == 0])
        v_idx5 = min(max(int(np.ceil(0.95 * (len(vs_neg) + 1))) - 1, 0), len(vs_neg) - 1)
        v_thr5 = float(vs_neg[v_idx5])
        dtpr, dfpr, dfpr_old, dfpr_yng, dpe = eval_at_thresh(v_thr5)
        out.update({
            "deployed_tpr": round(dtpr, 6),
            "deployed_fpr": round(dfpr, 6),
            "deployed_fpr_age_ge50": round(dfpr_old, 6),
            "deployed_fpr_age_lt50": round(dfpr_yng, 6),
            "deployed_pe_ratio": round(dpe, 6),
        })
    return out
