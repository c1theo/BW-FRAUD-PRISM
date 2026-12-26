"""Train and persist strictly causal Month 0..4 -> Month 5 val -> locked Month 6..7 test
predictions for LogReg, Raw_LightGBM (no causal drift ablation), LightGBM, XGBoost,
and CatBoost across ALL 5 official NeurIPS 2022 Feedzai BAF variants (5,000,000 rows).
"""
from __future__ import annotations

import gc
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets"
OOF_DIR = ROOT / "oof"
OOF_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from baf_core import CausalBAFFeatureEngine, compute_baf_metrics


def build_causal_splits(df: pd.DataFrame):
    """Strictly chronological split: Months 0..4 Train, Month 5 Val, Months 6..7 Locked Test.

    Trailing-month unsupervised stats for Month 6 come strictly from Month 5;
    trailing-month stats for Month 7 come strictly from Month 6 (zero future leakage!).
    """
    m = df["month"].to_numpy(dtype=np.int32)
    df_tr = df.loc[m <= 4].reset_index(drop=True)
    df_va = df.loc[m == 5].reset_index(drop=True)
    df_te = df.loc[m >= 6].reset_index(drop=True)

    y_tr = df_tr["fraud_bool"].to_numpy(dtype=np.int32)
    y_va = df_va["fraud_bool"].to_numpy(dtype=np.int32)
    y_te = df_te["fraud_bool"].to_numpy(dtype=np.int32)
    g_va = (df_va["customer_age"].to_numpy(dtype=np.float64) >= 50.0).astype(np.int32)
    g_te = (df_te["customer_age"].to_numpy(dtype=np.float64) >= 50.0).astype(np.int32)

    eng = CausalBAFFeatureEngine(n_ple_bins=12).fit(df_tr, y_tr)

    # Strictly causal trailing-month feature stats (unsupervised X only, strictly < m):
    # Month 5 uses Month 4 (already in eng.train_month_stats[4])
    # Month 6 uses Month 5 (computed on df_va)
    # Month 7 uses Month 6 (computed on df_te[month == 6])
    prev_stats_va = {}
    st_m5 = eng.compute_month_stats(df_va)
    st_m6 = eng.compute_month_stats(df_te.loc[df_te["month"] == 6])
    prev_stats_te = {5: st_m5, 6: st_m6}

    X_tr, feat_names = eng.transform_full(df_tr, is_train=True, prev_month_stats=None)
    X_va, _ = eng.transform_full(df_va, is_train=False, prev_month_stats=prev_stats_va)
    X_te, _ = eng.transform_full(df_te, is_train=False, prev_month_stats=prev_stats_te)

    X_raw_tr = eng.transform_raw_only(df_tr)
    X_raw_va = eng.transform_raw_only(df_va)
    X_raw_te = eng.transform_raw_only(df_te)

    return (
        eng, feat_names,
        X_tr, X_va, X_te,
        X_raw_tr, X_raw_va, X_raw_te,
        y_tr, y_va, y_te,
        g_va, g_te,
        df_te["month"].to_numpy(dtype=np.int32),
    )


def main():
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier, early_stopping
    from xgboost import XGBClassifier

    manifest = json.loads((DATA_DIR / "manifest_baf_sha256.json").read_text(encoding="utf-8"))
    t_all = time.time()

    for idx, ent in enumerate(manifest["variants"], 1):
        vkey = ent["variant"]
        out_npz = OOF_DIR / f"gbdt_{vkey}.npz"
        if out_npz.exists():
            print(f"[{idx}/5] SKIP existing {out_npz.name}", flush=True)
            continue

        t0 = time.time()
        print(f"\n[{idx}/5] Loading {vkey} ({ent['file']})...", flush=True)
        df = pd.read_csv(DATA_DIR / ent["file"])
        (
            eng, feat_names,
            X_tr, X_va, X_te,
            X_raw_tr, X_raw_va, X_raw_te,
            y_tr, y_va, y_te,
            g_va, g_te,
            m_te,
        ) = build_causal_splits(df)
        del df
        gc.collect()
        print(f"  Built causal features: X_tr={X_tr.shape}, X_va={X_va.shape}, X_te={X_te.shape} ({time.time()-t0:.1f}s)", flush=True)

        # 1. LogReg (canonical banking scorecard baseline on standardized raw features)
        t1 = time.time()
        mu_r = np.mean(X_raw_tr, axis=0)
        sd_r = np.where(np.std(X_raw_tr, axis=0) > 1e-6, np.std(X_raw_tr, axis=0), 1.0)
        Xr_tr_s = np.clip((X_raw_tr - mu_r) / sd_r, -8.0, 8.0)
        Xr_va_s = np.clip((X_raw_va - mu_r) / sd_r, -8.0, 8.0)
        Xr_te_s = np.clip((X_raw_te - mu_r) / sd_r, -8.0, 8.0)
        lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=300, solver="lbfgs")
        lr.fit(Xr_tr_s, y_tr)
        lr_va = lr.predict_proba(Xr_va_s)[:, 1].astype(np.float64)
        lr_te = lr.predict_proba(Xr_te_s)[:, 1].astype(np.float64)
        m_lr = compute_baf_metrics(y_te, lr_te, g_te, lr_va, y_va)
        print(f"  [LogReg]       TPR@5%={m_lr['tpr_at_5fpr']*100:.2f}% AUC={m_lr['roc_auc']:.4f} PE={m_lr['pe_ratio_at_5fpr']:.3f} ({time.time()-t1:.1f}s)", flush=True)
        del Xr_tr_s, Xr_va_s, Xr_te_s

        # 2. Raw_LightGBM (ablation: raw features only, zero causal drift features)
        t1 = time.time()
        rlgb = LGBMClassifier(
            n_estimators=1000,
            learning_rate=0.035,
            num_leaves=63,
            min_child_samples=80,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_lambda=5.0,
            reg_alpha=1.0,
            n_jobs=6,
            random_state=42,
            verbosity=-1,
        )
        rlgb.fit(
            X_raw_tr, y_tr,
            eval_set=[(X_raw_va, y_va)],
            eval_metric="auc",
            callbacks=[early_stopping(60, verbose=False)],
        )
        rlgb_va = rlgb.predict_proba(X_raw_va)[:, 1].astype(np.float64)
        rlgb_te = rlgb.predict_proba(X_raw_te)[:, 1].astype(np.float64)
        m_rlgb = compute_baf_metrics(y_te, rlgb_te, g_te, rlgb_va, y_va)
        print(f"  [Raw_LightGBM] TPR@5%={m_rlgb['tpr_at_5fpr']*100:.2f}% AUC={m_rlgb['roc_auc']:.4f} PE={m_rlgb['pe_ratio_at_5fpr']:.3f} ({time.time()-t1:.1f}s)", flush=True)
        del X_raw_tr, X_raw_va, X_raw_te
        gc.collect()

        # 3. LightGBM (full causal drift features)
        t1 = time.time()
        lgb = LGBMClassifier(
            n_estimators=1200,
            learning_rate=0.03,
            num_leaves=63,
            min_child_samples=80,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.70,
            reg_lambda=5.0,
            reg_alpha=1.0,
            n_jobs=6,
            random_state=42,
            verbosity=-1,
        )
        lgb.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            eval_metric="auc",
            callbacks=[early_stopping(60, verbose=False)],
        )
        lgb_va = lgb.predict_proba(X_va)[:, 1].astype(np.float64)
        lgb_te = lgb.predict_proba(X_te)[:, 1].astype(np.float64)
        m_lgb = compute_baf_metrics(y_te, lgb_te, g_te, lgb_va, y_va)
        print(f"  [LightGBM]     TPR@5%={m_lgb['tpr_at_5fpr']*100:.2f}% AUC={m_lgb['roc_auc']:.4f} PE={m_lgb['pe_ratio_at_5fpr']:.3f} ({time.time()-t1:.1f}s)", flush=True)

        # 4. XGBoost (CUDA hist on RTX 4060, full causal drift features)
        t1 = time.time()
        xgb = XGBClassifier(
            n_estimators=1200,
            learning_rate=0.03,
            max_depth=6,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.70,
            reg_lambda=5.0,
            reg_alpha=1.0,
            tree_method="hist",
            device="cuda",
            eval_metric="auc",
            early_stopping_rounds=60,
            random_state=42,
            verbosity=0,
        )
        xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        xgb_va = xgb.predict_proba(X_va)[:, 1].astype(np.float64)
        xgb_te = xgb.predict_proba(X_te)[:, 1].astype(np.float64)
        m_xgb = compute_baf_metrics(y_te, xgb_te, g_te, xgb_va, y_va)
        print(f"  [XGBoost]      TPR@5%={m_xgb['tpr_at_5fpr']*100:.2f}% AUC={m_xgb['roc_auc']:.4f} PE={m_xgb['pe_ratio_at_5fpr']:.3f} ({time.time()-t1:.1f}s)", flush=True)

        # 5. CatBoost (depth-6 oblivious trees on CPU 6T, full causal drift features)
        t1 = time.time()
        cb = CatBoostClassifier(
            iterations=1400,
            learning_rate=0.045,
            depth=6,
            l2_leaf_reg=6.0,
            eval_metric="AUC",
            early_stopping_rounds=80,
            random_seed=42,
            thread_count=6,
            verbose=0,
        )
        cb.fit(X_tr, y_tr, eval_set=(X_va, y_va), use_best_model=True)
        cb_va = cb.predict_proba(X_va)[:, 1].astype(np.float64)
        cb_te = cb.predict_proba(X_te)[:, 1].astype(np.float64)
        m_cb = compute_baf_metrics(y_te, cb_te, g_te, cb_va, y_va)
        print(f"  [CatBoost]     TPR@5%={m_cb['tpr_at_5fpr']*100:.2f}% AUC={m_cb['roc_auc']:.4f} PE={m_cb['pe_ratio_at_5fpr']:.3f} ({time.time()-t1:.1f}s)", flush=True)

        np.savez_compressed(
            out_npz,
            y_va=y_va,
            y_te=y_te,
            g_va=g_va,
            g_te=g_te,
            m_te=m_te,
            LogReg_va=lr_va,
            LogReg_te=lr_te,
            Raw_LightGBM_va=rlgb_va,
            Raw_LightGBM_te=rlgb_te,
            LightGBM_va=lgb_va,
            LightGBM_te=lgb_te,
            XGBoost_va=xgb_va,
            XGBoost_te=xgb_te,
            CatBoost_va=cb_va,
            CatBoost_te=cb_te,
            n_features=np.array([X_tr.shape[1]], dtype=np.int32),
        )
        del X_tr, X_va, X_te
        gc.collect()
        print(f"  [SAVED] {out_npz.name} total variant time: {time.time()-t0:.1f}s", flush=True)

    print(f"\n[DONE] All 5 BAF GBDT+LogReg variants finished in {(time.time()-t_all)/60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
