"""Train and persist strictly causal Gorishniy (NeurIPS 2022) Piecewise-Linear-Embedding
Tabular ResNet (MLP_PLE) on local RTX 4060 CUDA across ALL 5 official Feedzai BAF variants
(5,000,000 rows, Months 0..4 Train -> Month 5 Early Stop -> Months 6..7 Locked Test).
"""
from __future__ import annotations

import gc
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets"
OOF_DIR = ROOT / "oof"
OOF_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from baf_core import CausalBAFFeatureEngine, compute_baf_metrics, fit_predict_mlp_ple_baf


def main():
    import torch

    print(f"[INFO] PyTorch CUDA: {torch.cuda.is_available()} | {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)
    manifest = json.loads((DATA_DIR / "manifest_baf_sha256.json").read_text(encoding="utf-8"))
    t_all = time.time()

    for idx, ent in enumerate(manifest["variants"], 1):
        vkey = ent["variant"]
        out_npz = OOF_DIR / f"mlp_ple_{vkey}.npz"
        if out_npz.exists():
            print(f"[{idx}/5] SKIP existing {out_npz.name}", flush=True)
            continue

        t0 = time.time()
        print(f"\n[{idx}/5] Loading {vkey} ({ent['file']}) for MLP_PLE...", flush=True)
        df = pd.read_csv(DATA_DIR / ent["file"])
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
        st_m5 = eng.compute_month_stats(df_va)
        st_m6 = eng.compute_month_stats(df_te.loc[df_te["month"] == 6])

        X_tr, _ = eng.transform_full(df_tr, is_train=True, prev_month_stats=None)
        X_va, _ = eng.transform_full(df_va, is_train=False, prev_month_stats={})
        X_te, _ = eng.transform_full(df_te, is_train=False, prev_month_stats={5: st_m5, 6: st_m6})
        del df, df_tr, df_va, df_te
        gc.collect()

        Xp_tr = eng.transform_ple(X_tr)
        Xp_va = eng.transform_ple(X_va)
        Xp_te = eng.transform_ple(X_te)
        del X_tr, X_va, X_te
        gc.collect()
        print(f"  Built PLE tensors: {Xp_tr.shape} ({time.time()-t0:.1f}s)", flush=True)

        t1 = time.time()
        p_va, p_te = fit_predict_mlp_ple_baf(Xp_tr, y_tr, Xp_va, y_va, Xp_te, seed=42, epochs=12)
        met = compute_baf_metrics(y_te, p_te, g_te, p_va, y_va)
        print(
            f"  [MLP_PLE] {vkey:12s} TPR@5%={met['tpr_at_5fpr']*100:.2f}% "
            f"AUC={met['roc_auc']:.4f} PR-AUC={met['pr_auc']:.4f} PE={met['pe_ratio_at_5fpr']:.3f} ({time.time()-t1:.1f}s)",
            flush=True,
        )
        np.savez_compressed(
            out_npz,
            y_va=y_va,
            y_te=y_te,
            g_va=g_va,
            g_te=g_te,
            MLP_PLE_va=p_va,
            MLP_PLE_te=p_te,
        )
        del Xp_tr, Xp_va, Xp_te
        gc.collect()

    print(f"\n[DONE] All 5 BAF MLP_PLE variants finished in {(time.time()-t_all)/60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
