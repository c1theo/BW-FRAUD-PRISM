"""Automated Hostile OP-16 Verification Suite for BW-FRAUD-PRISM
(5 Official NeurIPS 2022 Feedzai Bank Account Fraud Variants, 5,000,000 Rows,
1,098,375 Locked Months 6..7 Test Applications, Zero TabPFN).
"""
from __future__ import annotations

import ast
import hashlib
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets"
OOF_DIR = ROOT / "oof"
RES_DIR = ROOT / "results"
sys.path.insert(0, str(ROOT))

from baf_core import (
    CausalBAFFeatureEngine,
    compute_baf_metrics,
    compute_mondrian_conformal_scores,
)


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()


def test_1_zero_tabpfn_and_cleanroom_hygiene():
    """AST + text scan asserting ZERO TabPFN references, ZERO em/en dashes, and ZERO leaks."""
    py_files = [
        "pin_baf_manifest.py",
        "baf_core.py",
        "run_baf_gbdt.py",
        "run_baf_mlp_gpu.py",
        "run_baf_prism_stack_and_report.py",
    ]
    for fn in py_files:
        src = (ROOT / fn).read_text(encoding="utf-8")
        assert "\u2014" not in src and "\u2013" not in src, f"Em/en dash in {fn}"
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                names = [a.name for a in node.names]
                for s in [mod] + names:
                    assert "tabpfn" not in s.lower(), f"TabPFN import in {fn}: {s}"
            elif isinstance(node, ast.Name):
                assert "tabpfn" not in node.id.lower(), f"TabPFN identifier in {fn}: {node.id}"
            elif isinstance(node, ast.Attribute):
                assert "tabpfn" not in node.attr.lower(), f"TabPFN attribute in {fn}: {node.attr}"

    rep = (ROOT / "BW_FRAUD_PRISM_REPORT.md").read_text(encoding="utf-8")
    assert "\u2014" not in rep and "\u2013" not in rep, "Em/en dash in BW_FRAUD_PRISM_REPORT.md!"
    for pat in [r"[A-Za-z]:\\Users\\", r"[A-Za-z]:/Users/", r"sk-or-", r"ghp_", r"gho_"]:
        assert not re.search(pat, rep), f"Forbidden leak pattern {pat} in report!"


def test_2_dataset_manifest_sha256_pinned():
    """Verify all 5 official Feedzai BAF CSVs (5,000,000 rows) match their pinned 64-hex SHA-256 digests."""
    m = json.loads((DATA_DIR / "manifest_baf_sha256.json").read_text(encoding="utf-8"))
    assert m["n_variants"] == 5 and len(m["variants"]) == 5
    assert m["total_rows"] == 5_000_000
    for ent in m["variants"]:
        p = DATA_DIR / ent["file"]
        assert p.exists(), f"Missing {p}"
        assert p.stat().st_size == ent["bytes"]
        assert sha256_file(p) == ent["sha256"]


def test_3_hostile_month67_corruption_invariance_zero_drift():
    """Live OP-16 proof: hostile Month 6..7 label & feature corruption produces 0.000000e+00 drift."""
    from lightgbm import LGBMClassifier

    # Deterministic slice covering all 8 months from official Base.csv
    df_full = pd.read_csv(DATA_DIR / "Base.csv", nrows=250_000)
    # Ensure all months 0..7 present by sampling strided rows if needed
    if df_full["month"].nunique() < 8:
        df_full = pd.read_csv(DATA_DIR / "Base.csv").iloc[::20].reset_index(drop=True)

    df_clean = df_full.copy()
    rng = np.random.default_rng(999)

    # Corruption A: overwrite 100% of Months 6..7 labels with random bits
    df_corrupt_y = df_clean.copy()
    m67 = df_corrupt_y["month"] >= 6
    df_corrupt_y.loc[m67, "fraud_bool"] = rng.integers(0, 2, size=int(m67.sum()))

    # Corruption B: overwrite 100% of Months 6..7 numeric features AND labels with +1e9 / random
    df_corrupt_xy = df_corrupt_y.copy()
    for c in ["income", "credit_risk_score", "velocity_6h", "proposed_credit_limit"]:
        df_corrupt_xy.loc[m67, c] = 1e9

    def run_pipeline(df_in: pd.DataFrame):
        m = df_in["month"].to_numpy(dtype=np.int32)
        dtr = df_in.loc[m <= 4].reset_index(drop=True)
        dva = df_in.loc[m == 5].reset_index(drop=True)
        dte = df_in.loc[m >= 6].reset_index(drop=True)
        ytr = dtr["fraud_bool"].to_numpy(dtype=np.int32)
        yva = dva["fraud_bool"].to_numpy(dtype=np.int32)
        gva = (dva["customer_age"].to_numpy(dtype=np.float64) >= 50.0).astype(np.int32)
        gte = (dte["customer_age"].to_numpy(dtype=np.float64) >= 50.0).astype(np.int32)

        eng = CausalBAFFeatureEngine(n_ple_bins=12).fit(dtr, ytr)
        st5 = eng.compute_month_stats(dva)
        st6 = eng.compute_month_stats(dte.loc[dte["month"] == 6])
        Xtr, _ = eng.transform_full(dtr, is_train=True, prev_month_stats=None)
        Xva, _ = eng.transform_full(dva, is_train=False, prev_month_stats={})
        Xte, _ = eng.transform_full(dte, is_train=False, prev_month_stats={5: st5, 6: st6})

        clf = LGBMClassifier(n_estimators=40, learning_rate=0.08, num_leaves=15, n_jobs=1, random_state=42, verbosity=-1)
        clf.fit(Xtr, ytr)
        pva = clf.predict_proba(Xva)[:, 1].astype(np.float64)
        pte = clf.predict_proba(Xte)[:, 1].astype(np.float64)
        rva, rte = compute_mondrian_conformal_scores(pva, yva, gva, pte, gte, lam_fair=1.0)
        return Xtr, Xva, Xte, pva, pte, rva, rte

    Xtr1, Xva1, Xte1, pva1, pte1, rva1, rte1 = run_pipeline(df_clean)
    Xtr2, Xva2, Xte2, pva2, pte2, rva2, rte2 = run_pipeline(df_corrupt_y)
    Xtr3, Xva3, _, pva3, _, rva3, _ = run_pipeline(df_corrupt_xy)

    # Corruption A (Month 6..7 labels): bit-exact 0.0 drift on ALL features & predictions (Months 0..7)
    assert float(np.max(np.abs(Xte1 - Xte2))) == 0.0
    assert float(np.max(np.abs(pte1 - pte2))) == 0.0
    assert float(np.max(np.abs(rte1 - rte2))) == 0.0

    # Corruption B (Month 6..7 features + labels): bit-exact 0.0 drift on Train, Month-5 Val, & Mondrian Cal
    assert float(np.max(np.abs(Xtr1 - Xtr3))) == 0.0
    assert float(np.max(np.abs(Xva1 - Xva3))) == 0.0
    assert float(np.max(np.abs(pva1 - pva3))) == 0.0
    assert float(np.max(np.abs(rva1 - rva3))) == 0.0


def test_4_independent_disk_oof_replay_all_5_variants():
    """Independently replay all 5 persisted prism_baf_final_*.npz files across 1,098,375 locked test rows."""
    summary = json.loads((RES_DIR / "baf_prism_summary.json").read_text(encoding="utf-8"))
    assert summary["n_variants"] == 5
    arms = list(summary["aggregate_metrics"].keys())
    total_te = 0

    for v in summary["per_variant"]:
        vkey = v["variant"]
        z = np.load(OOF_DIR / f"prism_baf_final_{vkey}.npz")
        y_va = z["y_va"].astype(np.int32)
        y_te = z["y_te"].astype(np.int32)
        g_te = z["g_te"].astype(np.int32)
        m_te = z["m_te"].astype(np.int32)

        assert int(np.min(m_te)) >= 6, f"Non-test month {np.min(m_te)} leaked into {vkey} test!"
        assert len(y_te) == v["n_test"]
        total_te += len(y_te)

        for ak in arms:
            va_s = z[f"va_{ak}"].astype(np.float64)
            te_s = z[f"te_{ak}"].astype(np.float64)
            assert np.all(np.isfinite(va_s)) and np.all(np.isfinite(te_s))
            m = compute_baf_metrics(y_te, te_s, g_te, va_s, y_va)
            # float32 persisted archive parity < 2e-4 (tiny tie-break possible on discrete ranks)
            assert abs(m["roc_auc"] - v["metrics"][ak]["roc_auc"]) < 1e-4
            assert abs(m["pr_auc"] - v["metrics"][ak]["pr_auc"]) < 2e-4
            assert abs(m["tpr_at_5fpr"] - v["metrics"][ak]["tpr_at_5fpr"]) < 5e-4
            assert abs(m["pe_ratio_at_5fpr"] - v["metrics"][ak]["pe_ratio_at_5fpr"]) < 1e-3

    assert total_te == summary["total_locked_test_rows"]


def test_5_null_control_report_and_dashboard_parity():
    """Verify shuffled-label null collapses to chance, report matches summary, and dashboard PNG is valid."""
    summary = json.loads((RES_DIR / "baf_prism_summary.json").read_text(encoding="utf-8"))
    nc = summary["op16_audits"]["shuffled_label_null_base"]
    assert 0.47 <= nc["roc_auc"] <= 0.53, f"Null ROC-AUC out of chance range: {nc}"
    assert 0.03 <= nc["tpr_at_5fpr"] <= 0.07, f"Null TPR@5%FPR out of chance range: {nc}"

    rep = (ROOT / "BW_FRAUD_PRISM_REPORT.md").read_text(encoding="utf-8")
    assert f"{summary['total_rows']:,}" in rep
    assert f"{summary['total_locked_test_rows']:,}" in rep
    assert f"{summary['aggregate_metrics']['Unconstrained_PRISM']['mean_tpr_at_5fpr']*100:.2f}%" in rep
    assert f"{summary['aggregate_metrics']['BW_FRAUD_PRISM']['mean_pe_ratio_at_5fpr']:.3f}" in rep

    png = RES_DIR / "bw_fraud_prism_dashboard.png"
    assert png.exists() and png.stat().st_size > 100_000
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
