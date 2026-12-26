"""Pin exact 64-hex SHA-256 checksums and profile all 5 official NeurIPS 2022 Feedzai
Bank Account Fraud (BAF) Multi-Shift & Fairness Suite datasets:
  Base, Variant I, Variant II, Variant III, Variant V (5,000,000 total rows).
"""
from __future__ import annotations

import hashlib
import json
import pathlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets"

VARIANTS = [
    ("Base", "Base.csv", "Original temporal & group distribution (baseline)"),
    ("Variant_I", "Variant I.csv", "Higher group size disparity (age >= 50 underrepresented)"),
    ("Variant_II", "Variant II.csv", "Higher prevalence disparity (5x fraud rate gap across age)"),
    ("Variant_III", "Variant III.csv", "Higher separability disparity (extra noisy/informative features)"),
    ("Variant_V", "Variant V.csv", "Combined temporal + covariate + prevalence shift in Months 6-7"),
]


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    entries = []
    cols_ref = None
    for vkey, fname, desc in VARIANTS:
        p = DATA_DIR / fname
        digest = sha256_file(p)
        df = pd.read_csv(p)
        tr = df["month"] <= 4
        va = df["month"] == 5
        te = df["month"] >= 6
        old_te = te & (df["customer_age"] >= 50)
        yng_te = te & (df["customer_age"] < 50)
        old_va = va & (df["customer_age"] >= 50)
        yng_va = va & (df["customer_age"] < 50)

        ent = {
            "variant": vkey,
            "file": fname,
            "shift_description": desc,
            "bytes": int(p.stat().st_size),
            "sha256": digest,
            "n_rows": int(len(df)),
            "n_cols": int(df.shape[1]),
            "n_train_m0_4": int(tr.sum()),
            "n_val_m5": int(va.sum()),
            "n_test_m6_7": int(te.sum()),
            "fraud_rate_train": round(float(df.loc[tr, "fraud_bool"].mean()), 6),
            "fraud_rate_val": round(float(df.loc[va, "fraud_bool"].mean()), 6),
            "fraud_rate_test": round(float(df.loc[te, "fraud_bool"].mean()), 6),
            "fraud_rate_val_age_ge50": round(float(df.loc[old_va, "fraud_bool"].mean()), 6),
            "fraud_rate_val_age_lt50": round(float(df.loc[yng_va, "fraud_bool"].mean()), 6),
            "fraud_rate_test_age_ge50": round(float(df.loc[old_te, "fraud_bool"].mean()), 6),
            "fraud_rate_test_age_lt50": round(float(df.loc[yng_te, "fraud_bool"].mean()), 6),
            "share_test_age_ge50": round(float(old_te.sum() / te.sum()), 4),
            "cat_cols": [c for c in df.columns if df[c].dtype == object or str(df[c].dtype) == "string"],
            "extra_cols": [c for c in df.columns if c.startswith("x")],
        }
        entries.append(ent)
        if cols_ref is None:
            cols_ref = list(df.columns)
        print(
            f"{vkey:12s} N={ent['n_rows']:,} cols={ent['n_cols']} "
            f"tr/va/te={ent['n_train_m0_4']:,}/{ent['n_val_m5']:,}/{ent['n_test_m6_7']:,} "
            f"fr={ent['fraud_rate_train']*100:.2f}%/{ent['fraud_rate_val']*100:.2f}%/{ent['fraud_rate_test']*100:.2f}% "
            f"(te_old={ent['fraud_rate_test_age_ge50']*100:.2f}% te_yng={ent['fraud_rate_test_age_lt50']*100:.2f}% share_old={ent['share_test_age_ge50']*100:.1f}%) "
            f"sha={digest[:12]}",
            flush=True,
        )

    manifest = {
        "suite": "Official NeurIPS 2022 Feedzai Bank Account Fraud (BAF) Multi-Shift & Fairness Suite",
        "source": "Kaggle sgpjesus/bank-account-fraud-dataset-neurips-2022 (Jesus et al., NeurIPS 2022)",
        "protocol": "Strict chronological split: Months 0..4 Train, Month 5 Val/Calibration, Months 6..7 Locked Test",
        "protected_group": "customer_age >= 50 (older) vs customer_age < 50 (younger)",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_variants": len(entries),
        "total_rows": sum(e["n_rows"] for e in entries),
        "base_columns": cols_ref,
        "variants": entries,
    }
    out = DATA_DIR / "manifest_baf_sha256.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Pinned {len(entries)} variants ({manifest['total_rows']:,} rows) -> {out}")
    print("Base columns:", cols_ref)


if __name__ == "__main__":
    main()
