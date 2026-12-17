#!/usr/bin/env python3
"""Comprehensive regression, data-integrity, causality, and inference test suite for v5.2 Final."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/data_v5"))

from evidence_graph import evidence_report, primitive_evidence
from panel_store import DualPrep, FastPanelStore
from v5_core import (
    BASE, BOUNDS, CACHE, FLAT_CLASS, H, N_CLASS, OUT,
    EvolvedCausalNetV2, CompactMLP, apply_causal_rolling_platt,
    compute_causal_rolling_prior, fit_platt, label_audit, limit_rate,
    named_array, paired_block_ci, pmf_class, probs_to_pmf,
    probs_to_pmf_from_probs, project_pmf_limits, build_matrices,
)
from v52_final import gate0_future_perturbation_check


def test_core_contracts():
    # 1. EvolvedCausalNetV2 strict temporal causality on future step perturbation
    torch.manual_seed(7)
    m6 = EvolvedCausalNetV2(19, 29, 24, d=16).eval()
    x_seq = torch.randn(3, 20, 19)
    x_seq[:, :, 0] = 1.0
    x_seq2 = x_seq.clone()
    x_seq2[:, -1, :] = 999.0
    with torch.no_grad():
        z1 = m6.proj(x_seq.transpose(1, 2))
        z2 = m6.proj(x_seq2.transpose(1, 2))
        for blk in m6.blocks:
            z1, z2 = blk(z1), blk(z2)
        out = m6(x_seq, torch.randn(3, 29), torch.randn(3, 24))
    torch.testing.assert_close(z1[:, :, :19], z2[:, :, :19])
    assert out[0].shape == (3, 4, N_CLASS) and out[1].shape == (3, 4) and out[2].shape == (3, 4)

    # 2. CompactMLP forward & mask shape
    m1 = CompactMLP(40, 64, n_path=7).eval()
    xm = torch.randn(4, 20, 26)
    xm[:, :, 0] = 1.0
    assert m1(xm).shape == (4, 4, N_CLASS)

    # 3. 16-class PMF bin boundaries & flat separation
    r = np.array([-0.3, -0.015, -0.0001, 0.0, 0.0001, 0.03, 0.7, np.nan])
    assert pmf_class(r).tolist() == [0, 5, 6, 7, 8, 11, 15, -1]
    assert pmf_class(np.array([0.0]))[0] == FLAT_CLASS
    assert pmf_class(np.array([np.nextafter(0.0, np.inf)]))[0] == FLAT_CLASS + 1
    assert pmf_class(np.array([np.nextafter(0.0, -np.inf)]))[0] == FLAT_CLASS - 1

    # 4. No double-softmax inconsistency
    p = torch.full((1, 4, N_CLASS), 1.0 / N_CLASS)
    pp = probs_to_pmf(p)
    pp2 = probs_to_pmf_from_probs(p)
    torch.testing.assert_close(pp.sum(-1), torch.ones(1, 4))
    torch.testing.assert_close(pp2.sum(-1), torch.ones(1, 4))
    assert np.isclose(pp2[0, 0, 1], 1.0 / N_CLASS)
    assert np.isclose(pp2[0, 0, 2], 8.0 / N_CLASS)

    # 5. Exchange limit proxy & 16-class bounded truncation
    assert limit_rate(0, "2026-07-05", 1, 1) == 0.05 and limit_rate(0, "2026-07-06", 1, 1) == 0.10
    assert limit_rate(2, "2020-08-21", 0, 1) == 0.10 and limit_rate(2, "2020-08-24", 0, 1) == 0.20
    proj = project_pmf_limits(np.full(N_CLASS, 1.0 / N_CLASS), -0.1, 0.1)
    assert proj["status"] == "proxy_truncated_renormalized" and np.isclose(proj["pmf_sum"], 1.0)
    assert proj["interior_pmf"][13] > 0 and proj["interior_pmf"][14] == 0.0 and proj["interior_pmf"][0] == 0.0

    # 6. Platt positive-slope guard
    rng = np.random.default_rng(1)
    z_inv = rng.normal(size=(200, 4))
    y_inv = (z_inv < 0).astype(int)
    cal_safe = fit_platt(z_inv, y_inv, allow_negative=False)
    assert all(cal_safe[str(h)]["coef"] > 0 for h in H)

    # 7. EvidenceGraph future-provenance guard
    try:
        primitive_evidence("2026-12-01", "2026-12-02")
        raise AssertionError("Expected ValueError on future evidence provenance")
    except ValueError:
        pass
    rep = evidence_report(["price_path"], {"price_path": {"quality": "observed", "incremental_gain": 0.01}})
    assert rep["price_path"]["state"] == "SUPPORT" and rep["investor_identity"]["state"] == "UNKNOWN"

    # 8. Purged calendar splits audit
    dates, split, *_ = build_matrices()
    audit = label_audit(dates, split)
    assert audit["status"] == "passed" and split["train_end"] + 20 == split["es_start"]


def test_data_cache_and_st_integrity():
    dates = np.load(CACHE / "dates.npy").astype("datetime64[D]")
    n_s, n_d = 5475, len(dates)

    # Verify _cache matches v4 Parquet across 2016, 2023, 2026 with 0 mismatches on limit cols & ST rule
    sync_hdr_cols = ["lim_up", "lim_dn", "limit_up_count_20", "limit_dn_count_20", "lim_up_streak", "lim_dn_streak"]
    sync_raw_cols = ["one_up", "one_dn", "limit_up_rate", "limit_down_rate"]
    for yr in [2016, 2023, 2026]:
        df = pd.read_parquet(BASE / f"year={yr}/data.parquet", columns=["sid", "date"] + sync_hdr_cols + sync_raw_cols)
        di = np.searchsorted(dates, df["date"].to_numpy("datetime64[D]"))
        si = df["sid"].to_numpy()
        for c in sync_hdr_cols:
            arr = np.asarray(named_array(c))[si, di]
            assert int(np.sum(arr != df[c].to_numpy())) == 0, (yr, c)
        for c in sync_raw_cols:
            arr = np.asarray(named_array(c))[si, di]
            assert int(np.sum(~np.isclose(arr, df[c].to_numpy(np.float32), equal_nan=True))) == 0, (yr, c)

    # Verify 2026-07-06 Mainboard ST 10% flags persisted in Parquet
    df26 = pd.read_parquet(BASE / "year=2026/data.parquet", columns=["date", "board", "is_st", "ret_1", "lim_up", "lim_dn", "limit_up_rate", "limit_down_rate"])
    post_st = df26[(pd.to_datetime(df26["date"]) >= pd.Timestamp("2026-07-06")) & df26["board"].isin([0, 1]) & (df26["is_st"] == 1)]
    assert int((post_st["limit_up_rate"] == 5).sum()) == 0
    assert int((post_st["limit_down_rate"] == 5).sum()) == 0
    assert int(post_st["lim_up"].sum()) > 100 and int(post_st["lim_dn"].sum()) > 100


def test_store_gate0_and_inference():
    store = FastPanelStore(years=[2023, 2024, 2025, 2026])
    g0 = gate0_future_perturbation_check(store)
    assert g0["status"] == "passed" and g0["v51_bitwise_equal"] and g0["v52_bitwise_equal"] and g0["rolling_prior_bitwise_equal"]

    # Verify NaN forward labels remain -1 (never 0)
    t26_ids = store.rows(2026, store.split["test_start"], store.n_d)
    y26, r26 = store.labels(t26_ids)
    for j in range(len(H)):
        assert np.array_equal(y26[:, j] == -1, ~np.isfinite(r26[:, j]))

    # Verify Weekly/Monthly PeriodContext causality
    for f in ["weekly", "monthly"]:
        ok = store.ctx_idx[f] >= 0
        assert np.all(store.ctx_source_ends[f][ok] < store.dates[ok])

    # Run fast inference CLI smoke test on final assembled bundle if present
    if (OUT / "v52_final_report.json").exists():
        p = subprocess.run(
            [sys.executable, str(ROOT / "experiments/data_v5/v52_final.py"), "--mode", "infer", "--fast-recent", "--date", "2026-12-16", "--top-n", "20"],
            capture_output=True, text=True, check=True,
        )
        assert "[Infer 2026-12-16]" in p.stdout, p.stdout


def main():
    test_core_contracts()
    test_data_cache_and_st_integrity()
    test_store_gate0_and_inference()
    print(json.dumps({
        "status": "passed",
        "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tests": ["core_contracts", "data_cache_and_2026_st_integrity", "gate0_and_infer_cli"],
    }, indent=2))


if __name__ == "__main__":
    main()
