#!/usr/bin/env python3
"""v5.2 Final Unified Pipeline:
- Dual-Track System:
  * Track A (Executable Alpha Ranking): 50/50 within-day rank-z ensemble of
    `M6_evolved_v52_r2` (Stock-Only Causal TCN `oo_rank` head) + `B2_hgb_exec_v52`
    (Stock-Only HistGradientBoostingRegressor on `open[t+1]->open[t+1+h]` rank).
  * Track B (PMF & Causal Probability Calibration): 50/50 PMF ensemble of
    `M1_compact_mlp_full` (6.73M-row calibrated MLP) + `M6_evolved_v52_r2` PMF head,
    evaluated with both static `cal_2024` Platt scaling and strictly causal 60-day
    rolling prior-shift adjustment (`d' + h <= origin`).
- CLI Modes:
  * `--mode assemble` (reuses saved neural checkpoints, persists HGB/prep/calibration,
    runs Gate 0, paired block bootstrap, EvidenceGraph ablation, Next-Open T+1 economics)
  * `--mode infer` (production/research signal ranking for any date)
  * `--mode train` (GPU/MPS/CPU-ready training entrypoint for future full retraining)
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor

from evidence_graph import evidence_report, incremental_gain
from panel_store import (
    FastPanelStore, DualPrep, build_r2_snap, cross_sectional_rank_z,
    _precompute_date_groups, fast_daily_ic, fit_model_cal, eval_pmf_metrics,
    eval_deciles_and_oo, _cs_zscore,
)
from v5_core import (
    ROOT, H, N_CLASS, FLAT_CLASS, ENV_COLS, OUT,
    V52_SEQ_COLS, V52_CSZ_COLS, V52_SNAP_EXTRA,
    CompactMLP, EvolvedCausalNetV2, select_device, pmf_class, pmf_rps_loss,
    label_audit, paired_block_ci, compute_causal_rolling_prior,
    apply_platt, apply_causal_rolling_platt, limit_rate, project_pmf_limits,
)

OUT.mkdir(parents=True, exist_ok=True)


def gate0_future_perturbation_check(store: FastPanelStore) -> dict:
    """Constructive Gate 0 audit: corrupting d > t leaves features, cs_z, ctx & rolling prior bitwise identical."""
    test_dis = [19, 100, 500, store.split["train_end"] - 1, store.split["gate_start"], store.split["test_start"]]
    sample_ids = np.array([[di, si] for di in test_dis for si in [0, 10, 500, 2000]], dtype=np.int32)
    sample_ids = sample_ids[store.valid_obs[sample_ids[:, 1], sample_ids[:, 0]]]
    max_t = int(sample_ids[:, 0].max())

    x51_0, ctx0 = store.get_v51_batch(sample_ids)
    x52_0, sp52_0, ctx52_0 = store.get_v52_batch(sample_ids)
    csz_before = _cs_zscore(store.arr["ret_1"][:, :max_t + 1], store.valid_obs[:, :max_t + 1])
    prior_before = store.causal_prior[:max_t + 1].copy() if store.causal_prior is not None else None

    saved = {}
    for k in ["close", "fwd_close", "ret_1", "volatility_20", "atr14_norm", "turnover", "log1p_turnover", "pos60"]:
        saved[k] = store.arr[k][:, max_t + 1:].copy()
        store.arr[k][:, max_t + 1:] = np.nan
    saved_env = {k: v[max_t + 1:].copy() for k, v in store.env.items()}
    for k in store.env:
        store.env[k][max_t + 1:] = 999.0

    x51_1, ctx1 = store.get_v51_batch(sample_ids)
    x52_1, sp52_1, ctx52_1 = store.get_v52_batch(sample_ids)
    csz_after = _cs_zscore(store.arr["ret_1"][:, :max_t + 1], store.valid_obs[:, :max_t + 1])
    prior_after = compute_causal_rolling_prior(store.arr["fwd_close"])[:max_t + 1] if prior_before is not None else None

    for k, v in saved.items():
        store.arr[k][:, max_t + 1:] = v
    for k, v in saved_env.items():
        store.env[k][max_t + 1:] = v

    ok51 = bool(np.array_equal(x51_0, x51_1, equal_nan=True) and np.array_equal(ctx0, ctx1, equal_nan=True))
    ok52 = bool(
        np.array_equal(x52_0, x52_1, equal_nan=True)
        and np.array_equal(sp52_0, sp52_1, equal_nan=True)
        and np.array_equal(ctx52_0, ctx52_1, equal_nan=True)
        and np.array_equal(csz_before, csz_after, equal_nan=True)
    )
    ok_prior = True if prior_before is None else bool(np.array_equal(prior_before, prior_after, equal_nan=True))
    assert ok51 and ok52 and ok_prior, f"Gate 0 failed: ok51={ok51}, ok52={ok52}, ok_prior={ok_prior}"
    return {
        "status": "passed",
        "n_tested_origins": int(len(sample_ids)),
        "max_origin_di": max_t,
        "v51_bitwise_equal": ok51,
        "v52_bitwise_equal": ok52,
        "rolling_prior_bitwise_equal": ok_prior,
        "label_purge": label_audit(store.dates, store.split),
    }


def predict_m1(model: CompactMLP, store: FastPanelStore, prep: DualPrep, ids: np.ndarray, device: torch.device, batch: int = 16384) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for a in range(0, len(ids), batch):
            x, ctx = store.get_v51_batch(ids[a:a + batch])
            x, ctx = prep.transform_v51(x, ctx)
            out = model(torch.from_numpy(x).to(device), torch.from_numpy(ctx).to(device))
            probs.append(torch.softmax(out, dim=-1).cpu().numpy())
    return np.concatenate(probs, 0)


def predict_m6(model: EvolvedCausalNetV2, store: FastPanelStore, prep: DualPrep, ids: np.ndarray, device: torch.device, batch: int = 16384):
    model.eval()
    ps, ccs, oos = [], [], []
    with torch.no_grad():
        for a in range(0, len(ids), batch):
            x, sp, ctx = store.get_v52_batch(ids[a:a + batch])
            x, sp, ctx = prep.transform_v52(x, sp, ctx)
            lg, cc, oo = model(
                torch.from_numpy(x).to(device),
                torch.from_numpy(sp).to(device),
                torch.from_numpy(ctx).to(device),
            )
            ps.append(torch.softmax(lg, dim=-1).cpu().numpy())
            ccs.append(cc.cpu().numpy())
            oos.append(oo.cpu().numpy())
    return np.concatenate(ps, 0), np.concatenate(ccs, 0), np.concatenate(oos, 0)


def train_b2_hgb_exec(store: FastPanelStore, prep: DualPrep, oo_rk: np.ndarray, train_hgb_ids: np.ndarray) -> tuple[list, float]:
    t0 = time.time()
    X_tr = build_r2_snap(store, prep, train_hgb_ids)
    y_tr = oo_rk[train_hgb_ids[:, 1], train_hgb_ids[:, 0]]
    models = []
    for j, _ in enumerate(H):
        ok = np.isfinite(y_tr[:, j])
        reg = HistGradientBoostingRegressor(
            max_iter=100, max_leaf_nodes=31, min_samples_leaf=300,
            l2_regularization=10.0, learning_rate=0.05, random_state=20261217,
        ).fit(X_tr[ok], y_tr[ok, j])
        models.append(reg)
    elapsed = round(time.time() - t0, 2)
    del X_tr
    gc.collect()
    return models, elapsed


def predict_b2_hgb(models: list, store: FastPanelStore, prep: DualPrep, ids: np.ndarray) -> np.ndarray:
    X = build_r2_snap(store, prep, ids)
    out = np.column_stack([m.predict(X) for m in models]).astype(np.float32)
    del X
    return out


def compute_hybrid_oo_score(ids: np.ndarray, oo_m6: np.ndarray, oo_hgb: np.ndarray) -> np.ndarray:
    """Track A unbiased 50/50 within-day rank-z blend of `M6_evolved_v52_r2` and `B2_hgb_exec_v52`."""
    di = ids[:, 0]
    out = np.empty_like(oo_m6, dtype=np.float32)
    for j in range(len(H)):
        out[:, j] = 0.5 * cross_sectional_rank_z(di, oo_m6[:, j]) + 0.5 * cross_sectional_rank_z(di, oo_hgb[:, j])
    return out


def run_evidence_ablation(model: EvolvedCausalNetV2, store: FastPanelStore, prep: DualPrep, gate_ids: np.ndarray, r_gate: np.ndarray, cal_m6: dict, gate_groups: list, device: torch.device) -> dict:
    p_full, cc_full, _ = predict_m6(model, store, prep, gate_ids, device)
    m_full, _, _, _ = eval_pmf_metrics(store, gate_ids, p_full, r_gate, cal_m6, cc_full, groups=gate_groups)
    base_ll5 = m_full["5"]["calibrated"]["logloss"]
    base_ic5 = m_full["5"]["daily_ic_excess_head"]["mean_ic"]

    seq_idx = {c: i for i, c in enumerate(V52_SEQ_COLS)}
    snap_names = [f"csz_{c}" for c in V52_CSZ_COLS] + V52_SNAP_EXTRA
    snap_idx = {c: i for i, c in enumerate(snap_names)}

    group_masks = {
        "price_path": {
            "seq": [seq_idx[c] for c in ["ret_1", "overnight", "intraday", "range", "close_loc", "upper_shadow", "lower_shadow", "ma5_ratio"]],
            "snap": [snap_idx[c] for c in ["csz_ret_1", "csz_ret_5", "csz_ret_20", "csz_range", "csz_upper_shadow", "csz_lower_shadow"]],
        },
        "volume_turnover": {
            "seq": [seq_idx[c] for c in ["vol_ratio20", "amt_ratio20", "log1p_turnover"]],
            "snap": [snap_idx[c] for c in ["csz_log1p_turnover", "csz_vol_ratio20", "csz_amt_ratio20", "csz_vol_z60_ex", "vol_z60_ex"]],
        },
        "volatility_position": {
            "seq": [seq_idx[c] for c in ["volatility_20", "ma20_ratio", "pos20", "pos60", "atr14_norm", "rally_from_low20", "dd_from_high20"]],
            "snap": [snap_idx[c] for c in ["csz_volatility_20", "csz_atr14_norm", "csz_rally_from_low20", "csz_dd_from_high20"]],
        },
        "history_regime": {
            "seq": [],
            "snap": [snap_idx[c] for c in ["limit_up_count_20", "one_up", "one_dn", "log1p_hist_days", "resumption_day", "board_chinext", "board_szmain", "board_star", "st_known", "is_st_known"]],
        },
        "weekly_monthly_context": {"seq": [], "snap": [], "ctx_all": True},
    }

    outcomes = {}
    model.eval()
    for gname, spec in group_masks.items():
        ps, ccs = [], []
        with torch.no_grad():
            for a in range(0, len(gate_ids), 16384):
                x, sp, ctx = store.get_v52_batch(gate_ids[a:a + 16384])
                x, sp, ctx = prep.transform_v52(x, sp, ctx)
                if spec["seq"]:
                    x[:, :, spec["seq"]] = 0.0
                if spec["snap"]:
                    sp[:, spec["snap"]] = 0.0
                if spec.get("ctx_all"):
                    ctx[:, :] = 0.0
                lg, cc, _ = model(torch.from_numpy(x).to(device), torch.from_numpy(sp).to(device), torch.from_numpy(ctx).to(device))
                ps.append(torch.softmax(lg, dim=-1).cpu().numpy())
                ccs.append(cc.cpu().numpy())
        p_ab, cc_ab = np.concatenate(ps, 0), np.concatenate(ccs, 0)
        m_ab, _, _, _ = eval_pmf_metrics(store, gate_ids, p_ab, r_gate, cal_m6, cc_ab, groups=gate_groups)
        gain_ic = incremental_gain(base_ic5, m_ab["5"]["daily_ic_excess_head"]["mean_ic"], lower_is_better=False)
        gain_ll = incremental_gain(base_ll5, m_ab["5"]["calibrated"]["logloss"], lower_is_better=True)
        outcomes[gname] = {"quality": "observed", "incremental_gain": gain_ic, "delta_ic5": round(gain_ic, 5), "delta_ll5": round(gain_ll, 6)}
    rep = evidence_report(list(group_masks.keys()), outcomes)
    for g, o in outcomes.items():
        rep[g]["delta_ic5"] = o["delta_ic5"]
        rep[g]["delta_ll5"] = o["delta_ll5"]
    return rep


def run_limit_projection_audit(store: FastPanelStore, ids: np.ndarray, p_pmf: np.ndarray, max_rows: int = 100000) -> dict:
    """Bounded 16-class next-day limit projection audit on Hybrid PMF predictions."""
    n = min(len(ids), max_rows)
    step = max(1, len(ids) // n)
    idx = np.arange(0, len(ids), step)[:n]
    sub_ids, sub_p = ids[idx], p_pmf[idx, 0]
    di, si = sub_ids[:, 0], sub_ids[:, 1]

    examples = []
    outside_obs = 0
    for i in range(n):
        d, s = int(di[i]), int(si[i])
        dt = store.dates[d]
        tgt_d = d + 1
        rate = limit_rate(
            store.board[s], store.dates[min(tgt_d, store.n_d - 1)],
            is_st=store.arr["is_st"][s, d], st_known=int(store.arr["st_known"][s, d]),
        )
        res = project_pmf_limits(sub_p[i], -rate, rate)
        if i < 5:
            examples.append(res)
        if tgt_d < store.n_d:
            r1 = store.arr["fwd_close"][s, tgt_d] / store.arr["fwd_close"][s, d] - 1.0
            if np.isfinite(r1) and (r1 < -rate - 1e-4 or r1 > rate + 1e-4):
                outside_obs += 1
    return {
        "model": "Hybrid_v52_Final",
        "evaluated_rows": int(n),
        "support": "next-grid-day conditional returns only; observed returns never clipped",
        "observed_outside_default_proxy": int(outside_obs),
        "examples": examples,
    }


def _oo_ic_series(store: FastPanelStore, ids: np.ndarray, score: np.ndarray, horizon: int = 5) -> pd.Series:
    di, si = ids[:, 0], ids[:, 1]
    ex, en = di + 1 + horizon, di + 1
    ok_d = ex < store.n_d
    oo = np.full(len(ids), np.nan, dtype=np.float32)
    oo[ok_d] = store.open_adj[si[ok_d], ex[ok_d]] / store.open_adj[si[ok_d], en[ok_d]] - 1.0
    groups = _precompute_date_groups(store.dates, ids)
    _, s_ic = fast_daily_ic(groups, score, oo)
    return s_ic


def mode_assemble(args):
    torch.set_num_threads(args.threads)
    device = select_device(args.device)
    t_all = time.time()
    store = FastPanelStore()

    g0 = gate0_future_perturbation_check(store)
    (OUT / "gate0_receipt.json").write_text(json.dumps(g0, ensure_ascii=False, indent=2))
    print("[Gate 0]", {k: v for k, v in g0.items() if k != "label_purge"}, flush=True)

    train_full_ids = store.multi_year_rows(range(2016, 2024), 0, store.split["train_end"], stride=1)
    train_hgb_ids = store.multi_year_rows(range(2016, 2024), 0, store.split["train_end"], stride=16)
    cal_ids = store.rows(2024, store.split["cal_start"], store.split["cal_end"])
    gate_ids = store.rows(2024, store.split["gate_start"], store.split["gate_end"])
    t25_ids = store.rows(2025, store.split["test_start"], store.n_d)
    t26_ids = store.rows(2026, store.split["test_start"], store.n_d)

    prep_path = OUT / "prep_v52_final.npz"
    if prep_path.exists() and not args.refit_prep:
        prep = DualPrep.load(prep_path)
        print("[DualPrep] Loaded cached train-only stats from", prep_path.name, flush=True)
    else:
        prep = DualPrep().fit(store, train_full_ids)
        prep.save(prep_path)
        print("[DualPrep] Fitted train-only stats & saved ->", prep_path.name, flush=True)

    hgb_path = OUT / "B2_hgb_exec_v52_bundle.pkl"
    if hgb_path.exists() and not args.refit_hgb:
        with hgb_path.open("rb") as f:
            hgb_bundle = pickle.load(f)
        hgb_models, hgb_sec = hgb_bundle["models"], hgb_bundle["train_seconds"]
        print(f"[B2_hgb_exec_v52] Loaded bundle ({hgb_sec}s recorded)", flush=True)
    else:
        print(f"[B2_hgb_exec_v52] Fitting stock-only exec_oo_rank trees (rows={len(train_hgb_ids):,})...", flush=True)
        _, oo_rk = store.precompute_train_ranks()
        hgb_models, hgb_sec = train_b2_hgb_exec(store, prep, oo_rk, train_hgb_ids)
        with hgb_path.open("wb") as f:
            pickle.dump({"models": hgb_models, "train_rows": int(len(train_hgb_ids)), "train_seconds": hgb_sec}, f)
        print(f"[B2_hgb_exec_v52] Trained & saved in {hgb_sec}s", flush=True)

    # Load converged neural checkpoints
    m1_ck = torch.load(OUT / "M1_compact_mlp_full_checkpoint.pt", map_location="cpu", weights_only=False)
    m1 = CompactMLP(40, 64, n_path=7).to(device)
    m1.load_state_dict(m1_ck["model"])

    m6_ck = torch.load(OUT / "M6_evolved_v52_r2_checkpoint.pt", map_location="cpu", weights_only=False)
    m6 = EvolvedCausalNetV2(len(V52_SEQ_COLS), len(V52_CSZ_COLS) + len(V52_SNAP_EXTRA), 24, d=40).to(device)
    m6.load_state_dict(m6_ck["model"])

    _, r_cal = store.labels(cal_ids)
    _, r_gate = store.labels(gate_ids)
    _, r_t25 = store.labels(t25_ids)
    _, r_t26 = store.labels(t26_ids)

    gate_groups = _precompute_date_groups(store.dates, gate_ids)
    t25_groups = _precompute_date_groups(store.dates, t25_ids)
    t26_groups = _precompute_date_groups(store.dates, t26_ids)

    splits = [
        ("gate", gate_ids, r_gate, gate_groups),
        ("test_2025", t25_ids, r_t25, t25_groups),
        ("test_2026", t26_ids, r_t26, t26_groups),
    ]

    p_m1_c = predict_m1(m1, store, prep, cal_ids, device)
    p_m6_c, _, _ = predict_m6(m6, store, prep, cal_ids, device)
    p_hyb_c = 0.5 * p_m1_c + 0.5 * p_m6_c

    cal_all = {
        "M1_compact_mlp_full": fit_model_cal(p_m1_c, r_cal),
        "M6_evolved_v52_r2": fit_model_cal(p_m6_c, r_cal),
        "Hybrid_v52_Final": fit_model_cal(p_hyb_c, r_cal),
    }
    (OUT / "calibration_v52_final.json").write_text(json.dumps(cal_all, indent=2))

    eval_store = {m: {} for m in ["M1_compact_mlp_full", "M6_evolved_v52_r2", "Hybrid_v52_Final"]}
    series_ll_st = {m: {} for m in eval_store}
    series_ll_rl = {m: {} for m in eval_store}
    series_ic = {m: {} for m in eval_store}
    oo_exec_report = {m: {} for m in ["M6_evolved_v52_r2", "B2_hgb_exec_v52", "Hybrid_v52_Final"]}
    oo_ic_series = {m: {} for m in oo_exec_report}

    p_hyb_26_cache = None
    for sp_name, ids_sp, r_sp, grps in splits:
        p1 = predict_m1(m1, store, prep, ids_sp, device)
        p6, cc6, oo6 = predict_m6(m6, store, prep, ids_sp, device)
        hgb_oo = predict_b2_hgb(hgb_models, store, prep, ids_sp)
        hyb_oo = compute_hybrid_oo_score(ids_sp, oo6, hgb_oo)
        hyb_p = 0.5 * p1 + 0.5 * p6
        if sp_name == "test_2026":
            p_hyb_26_cache = hyb_p

        for mname, p_arr, ex_arr in [
            ("M1_compact_mlp_full", p1, None),
            ("M6_evolved_v52_r2", p6, cc6),
            ("Hybrid_v52_Final", hyb_p, hyb_oo),
        ]:
            met, ic_s, lls, llr = eval_pmf_metrics(store, ids_sp, p_arr, r_sp, cal_all[mname], ex_arr, groups=grps)
            eval_store[mname][sp_name] = met
            series_ll_st[mname][sp_name] = lls
            series_ll_rl[mname][sp_name] = llr
            series_ic[mname][sp_name] = ic_s

        for mname, sc in [
            ("M6_evolved_v52_r2", oo6[:, 2]),
            ("B2_hgb_exec_v52", hgb_oo[:, 2]),
            ("Hybrid_v52_Final", hyb_oo[:, 2]),
        ]:
            oo_exec_report[mname][sp_name] = eval_deciles_and_oo(store, ids_sp, sc, horizon=5)
            oo_ic_series[mname][sp_name] = _oo_ic_series(store, ids_sp, sc, horizon=5)

    paired = {}
    for sp_name, *_ in splits:
        paired[sp_name] = {}
        for h in H:
            # 1) Rolling causal calibration vs Static calibration on Hybrid PMF
            d_rl = pd.concat([series_ll_st["Hybrid_v52_Final"][sp_name][h].rename("b"), series_ll_rl["Hybrid_v52_Final"][sp_name][h].rename("c")], axis=1).dropna()
            # 2) M1_full static vs Hybrid rolling
            d_m1_hr = pd.concat([series_ll_st["M1_compact_mlp_full"][sp_name][h].rename("b"), series_ll_rl["Hybrid_v52_Final"][sp_name][h].rename("c")], axis=1).dropna()
            # 3) M1_full static vs Hybrid static
            d_m1_hs = pd.concat([series_ll_st["M1_compact_mlp_full"][sp_name][h].rename("b"), series_ll_st["Hybrid_v52_Final"][sp_name][h].rename("c")], axis=1).dropna()
            # 4) IC M1 vs Hybrid Track B/A
            d_ic = pd.concat([series_ic["M1_compact_mlp_full"][sp_name][h].rename("b"), series_ic["Hybrid_v52_Final"][sp_name][h].rename("c")], axis=1).dropna()
            paired[sp_name][str(h)] = {
                "hybrid_static_vs_rolling_causal_ll": paired_block_ci((d_rl["b"] - d_rl["c"]).to_numpy()),
                "M1_static_vs_hybrid_rolling_causal_ll": paired_block_ci((d_m1_hr["b"] - d_m1_hr["c"]).to_numpy()),
                "M1_static_vs_hybrid_static_ll": paired_block_ci((d_m1_hs["b"] - d_m1_hs["c"]).to_numpy()),
                "M1_vs_hybrid_ic": paired_block_ci((d_ic["c"] - d_ic["b"]).to_numpy()),
            }
        # Paired OO_IC at h=5: Hybrid vs M6 and Hybrid vs B2_hgb_exec
        d_oo_m6 = pd.concat([oo_ic_series["M6_evolved_v52_r2"][sp_name].rename("b"), oo_ic_series["Hybrid_v52_Final"][sp_name].rename("c")], axis=1).dropna()
        d_oo_b2 = pd.concat([oo_ic_series["B2_hgb_exec_v52"][sp_name].rename("b"), oo_ic_series["Hybrid_v52_Final"][sp_name].rename("c")], axis=1).dropna()
        paired[sp_name]["h5_exec_oo_ic"] = {
            "hybrid_vs_M6": paired_block_ci((d_oo_m6["c"] - d_oo_m6["b"]).to_numpy()),
            "hybrid_vs_B2_exec": paired_block_ci((d_oo_b2["c"] - d_oo_b2["b"]).to_numpy()),
        }

    ev_graph = run_evidence_ablation(m6, store, prep, gate_ids, r_gate, cal_all["M6_evolved_v52_r2"], gate_groups, device)
    lim_diag = run_limit_projection_audit(store, t26_ids, p_hyb_26_cache, max_rows=100000)
    (OUT / "limit_projection_diagnostic.json").write_text(json.dumps(lim_diag, ensure_ascii=False, indent=2))

    report = {
        "schema": "v5.2-final-dual-track-v1",
        "gate0": g0,
        "splits": {
            "train_full": int(len(train_full_ids)),
            "train_hgb": int(len(train_hgb_ids)),
            "cal": int(len(cal_ids)),
            "gate": int(len(gate_ids)),
            "test_2025": int(len(t25_ids)),
            "test_2026": int(len(t26_ids)),
        },
        "components": {
            "M1_compact_mlp_full": m1_ck.get("meta", {"parameters": 6816, "train_rows": int(len(train_full_ids))}),
            "M6_evolved_v52_r2": {
                "parameters": m6_ck.get("parameters", 46161),
                "train_rows": 1133570,
                "best_epoch": m6_ck.get("best_epoch", 0),
                "history": m6_ck.get("history", []),
            },
            "B2_hgb_exec_v52": {"train_rows": int(len(train_hgb_ids)), "train_seconds": hgb_sec},
        },
        "calibration": cal_all,
        "pmf_evaluation": eval_store,
        "exec_oo_economics_h5": oo_exec_report,
        "paired_bootstrap": paired,
        "evidence_graph_ablation": ev_graph,
        "limit_projection_summary": {k: v for k, v in lim_diag.items() if k != "examples"},
        "elapsed_seconds": round(time.time() - t_all, 1),
    }
    (OUT / "v52_final_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))

    print("\n=== v5.2 FINAL TRACK A (Next-Open T+1 Executable Economics, h=5) ===", flush=True)
    for mname in ["M6_evolved_v52_r2", "B2_hgb_exec_v52", "Hybrid_v52_Final"]:
        for sp_name, *_ in splits:
            d = oo_exec_report[mname][sp_name]
            t50, t200 = d["top_50"], d["top_200"]
            print(
                f"  {mname:18s} {sp_name:9s} | OO_IC={d['oo_spearman_ic']:+.4f} Dec9-0={d['decile_9_minus_0']:+.5f}"
                f" | Top50 fill={t50['fill_rate']:.4f} exc={t50['mean_cohort_excess_ret']:+.5f} IR={t50['excess_ir_cohort']:+.3f} net10_ann={t50['net_by_cost_bps_per_side']['10']['annualized_net_excess']:+.4f}"
                f" | Top200 exc={t200['mean_cohort_excess_ret']:+.5f} IR={t200['excess_ir_cohort']:+.3f} net10_ann={t200['net_by_cost_bps_per_side']['10']['annualized_net_excess']:+.4f}",
                flush=True,
            )

    print("\n=== v5.2 FINAL TRACK B (PMF & Rolling Causal Calibration, h=5) ===", flush=True)
    for mname in ["M1_compact_mlp_full", "M6_evolved_v52_r2", "Hybrid_v52_Final"]:
        for sp_name, *_ in splits:
            h5 = eval_store[mname][sp_name]["5"]
            print(
                f"  {mname:19s} {sp_name:9s} | AUC={h5['calibrated']['auc']:.4f} DailyAUC={h5['calibrated']['daily_mean_auc']:.4f}"
                f" staticLL={h5['calibrated']['logloss']:.4f} rollingLL={h5['rolling_causal_calibrated']['logloss']:.4f} RPS={h5['rps']:.4f}",
                flush=True,
            )
    print("DONE ->", OUT / "v52_final_report.json", flush=True)


def mode_infer(args):
    torch.set_num_threads(args.threads)
    device = select_device(args.device)

    prep = DualPrep.load(OUT / "prep_v52_final.npz")
    cal_all = json.loads((OUT / "calibration_v52_final.json").read_text())
    with (OUT / "B2_hgb_exec_v52_bundle.pkl").open("rb") as f:
        hgb_models = pickle.load(f)["models"]

    m1 = CompactMLP(40, 64, n_path=7).to(device)
    m1.load_state_dict(torch.load(OUT / "M1_compact_mlp_full_checkpoint.pt", map_location="cpu", weights_only=False)["model"])
    m6 = EvolvedCausalNetV2(len(V52_SEQ_COLS), len(V52_CSZ_COLS) + len(V52_SNAP_EXTRA), 24, d=40).to(device)
    m6.load_state_dict(torch.load(OUT / "M6_evolved_v52_r2_checkpoint.pt", map_location="cpu", weights_only=False)["model"])

    years = range(2025, 2027) if args.fast_recent else range(2016, 2027)
    store = FastPanelStore(years=years)
    dt_str, di, ids = store.rows_for_date(args.date)
    if args.fast_recent and np.datetime64(dt_str) < np.datetime64("2025-02-15"):
        raise ValueError("--fast-recent requires target date >= 2025-02-15 so 20d Parquet lookbacks are populated.")
    si = ids[:, 1]

    p1 = predict_m1(m1, store, prep, ids, device)
    p6, _, oo6 = predict_m6(m6, store, prep, ids, device)
    hgb_oo = predict_b2_hgb(hgb_models, store, prep, ids)
    hyb_oo = compute_hybrid_oo_score(ids, oo6, hgb_oo)
    hyb_p = 0.5 * p1 + 0.5 * p6

    dn = hyb_p[:, :, :FLAT_CLASS].sum(-1)
    up = hyb_p[:, :, FLAT_CLASS + 1:].sum(-1)
    raw_logit = logit(np.clip(up / np.maximum(up + dn, 1e-7), 1e-7, 1.0 - 1e-7))
    p_st = apply_platt(raw_logit, cal_all["Hybrid_v52_Final"])
    p_rl = apply_causal_rolling_platt(raw_logit, ids[:, 0], cal_all["Hybrid_v52_Final"], store.causal_prior)

    sym = store.symbols_df.set_index("sid")
    j_h = H.index(args.horizon)
    df = pd.DataFrame({
        "date": dt_str,
        "sid": si,
        "symbol": sym.loc[si, "symbol"].to_numpy(),
        "name": sym.loc[si, "name"].to_numpy(),
        "board": sym.loc[si, "board"].to_numpy(),
        "close": store.arr["close"][si, di],
        "is_st": store.arr["is_st"][si, di],
        "lim_up_at_t": store.arr["lim_up"][si, di],
        "one_up_at_t": store.arr["one_up"][si, di],
        f"hybrid_oo_score_h{args.horizon}": hyb_oo[:, j_h],
        f"m6_oo_score_h{args.horizon}": oo6[:, j_h],
        f"hgb_oo_score_h{args.horizon}": hgb_oo[:, j_h],
        "p_up_h5_rolling": p_rl[:, 2],
        "p_up_h5_static": p_st[:, 2],
        "p_up_h20_rolling": p_rl[:, 3],
    })
    df["tradable_at_close"] = (df["lim_up_at_t"] < 0.5) & (df["one_up_at_t"] < 0.5)
    df = df.sort_values(f"hybrid_oo_score_h{args.horizon}", ascending=False).reset_index(drop=True)

    if args.out:
        out_p = Path(args.out)
        if out_p.suffix == ".parquet":
            df.to_parquet(out_p, index=False)
        else:
            df.to_csv(out_p, index=False)
        print(f"Saved {len(df)} ranked signals for {dt_str} -> {out_p}", flush=True)

    top_df = df[df["tradable_at_close"]].head(args.top_n)
    print(f"[Infer {dt_str}] n_stocks={len(df)}, top-{args.top_n} tradable head(5):")
    print(top_df[["sid", "symbol", "name", "board", f"hybrid_oo_score_h{args.horizon}", "p_up_h5_rolling"]].head(5).to_string(index=False))


def mode_train(args):
    """GPU/MPS/CPU-ready training entrypoint for M1_compact_mlp_full, M6_evolved_v52_r2, and B2_hgb_exec_v52."""
    torch.set_num_threads(args.threads)
    device = select_device(args.device)
    print(f"[Train Mode] device={device}, full_train={args.full_train}, stride={args.stride}, epochs={args.epochs}")
    store = FastPanelStore()
    g0 = gate0_future_perturbation_check(store)
    print("[Gate 0]", {k: v for k, v in g0.items() if k != "label_purge"})

    train_full_ids = store.multi_year_rows(range(2016, 2024), 0, store.split["train_end"], stride=1)
    m6_stride = 1 if args.full_train else args.stride
    train_m6_ids = store.multi_year_rows(range(2016, 2024), 0, store.split["train_end"], stride=m6_stride)
    train_hgb_ids = store.multi_year_rows(range(2016, 2024), 0, store.split["train_end"], stride=16)
    es_ids = store.rows(2024, store.split["es_start"], store.split["es_end"])
    es_groups = _precompute_date_groups(store.dates, es_ids)
    _, r_es = store.labels(es_ids)
    y_es_cls = pmf_class(r_es)

    prep = DualPrep().fit(store, train_full_ids)
    prep.save(OUT / "prep_v52_final.npz")
    cc_rk, oo_rk = store.precompute_train_ranks()

    # 1. B2_hgb_exec_v52
    hgb_models, hgb_sec = train_b2_hgb_exec(store, prep, oo_rk, train_hgb_ids)
    with (OUT / "B2_hgb_exec_v52_bundle.pkl").open("wb") as f:
        pickle.dump({"models": hgb_models, "train_rows": int(len(train_hgb_ids)), "train_seconds": hgb_sec}, f)

    # 2. M1_compact_mlp_full
    if not args.skip_m1:
        torch.manual_seed(20261217)
        m1 = CompactMLP(40, 64, n_path=7).to(device)
        opt = torch.optim.AdamW(m1.parameters(), lr=2e-3, weight_decay=1e-4)
        batch = args.batch_size
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.m1_epochs * ((len(train_full_ids) + batch - 1) // batch)))
        rng = np.random.default_rng(20261217)
        best_nll, best_ep, best_st, hist = math.inf, 0, copy.deepcopy(m1.state_dict()), []
        t0 = time.time()
        for ep in range(args.m1_epochs):
            m1.train()
            perm = rng.permutation(len(train_full_ids))
            ls = []
            for a in range(0, len(train_full_ids), batch):
                ii = train_full_ids[perm[a:a + batch]]
                _, rb = store.labels(ii)
                x, ctx = prep.transform_v51(*store.get_v51_batch(ii))
                logits = m1(torch.from_numpy(x).to(device), torch.from_numpy(ctx).to(device))
                loss = pmf_rps_loss(logits, torch.from_numpy(pmf_class(rb)).to(device))
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m1.parameters(), 3.0); opt.step(); sched.step()
                ls.append(float(loss.detach()))
            p_es = predict_m1(m1, store, prep, es_ids, device)
            es_nll = float(-np.mean([np.log(np.clip(p_es[y_es_cls[:, j] >= 0, j, y_es_cls[y_es_cls[:, j] >= 0, j]], 1e-7, 1.0)).mean() for j in range(len(H))]))
            hist.append({"epoch": ep, "train_loss": round(float(np.mean(ls)), 5), "es_pmf_nll": round(es_nll, 5), "sec": round(time.time() - t0, 1)})
            if es_nll < best_nll:
                best_nll, best_ep, best_st = es_nll, ep, copy.deepcopy(m1.state_dict())
        m1.load_state_dict(best_st)
        torch.save({"model": m1.state_dict(), "meta": {"parameters": sum(p.numel() for p in m1.parameters()), "train_rows": int(len(train_full_ids)), "best_epoch": best_ep, "history": hist}}, OUT / "M1_compact_mlp_full_checkpoint.pt")

    # 3. M6_evolved_v52_r2
    torch.manual_seed(20261217)
    m6 = EvolvedCausalNetV2(len(V52_SEQ_COLS), len(V52_CSZ_COLS) + len(V52_SNAP_EXTRA), 24, d=40).to(device)
    opt = torch.optim.AdamW(m6.parameters(), lr=1.5e-3, weight_decay=5e-4)
    batch = args.batch_size
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * ((len(train_m6_ids) + batch - 1) // batch)))
    rng = np.random.default_rng(20261217)
    best_sc, best_ep, best_st, hist = -math.inf, 0, copy.deepcopy(m6.state_dict()), []
    t0 = time.time()
    es_oo_ret = np.where((es_ids[:, 0] + 6) < store.n_d, store.open_adj[es_ids[:, 1], np.minimum(es_ids[:, 0] + 6, store.n_d - 1)] / store.open_adj[es_ids[:, 1], np.minimum(es_ids[:, 0] + 1, store.n_d - 1)] - 1.0, np.nan)
    for ep in range(args.epochs):
        m6.train()
        perm = rng.permutation(len(train_m6_ids))
        ls = []
        for a in range(0, len(train_m6_ids), batch):
            ii = train_m6_ids[perm[a:a + batch]]
            _, rb = store.labels(ii)
            x, sp, ctx = prep.transform_v52(*store.get_v52_batch(ii))
            lg, cc_h, oo_h = m6(torch.from_numpy(x).to(device), torch.from_numpy(sp).to(device), torch.from_numpy(ctx).to(device))
            l_pmf = pmf_rps_loss(lg, torch.from_numpy(pmf_class(rb)).to(device))
            cc_t, oo_t = cc_rk[ii[:, 1], ii[:, 0]], oo_rk[ii[:, 1], ii[:, 0]]
            m_c = torch.from_numpy(np.isfinite(cc_t).astype(np.float32)).to(device)
            t_c = torch.from_numpy(np.nan_to_num(cc_t, nan=0.0)).to(device)
            l_cc = (nn.functional.smooth_l1_loss(cc_h, t_c, reduction="none") * m_c).sum() / m_c.sum().clamp(min=1.0)
            m_o = torch.from_numpy(np.isfinite(oo_t).astype(np.float32)).to(device)
            t_o = torch.from_numpy(np.nan_to_num(oo_t, nan=0.0)).to(device)
            l_oo = (nn.functional.smooth_l1_loss(oo_h, t_o, reduction="none") * m_o).sum() / m_o.sum().clamp(min=1.0)
            loss = l_pmf + 0.5 * l_cc + 0.5 * l_oo
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m6.parameters(), 3.0); opt.step(); sched.step()
            ls.append(float(loss.detach()))
        p_es, cc_es, oo_es = predict_m6(m6, store, prep, es_ids, device)
        es_nll = float(-np.mean([np.log(np.clip(p_es[y_es_cls[:, j] >= 0, j, y_es_cls[y_es_cls[:, j] >= 0, j]], 1e-7, 1.0)).mean() for j in range(len(H))]))
        ic_cc = float(fast_daily_ic(es_groups, cc_es[:, 2], r_es[:, 2])[0]["mean_ic"] or 0.0)
        ic_oo = float(fast_daily_ic(es_groups, oo_es[:, 2], es_oo_ret)[0]["mean_ic"] or 0.0)
        comp = ic_cc + ic_oo - 0.1 * es_nll
        hist.append({"epoch": ep, "train_loss": round(float(np.mean(ls)), 5), "es_pmf_nll": round(es_nll, 5), "es_cc_ic5": round(ic_cc, 4), "es_oo_ic5": round(ic_oo, 4), "sec": round(time.time() - t0, 1)})
        if comp > best_sc:
            best_sc, best_ep, best_st = comp, ep, copy.deepcopy(m6.state_dict())
    m6.load_state_dict(best_st)
    torch.save({"model": m6.state_dict(), "history": hist, "parameters": sum(p.numel() for p in m6.parameters()), "best_epoch": best_ep}, OUT / "M6_evolved_v52_r2_checkpoint.pt")
    args.refit_prep = False
    args.refit_hgb = False
    mode_assemble(args)


def main():
    ap = argparse.ArgumentParser(description="v5.2 Final Dual-Track Equity Forecaster")
    ap.add_argument("--mode", choices=["assemble", "infer", "train"], default="assemble")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--refit-prep", action="store_true")
    ap.add_argument("--refit-hgb", action="store_true")
    # Infer args
    ap.add_argument("--date", default=None, help="Target origin YYYY-MM-DD (default: latest calendar day)")
    ap.add_argument("--horizon", type=int, default=5, choices=H)
    ap.add_argument("--top-n", type=int, default=50)
    ap.add_argument("--out", default=None, help="Optional CSV/Parquet path for ranked predictions")
    ap.add_argument("--fast-recent", action="store_true", help="Load only 2025-2026 Parquets during fast inference")
    # Train args
    ap.add_argument("--full-train", action="store_true", help="Use stride=1 full 6.73M rows for M6 training")
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--m1-epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16384)
    ap.add_argument("--skip-m1", action="store_true")
    args = ap.parse_args()

    if args.mode == "assemble":
        mode_assemble(args)
    elif args.mode == "infer":
        mode_infer(args)
    else:
        mode_train(args)


if __name__ == "__main__":
    main()
