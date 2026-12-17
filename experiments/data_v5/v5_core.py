#!/usr/bin/env python3
"""Core data definitions, PMF/RPS losses, causal calibration, metrics, and final v5.2 models."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/processed/full_a_share_complete_v1"
CACHE = BASE / "_cache"
ANN = CACHE
V4 = BASE
TF = BASE / "timeframes"
OUT = ROOT / "experiments/full_training_v52"

H = [1, 2, 5, 20]
PATH_COLS = ["ret_1", "overnight", "intraday", "range", "close_loc", "vol_ratio20", "amt_ratio20"]
STATIC_COLS = ["hist_days", "resumption_day", "board_chinext", "board_szmain", "board_star", "st_known"]
ENV_COLS = ["mkt_ret_1", "mkt_ret_5", "mkt_vol_20", "cs_up_frac", "cs_limitup_frac", "cs_limitdn_frac"]
REGIME_COLS = ["volatility_20", "ma20_ratio", "pos20", "pos60", "one_up", "one_dn"]
TF_COLS = [
    "ret_1", "ret_4", "ma20_ratio", "boll_pctb", "boll_width",
    "atr_pct", "volatility20", "pos60", "vol_ratio20", "turnover_ratio20",
]

# Stock-only v5.2 Final channel definitions (ENV_COLS removed after Round-1 EvidenceGraph refutation)
V52_SEQ_COLS = [
    "actual",
    "ret_1", "overnight", "intraday", "range", "close_loc",
    "upper_shadow", "lower_shadow", "vol_ratio20", "amt_ratio20",
    "log1p_turnover", "ma5_ratio",
    "volatility_20", "ma20_ratio", "pos20", "pos60",
    "atr14_norm", "rally_from_low20", "dd_from_high20",
]  # 19 stock-only time-varying sequence channels

V52_CSZ_COLS = [
    "ret_1", "ret_5", "ret_20", "range", "volatility_20", "atr14_norm",
    "log1p_turnover", "vol_ratio20", "amt_ratio20", "upper_shadow", "lower_shadow",
    "rally_from_low20", "dd_from_high20", "vol_z60_ex",
]  # 14 within-day cross-sectional z-scored stock channels

V52_SNAP_EXTRA = [
    "vol_z60_ex", "limit_up_count_20", "one_up", "one_dn",
    "log1p_hist_days", "resumption_day",
    "board_chinext", "board_szmain", "board_star", "st_known", "is_st_known",
    "pos60_valid", "atr14_valid", "vol_z60_valid", "ratio20_valid",
]  # + 14 CSZ = 29 stock-only snapshot channels

N_CLASS = 16
FLAT_CLASS = 7
BOUNDS = np.array([-np.inf, -0.2, -0.1, -0.05, -0.025, -0.015, -0.005, 0, 0.005, 0.015, 0.025, 0.05, 0.1, 0.2, 0.5], float)


def select_device(requested: str = "auto") -> torch.device:
    """Resolve PyTorch compute device across CUDA (auto/explicit), MPS (explicit), and CPU."""
    req = requested.lower()
    if req == "auto":
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    return torch.device(req)


def n_stocks_days() -> tuple[int, int]:
    return 5475, int(len(np.load(CACHE / "dates.npy")))


def mem(name: str, dtype=np.float32, cache: Path | None = None) -> np.memmap:
    n, d = n_stocks_days()
    return np.memmap((cache or CACHE) / f"{name}.npy", dtype=dtype, mode="r", shape=(n, d))


def named_array(name: str):
    """Read headered .npy arrays or headerless raw memmaps consistently."""
    p = CACHE / f"{name}.npy"
    if p.exists():
        with p.open("rb") as f:
            magic = f.read(6)
        if magic == b"\x93NUMPY":
            return np.load(p, mmap_mode="r", allow_pickle=False)
        if name == "st_known_v4":
            return mem(name, dtype=np.int8)
        return mem(name)
    return mem(name)


def build_matrices():
    """Return calendar dates, purged split boundaries, and price memmaps."""
    dates = np.load(CACHE / "dates.npy").astype("datetime64[D]")
    vi = int(np.searchsorted(dates, np.datetime64("2024-01-02")))
    ti = int(np.searchsorted(dates, np.datetime64("2025-01-02")))
    nc = max(0, (ti - vi - 40) // 3)
    css, gss = vi + nc + 20, vi + 2 * nc + 40
    split = {
        "train_end": vi - 20,
        "es_start": vi,
        "es_end": css - 20,
        "cal_start": css,
        "cal_end": gss - 20,
        "gate_start": gss,
        "gate_end": ti - 20,
        "test_start": ti,
    }
    fc = mem("fwd_close")
    cl = mem("close")
    op = mem("open")
    return dates, split, None, None, fc, cl, op


def label_audit(dates: np.ndarray, split: dict) -> dict:
    """Validate 20-day purged split separation on calendar grid."""
    checks = {}
    parts = [
        ("train", 0, split["train_end"], split["es_start"]),
        ("es", split["es_start"], split["es_end"], split["cal_start"]),
        ("cal", split["cal_start"], split["cal_end"], split["gate_start"]),
        ("gate", split["gate_start"], split["gate_end"], split["test_start"]),
    ]
    for h in H:
        for nm, _, b, nxt in parts:
            assert b - 1 + h <= nxt, (nm, h, b - 1 + h, nxt)
            checks[f"{nm}_h{h}"] = {"max_label_grid": int(b - 1 + h), "next_start": int(nxt)}
    return {"status": "passed", "purge_days": 20, "checks": checks}


def pmf_class(ret) -> np.ndarray:
    """16 exhaustive bins: negative 0..6, exact-flat 7, positive 8..15, NaN -> -1."""
    r = np.asarray(ret, dtype=np.float64)
    flat = np.isfinite(r) & (r == 0.0)
    out = np.zeros(r.shape, dtype=np.int64)
    neg = r < 0
    pos = r > 0
    out[neg] = np.searchsorted(BOUNDS[1:7], r[neg], side="right")
    out[pos] = 8 + np.searchsorted(BOUNDS[8:], r[pos], side="right")
    out[flat] = FLAT_CLASS
    out[~np.isfinite(r)] = -1
    return out


def probs_to_pmf(logits: torch.Tensor) -> torch.Tensor:
    p = torch.softmax(logits, dim=-1)
    return torch.cat(
        [p[..., :FLAT_CLASS].sum(-1, keepdim=True), p[..., FLAT_CLASS:FLAT_CLASS + 1], p[..., FLAT_CLASS + 1:].sum(-1, keepdim=True)],
        dim=-1,
    )


def probs_to_pmf_from_probs(p) -> torch.Tensor:
    p_arr = torch.as_tensor(p)
    return torch.cat(
        [p_arr[..., :FLAT_CLASS].sum(-1, keepdim=True), p_arr[..., FLAT_CLASS:FLAT_CLASS + 1], p_arr[..., FLAT_CLASS + 1:].sum(-1, keepdim=True)],
        dim=-1,
    )


def pmf_rps_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """16-class NLL + 0.1 * Ranked Probability Score regularized loss masked for y >= 0."""
    B = len(targets)
    ce = nn.functional.cross_entropy(
        logits.reshape(-1, N_CLASS), targets.clamp(min=0).reshape(-1), reduction="none",
    ).reshape(B, len(H))
    mask = targets >= 0
    p = torch.softmax(logits, dim=-1)
    cdf = p.cumsum(-1)[..., :-1]
    oh = nn.functional.one_hot(targets.clamp(min=0), N_CLASS).float()
    ocdf = oh.cumsum(-1)[..., :-1]
    rps = ((cdf - ocdf) ** 2).mean(-1)
    return ((ce + 0.1 * rps) * mask).sum() / mask.sum().clamp(min=1)


def ll_brier_auc(y, p) -> dict:
    ok = (np.asarray(y) >= 0) & np.isfinite(p)
    y_ok = np.asarray(y)[ok].astype(float)
    p_ok = np.clip(np.asarray(p)[ok], 1e-7, 1.0 - 1e-7)
    if len(y_ok) == 0:
        return {"n": 0}
    return {
        "n": int(len(y_ok)),
        "logloss": float(np.mean(-y_ok * np.log(p_ok) - (1.0 - y_ok) * np.log(1.0 - p_ok))),
        "brier": float(np.mean((y_ok - p_ok) ** 2)),
        "auc": float(roc_auc_score(y_ok, p_ok)) if len(np.unique(y_ok)) == 2 else None,
        "pred_mean": float(p_ok.mean()),
        "positive_rate": float(y_ok.mean()),
    }


def daily_ic(date, score, ret, min_n: int = 30) -> dict:
    d = pd.DataFrame({"date": date, "s": score, "r": ret}).dropna()
    ans, ns = [], []
    for _, g in d.groupby("date", sort=True):
        if len(g) < min_n or g["s"].nunique() < 2 or g["r"].nunique() < 2:
            continue
        ans.append(float(np.corrcoef(rankdata(g["s"]), rankdata(g["r"]))[0, 1]))
        ns.append(len(g))
    return {
        "mean_ic": float(np.mean(ans)) if ans else None,
        "median_ic": float(np.median(ans)) if ans else None,
        "fraction_positive": float(np.mean(np.asarray(ans) > 0)) if ans else None,
        "n_dates": int(len(ans)),
        "mean_cross_section": float(np.mean(ns)) if ns else 0,
    }


def fit_platt(logits: np.ndarray, Y: np.ndarray, seed: int = 20261217, allow_negative: bool = False) -> dict:
    """Fit Platt scaling on cal split with positive-slope guard + calibration base-rate tracking."""
    cal = {}
    for j, h in enumerate(H):
        ok = (Y[:, j] >= 0) & np.isfinite(logits[:, j])
        z = logits[ok, j].astype(np.float64)
        y_ok = Y[ok, j].astype(np.int64)
        if len(y_ok) == 0 or len(np.unique(y_ok)) < 2:
            cal[str(h)] = {"coef": 1.0, "intercept": 0.0, "cal_pos_rate": 0.5}
            continue
        lr = LogisticRegression(C=1e6, max_iter=1000, random_state=seed).fit(z[:, None], y_ok)
        coef = float(lr.coef_[0, 0])
        intercept = float(lr.intercept_[0])
        pos_rate = float(np.clip(y_ok.mean(), 1e-4, 1.0 - 1e-4))
        if (not allow_negative) and coef <= 0.0:
            coef = 1.0
            intercept = float(logit(pos_rate) - np.mean(z))
        cal[str(h)] = {"coef": coef, "intercept": intercept, "cal_pos_rate": pos_rate}
    return cal


def _cal_tuple(entry) -> tuple[float, float, float]:
    if isinstance(entry, dict):
        return float(entry["coef"]), float(entry["intercept"]), float(entry.get("cal_pos_rate", 0.5))
    return float(entry[0]), float(entry[1]), 0.5


def apply_platt(logits: np.ndarray, cal: dict) -> np.ndarray:
    cols = []
    for j, h in enumerate(H):
        a, b, _ = _cal_tuple(cal[str(h)])
        cols.append(a * logits[:, j] + b)
    return expit(np.column_stack(cols)).astype(np.float32)


def compute_causal_rolling_prior(fwd_close: np.ndarray, min_window: int = 20, window: int = 60, prior_weight: float = 0.25) -> np.ndarray:
    """Strictly causal market up-rate base matrix (n_d, 4).
    At origin day d, horizon h uses ONLY settled days d' in [d - window - h, d - h],
    so fwd_close[:, d' + h] is already realized on or before close of day d.
    """
    n_s, n_d = fwd_close.shape
    daily_up = np.full((n_d, len(H)), np.nan, dtype=np.float64)
    for j, h in enumerate(H):
        with np.errstate(divide="ignore", invalid="ignore"):
            r = fwd_close[:, h:] / fwd_close[:, :-h] - 1.0
        ok = np.isfinite(r)
        cnt = ok.sum(axis=0).astype(np.float64)
        up = (ok & (r > 0.0)).sum(axis=0).astype(np.float64)
        daily_up[:n_d - h, j] = np.where(cnt >= 30, up / np.maximum(cnt, 1.0), np.nan)

    causal_pi = np.full((n_d, len(H)), np.nan, dtype=np.float64)
    for j, h in enumerate(H):
        for d in range(n_d):
            end_d = d - h  # last origin day whose horizon-h outcome settled by day d close
            if end_d < 0:
                continue
            start_d = max(0, end_d - window + 1)
            seg = daily_up[start_d:end_d + 1, j]
            seg = seg[np.isfinite(seg)]
            if len(seg) >= min_window:
                raw_pi = float(np.clip(np.mean(seg), 0.15, 0.85))
                causal_pi[d, j] = (1.0 - prior_weight) * raw_pi + prior_weight * 0.5
    return causal_pi


def apply_causal_rolling_platt(
    logits: np.ndarray, di_arr: np.ndarray, cal: dict, causal_pi: np.ndarray, max_shift: float = 1.25,
) -> np.ndarray:
    """Apply static Platt slope + strictly causal Saerens prior-shift intercept adjustment."""
    out = np.empty_like(logits, dtype=np.float32)
    for j, h in enumerate(H):
        a, b, cal_pi = _cal_tuple(cal[str(h)])
        base_logit = float(logit(np.clip(cal_pi, 1e-4, 1.0 - 1e-4)))
        pi_t = causal_pi[di_arr, j]
        ok = np.isfinite(pi_t)
        shift = np.zeros(len(di_arr), dtype=np.float64)
        shift[ok] = np.clip(logit(np.clip(pi_t[ok], 0.10, 0.90)) - base_logit, -max_shift, max_shift)
        out[:, j] = expit(a * logits[:, j] + b + shift).astype(np.float32)
    return out


def paired_block_ci(diff_date, block: int = 20, draws: int = 2000, seed: int = 20261217) -> dict:
    a = np.asarray(diff_date, dtype=np.float64)
    n = len(a)
    if n < block:
        return {"n_dates": int(n), "mean": float(a.mean()) if n else None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    starts = np.arange(n - block + 1)
    out = np.empty(draws, dtype=np.float64)
    nb = (n + block - 1) // block
    for b in range(draws):
        ii = rng.choice(starts, nb, replace=True)
        out[b] = np.concatenate([a[s:s + block] for s in ii])[:n].mean()
    return {
        "n_dates": int(n),
        "block_days": int(block),
        "draws": int(draws),
        "mean": float(a.mean()),
        "ci95": [float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))],
        "constructed_with_equal_length_moving_blocks": True,
    }


def limit_rate(board, target_date, is_st=None, st_known=0) -> float:
    """Exchange daily price limit rule proxy (ChiNext/STAR 20% from 2020-08-24; Mainboard ST 10% from 2026-07-06)."""
    if int(board) in (2, 3):
        return 0.10 if int(board) == 2 and np.datetime64(target_date) < np.datetime64("2020-08-24") else 0.20
    if is_st is not None and int(st_known) == 1 and float(is_st) > 0.5 and np.datetime64(target_date) < np.datetime64("2026-07-06"):
        return 0.05
    return 0.10


def project_pmf_limits(pmf: np.ndarray, lo: float, hi: float) -> dict:
    """Reassign 16-class PMF mass within conservative exchange limit proxy [lo, hi]."""
    p = np.asarray(pmf, dtype=float).copy()
    edges = np.r_[BOUNDS[:8], 0.0, BOUNDS[8:], np.inf]
    outside = (edges[1:] <= lo) | (edges[:-1] > hi)
    exception = float(p[outside].sum())
    mass = p.copy()
    mass[outside] = 0.0
    if mass.sum() <= 0:
        return {"status": "unsupported"}
    mass /= mass.sum()
    return {
        "status": "proxy_truncated_renormalized",
        "interior_pmf": mass.tolist(),
        "mass_outside_proxy_interval": exception,
        "pmf_sum": float(mass.sum()),
        "boundary_atoms": None,
        "note": "Coarse bins cannot identify tick-level limit atoms; bounded PMF diagnostic only.",
    }


class DistributionModel(nn.Module):
    def direction_logits(self, p: torch.Tensor) -> torch.Tensor:
        return torch.logit(p.clamp(1e-6, 1.0 - 1e-6))


class CompactMLP(DistributionModel):
    """Calibrated full-panel summary MLP (`M1_compact_mlp_full`, 6,816 params)."""

    def __init__(self, d_in: int = 40, hidden: int = 64, n_path: int = 7):
        super().__init__()
        self.n_path = n_path
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, len(H) * N_CLASS),
        )

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None = None) -> torch.Tensor:
        raw = x[:, :, 1:1 + self.n_path]
        mask = (x[:, :, 0:1] > 0).float()
        observed = mask * torch.isfinite(raw).float()
        count = observed.sum(1).clamp(min=1)
        mean = (torch.nan_to_num(raw) * observed).sum(1) / count
        var = (((torch.nan_to_num(raw) - mean[:, None, :]) * observed) ** 2).sum(1) / count
        z = torch.cat(
            [mean, var.sqrt(), torch.nan_to_num(raw[:, -1, :]), torch.nan_to_num(x[:, -1, 1 + self.n_path:]), mask.mean(1)],
            dim=1,
        )
        return self.net(z).reshape(-1, len(H), N_CLASS)


class CausalResBlock(nn.Module):
    def __init__(self, d: int, dilation: int, dropout: float = 0.15):
        super().__init__()
        self.pad = (3 - 1) * dilation
        self.conv = nn.Conv1d(d, d, 3, padding=0, dilation=dilation)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(nn.functional.pad(x, (self.pad, 0)))
        y = self.norm(y.transpose(1, 2)).transpose(1, 2)
        return x + self.drop(torch.nn.functional.silu(y))


class EvolvedCausalNetV2(DistributionModel):
    """v5.2 Final Stock-Only Multi-Scale Causal TCN + 3-Head (PMF / CC-Rank / Exec-OO-Rank)."""

    def __init__(self, d_seq: int = 19, d_snap: int = 29, d_ctx: int = 24, d: int = 40):
        super().__init__()
        self.proj = nn.Conv1d(d_seq, d, 1)
        self.blocks = nn.ModuleList([CausalResBlock(d, dil, dropout=0.15) for dil in [1, 2, 4]])
        self.snap_net = nn.Sequential(
            nn.Linear(d_snap, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(0.20),
        )
        self.ctx_net = nn.Sequential(nn.Linear(d_ctx, d), nn.SiLU(), nn.Linear(d, d))
        self.ctx_gate = nn.Parameter(torch.tensor(-2.0))
        d_fuse = 4 * d + d
        self.fuse = nn.Sequential(
            nn.LayerNorm(d_fuse), nn.Linear(d_fuse, 96), nn.SiLU(), nn.Dropout(0.20),
        )
        self.head_pmf = nn.Linear(96, len(H) * N_CLASS)
        self.head_cc_rank = nn.Linear(96, len(H))
        self.head_oo_rank = nn.Linear(96, len(H))

    def forward(self, x_seq: torch.Tensor, x_snap: torch.Tensor, ctx: torch.Tensor):
        mask = (x_seq[:, :, 0:1] > 0).float()
        z = self.proj(x_seq.transpose(1, 2))
        for b in self.blocks:
            z = b(z)
        zt = z.transpose(1, 2)
        h_last = zt[:, -1, :]
        cnt = mask.sum(dim=1).clamp(min=1.0)
        h_mean = (zt * mask).sum(dim=1) / cnt
        h_var = (((zt - h_mean[:, None, :]) * mask) ** 2).sum(dim=1) / cnt
        h_std = (h_var + 1e-6).sqrt()
        m_rec, m_pri = mask[:, -5:, :], mask[:, :-5, :]
        h_rec = (zt[:, -5:, :] * m_rec).sum(dim=1) / m_rec.sum(dim=1).clamp(min=1.0)
        h_pri = (zt[:, :-5, :] * m_pri).sum(dim=1) / m_pri.sum(dim=1).clamp(min=1.0)
        h_delta = h_rec - h_pri

        s = self.snap_net(x_snap) + torch.sigmoid(self.ctx_gate) * self.ctx_net(ctx)
        rep = self.fuse(torch.cat([h_last, h_mean, h_std, h_delta, s], dim=1))
        return (
            self.head_pmf(rep).reshape(-1, len(H), N_CLASS),
            self.head_cc_rank(rep),
            self.head_oo_rank(rep),
        )
