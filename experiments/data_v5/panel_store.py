#!/usr/bin/env python3
"""Zero-leakage panel store, train-only normalization bundle, T+1 simulator, and evaluation helpers."""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata

from v5_core import (
    BASE, CACHE, TF, H, PATH_COLS, STATIC_COLS, ENV_COLS, REGIME_COLS, TF_COLS,
    V52_SEQ_COLS, V52_CSZ_COLS, V52_SNAP_EXTRA, N_CLASS, FLAT_CLASS,
    build_matrices, named_array, pmf_class, ll_brier_auc, fit_platt, apply_platt,
    apply_causal_rolling_platt, compute_causal_rolling_prior,
)


def _cs_zscore(mat: np.ndarray, valid_mask: np.ndarray, clip: float = 4.0) -> np.ndarray:
    """Strictly within-day cross-sectional standardization (zero future leakage)."""
    x = np.where(valid_mask & np.isfinite(mat), mat, np.nan)
    cnt = np.sum(np.isfinite(x), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu = np.nanmean(x, axis=0)
        sd = np.nanstd(x, axis=0)
    mu = np.where(cnt > 10, mu, 0.0).astype(np.float32)
    sd = np.where((cnt > 10) & (sd > 1e-6), sd, 1.0).astype(np.float32)
    z = (x - mu[None, :]) / sd[None, :]
    return np.where(np.isfinite(z), np.clip(z, -clip, clip), 0.0).astype(np.float32)


def cross_sectional_rank_z(di_arr: np.ndarray, scores: np.ndarray, clip: float = 4.0) -> np.ndarray:
    """Convert raw scores into within-date standardized normal ranks in [-clip, clip] cleanly without lookahead."""
    out = np.full(scores.shape, np.nan, dtype=np.float32)
    groups = _precompute_date_groups_only(di_arr)
    for idx in groups:
        s = scores[idx]
        ok = np.isfinite(s)
        if ok.sum() < 10 or s[ok].min() == s[ok].max():
            out[idx[ok]] = 0.0
            continue
        rk = (rankdata(s[ok]) - 1.0) / (ok.sum() - 1.0)
        mu = 0.5
        sd = np.sqrt(1.0 / 12.0)
        z = (rk - mu) / max(sd, 1e-6)
        out[idx[ok]] = np.clip(z, -clip, clip).astype(np.float32)
    return out


def _precompute_date_groups_only(di_arr: np.ndarray) -> list[np.ndarray]:
    order = np.argsort(di_arr, kind="mergesort")
    d_sorted = di_arr[order]
    splits = np.flatnonzero(d_sorted[1:] != d_sorted[:-1]) + 1
    bounds = np.r_[0, splits, len(d_sorted)]
    return [order[bounds[k]:bounds[k + 1]] for k in range(len(bounds) - 1)]


class FastPanelStore:
    """In-memory zero-leakage panel store over patched v4 Parquet & resynced _cache."""

    def __init__(self, years=range(2016, 2027), load_causal_prior: bool = True):
        t0 = time.time()
        self.dates, self.split, _, _, _, _, _ = build_matrices()
        self.n_s, self.n_d = 5475, len(self.dates)
        sym = pd.read_csv(BASE / "symbols.csv")
        board_map = {"szse_main": 1, "chinext": 2, "star": 3}
        self.symbols_df = sym
        self.board = sym["board"].map(board_map).fillna(0).to_numpy(np.int8)
        self.board_chinext = (sym["board"].to_numpy() == "chinext").astype(np.float32)
        self.board_szmain = (sym["board"].to_numpy() == "szse_main").astype(np.float32)
        self.board_star = (sym["board"].to_numpy() == "star").astype(np.float32)

        cache_names = [
            "close", "fwd_close", "open", "ret_1", "ret_5", "ret_20",
            "overnight", "intraday", "range", "close_loc", "upper_shadow", "lower_shadow",
            "vol_ratio20", "amt_ratio20", "volatility_20", "ma5_ratio", "ma20_ratio",
            "turnover", "pos20", "pos60", "hist_days", "resumption_day", "st_known_v4",
            "lim_up", "lim_dn", "one_up", "one_dn", "limit_up_count_20",
        ]
        self.arr = {nm: np.array(named_array(nm)) for nm in cache_names}
        self.arr["lim_up"] = self.arr["lim_up"].astype(np.float32)
        self.arr["lim_dn"] = self.arr["lim_dn"].astype(np.float32)
        self.arr["one_up"] = self.arr["one_up"].astype(np.float32)
        self.arr["one_dn"] = self.arr["one_dn"].astype(np.float32)
        self.arr["limit_up_count_20"] = self.arr["limit_up_count_20"].astype(np.float32)
        self.arr["log1p_turnover"] = np.log1p(np.maximum(self.arr["turnover"], 0.0)).astype(np.float32)
        self.arr["log1p_hist_days"] = np.log1p(np.maximum(self.arr["hist_days"], 0.0)).astype(np.float32)

        # Parquet-only v4 features not materialized in _cache/*.npy
        pq_cols = ["atr14_norm", "rally_from_low20", "dd_from_high20", "vol_z60_ex", "is_st"]
        for c in pq_cols:
            self.arr[c] = np.full((self.n_s, self.n_d), np.nan, dtype=np.float32)
        for yr in years:
            df = pd.read_parquet(BASE / f"year={yr}/data.parquet", columns=["sid", "date"] + pq_cols)
            di = np.searchsorted(self.dates, df["date"].to_numpy("datetime64[D]"))
            si = df["sid"].to_numpy()
            for c in pq_cols:
                self.arr[c][si, di] = df[c].to_numpy(dtype=np.float32)

        self.valid_obs = np.isfinite(self.arr["close"])
        self.arr["st_known"] = self.arr["st_known_v4"].astype(np.float32)
        self.arr["is_st_known"] = ((self.arr["is_st"] == 1.0) & (self.arr["st_known"] == 1.0)).astype(np.float32)
        self.arr["pos60_valid"] = (self.valid_obs & np.isfinite(self.arr["pos60"])).astype(np.float32)
        self.arr["atr14_valid"] = (self.valid_obs & np.isfinite(self.arr["atr14_norm"])).astype(np.float32)
        self.arr["vol_z60_valid"] = (self.valid_obs & np.isfinite(self.arr["vol_z60_ex"])).astype(np.float32)
        self.arr["ratio20_valid"] = (self.valid_obs & np.isfinite(self.arr["vol_ratio20"])).astype(np.float32)

        self._build_env_and_cs()
        self._build_fast_context()

        with np.errstate(divide="ignore", invalid="ignore"):
            adj = self.arr["fwd_close"] / self.arr["close"]
            self.open_adj = np.where(np.isfinite(adj) & np.isfinite(self.arr["open"]), self.arr["open"] * adj, np.nan).astype(np.float32)

        self.causal_prior = compute_causal_rolling_prior(self.arr["fwd_close"]) if load_causal_prior else None
        print(f"[FastPanelStore] Loaded in {time.time() - t0:.2f}s", flush=True)

    def _build_env_and_cs(self):
        r1 = self.arr["ret_1"]
        r5 = self.arr["ret_5"]
        v20 = self.arr["volatility_20"]
        lu = np.where(np.isfinite(self.arr["lim_up"]), self.arr["lim_up"], 0.0)
        ld = np.where(np.isfinite(self.arr["lim_dn"]), self.arr["lim_dn"], 0.0)
        cnt1 = np.maximum(np.isfinite(r1).sum(axis=0), 1).astype(np.float32)
        cnt5 = np.maximum(np.isfinite(r5).sum(axis=0), 1).astype(np.float32)
        cntv = np.maximum(np.isfinite(v20).sum(axis=0), 1).astype(np.float32)
        self.env = {
            "mkt_ret_1": (np.where(np.isfinite(r1), r1, 0.0).sum(axis=0) / cnt1).astype(np.float32),
            "mkt_ret_5": (np.where(np.isfinite(r5), r5, 0.0).sum(axis=0) / cnt5).astype(np.float32),
            "mkt_vol_20": (np.where(np.isfinite(v20), v20, 0.0).sum(axis=0) / cntv).astype(np.float32),
            "cs_up_frac": ((np.where(np.isfinite(r1), r1, 0.0) > 0).sum(axis=0) / cnt1).astype(np.float32),
            "cs_limitup_frac": (lu.sum(axis=0) / cnt1).astype(np.float32),
            "cs_limitdn_frac": (ld.sum(axis=0) / cnt1).astype(np.float32),
        }
        self.csz = {c: _cs_zscore(self.arr[c], self.valid_obs) for c in V52_CSZ_COLS}

    def _build_fast_context(self):
        cal = pd.Series(pd.to_datetime(self.dates))
        periods = {
            "weekly": cal.dt.to_period("W-SUN").astype(str).to_numpy(),
            "monthly": cal.dt.to_period("M").astype(str).to_numpy(),
        }
        cols = TF_COLS + ["n_days"]
        self.ctx_tensors, self.ctx_idx, self.ctx_source_ends = {}, {}, {}
        for f in ["weekly", "monthly"]:
            t = pd.read_parquet(TF / f"{f}.parquet", columns=["sid", "period_end"] + cols)
            ends = np.sort(t["period_end"].unique()).astype("datetime64[D]")
            end_map = {str(d): i for i, d in enumerate(ends)}
            pid = t["period_end"].astype(str).map(end_map).to_numpy(np.int32)
            mat = np.full((self.n_s, len(ends), len(cols)), np.nan, dtype=np.float32)
            vals = t[cols].to_numpy(np.float32)
            vals[:, -1] /= 5.0
            mat[t["sid"].to_numpy(np.int32), pid] = vals
            pids = np.unique(periods[f])
            cur = np.searchsorted(pids, periods[f]) - 1
            valid = cur >= 0
            src_ends = ends[np.maximum(cur, 0)]
            assert np.all(src_ends[valid] < self.dates[valid]), f"{f} context leaked!"
            self.ctx_tensors[f] = mat
            self.ctx_idx[f] = cur.astype(np.int32)
            self.ctx_source_ends[f] = src_ends

    def rows(self, year: int, lo: int, hi: int, stride: int = 1) -> np.ndarray:
        d = np.flatnonzero(
            (self.dates >= np.datetime64(f"{year}-01-01"))
            & (self.dates < np.datetime64(f"{year+1}-01-01"))
        )
        d = d[(d >= lo) & (d < hi)][::stride]
        if len(d) == 0:
            return np.empty((0, 2), dtype=np.int32)
        si, di_local = np.nonzero(self.valid_obs[:, d])
        return np.column_stack([d[di_local], si]).astype(np.int32)

    def rows_for_date(self, target_date: str | None = None) -> tuple[str, int, np.ndarray]:
        if target_date is None:
            di = self.n_d - 1
        else:
            dt64 = np.datetime64(target_date)
            matches = np.flatnonzero(self.dates == dt64)
            if len(matches) == 0:
                raise ValueError(f"Date {target_date} not in trading calendar ({self.dates[0]}..{self.dates[-1]})")
            di = int(matches[0])
        si = np.flatnonzero(self.valid_obs[:, di])
        ids = np.column_stack([np.full(len(si), di, dtype=np.int32), si]).astype(np.int32)
        return str(self.dates[di]), di, ids

    def multi_year_rows(self, years, lo: int, hi: int, stride: int = 1) -> np.ndarray:
        parts = [self.rows(y, lo, hi, stride=stride) for y in years]
        return np.concatenate(parts, axis=0) if parts else np.empty((0, 2), dtype=np.int32)

    def labels(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        di, si = ids[:, 0], ids[:, 1]
        r = np.full((len(ids), len(H)), np.nan, dtype=np.float32)
        y = np.full((len(ids), len(H)), -1, dtype=np.int8)
        fc = self.arr["fwd_close"]
        for j, h in enumerate(H):
            target = di + h
            ok = target < self.n_d
            r[ok, j] = fc[si[ok], target[ok]] / fc[si[ok], di[ok]] - 1.0
            valid = ok & np.isfinite(r[:, j])
            y[valid, j] = (r[valid, j] > 0).astype(np.int8)
        return y, r

    def precompute_train_ranks(self) -> tuple[np.ndarray, np.ndarray]:
        """Within-date close->close and executable open[t+1]->open[t+1+h] ranks strictly in train."""
        cc_rk = np.full((self.n_s, self.n_d, len(H)), np.nan, dtype=np.float32)
        oo_rk = np.full((self.n_s, self.n_d, len(H)), np.nan, dtype=np.float32)
        fc = self.arr["fwd_close"]
        oa = self.open_adj
        lu = np.where(np.isfinite(self.arr["lim_up"]), self.arr["lim_up"], 0.0)
        ou = np.where(np.isfinite(self.arr["one_up"]), self.arr["one_up"], 0.0)
        es_start = self.split["es_start"]

        for d in range(self.split["train_end"]):
            tradable = (lu[:, d] < 0.5) & (ou[:, d] < 0.5)
            for j, h in enumerate(H):
                if d + h < es_start:
                    r = fc[:, d + h] / fc[:, d] - 1.0
                    ok = np.isfinite(r)
                    if ok.sum() > 30:
                        cc_rk[ok, d, j] = (rankdata(r[ok]) - 1.0) / (ok.sum() - 1.0) * 2.0 - 1.0
                if d + 1 + h < es_start:
                    r_oo = oa[:, d + 1 + h] / oa[:, d + 1] - 1.0
                    ok_o = np.isfinite(r_oo) & tradable
                    if ok_o.sum() > 30:
                        oo_rk[ok_o, d, j] = (rankdata(r_oo[ok_o]) - 1.0) / (ok_o.sum() - 1.0) * 2.0 - 1.0
        return cc_rk, oo_rk

    def get_ctx(self, ids: np.ndarray) -> np.ndarray:
        di, si = ids[:, 0], ids[:, 1]
        parts = []
        for f in ["weekly", "monthly"]:
            p = self.ctx_idx[f][di]
            ok = p >= 0
            out = np.full((len(ids), len(TF_COLS) + 1), np.nan, dtype=np.float32)
            if ok.any():
                out[ok] = self.ctx_tensors[f][si[ok], p[ok]]
            parts.append(out)
        return np.concatenate(parts, axis=1)

    def get_v51_batch(self, ids: np.ndarray, L: int = 20) -> tuple[np.ndarray, np.ndarray]:
        """26-ch daily summary input + 22-ch weekly/monthly context matching `CompactMLP` (`M1_compact_mlp_full`)."""
        di, si = ids[:, 0], ids[:, 1]
        n = len(ids)
        x = np.zeros((n, L, 26), dtype=np.float32)
        cols = np.arange(L) - L + 1
        jj = di[:, None] + cols
        in_range = jj >= 0
        jj_safe = np.maximum(jj, 0)
        actual = in_range & self.valid_obs[si[:, None], jj_safe]
        x[:, :, 0] = actual.astype(np.float32)
        for k, c in enumerate(PATH_COLS, 1):
            x[:, :, k] = np.where(actual, self.arr[c][si[:, None], jj_safe], np.nan)
        for k, c in enumerate(STATIC_COLS, 1 + len(PATH_COLS)):
            if c == "hist_days":
                v = self.arr["log1p_hist_days"][si, di]
            elif c == "resumption_day":
                v = self.arr["resumption_day"][si, di]
            elif c == "st_known":
                v = self.arr["st_known"][si, di]
            elif c == "board_chinext":
                v = self.board_chinext[si]
            elif c == "board_szmain":
                v = self.board_szmain[si]
            elif c == "board_star":
                v = self.board_star[si]
            x[:, :, k] = v[:, None]
        for k, c in enumerate(ENV_COLS, 1 + len(PATH_COLS) + len(STATIC_COLS)):
            x[:, :, k] = self.env[c][di][:, None]
        for k, c in enumerate(REGIME_COLS, 1 + len(PATH_COLS) + len(STATIC_COLS) + len(ENV_COLS)):
            x[:, :, k] = self.arr[c][si, di][:, None]
        return x, self.get_ctx(ids)

    def get_v52_batch(self, ids: np.ndarray, L: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Stock-only 19-ch causal sequence + 29-ch snapshot + 24-ch ctx+avail (`EvolvedCausalNetV2`)."""
        di, si = ids[:, 0], ids[:, 1]
        n = len(ids)
        x_seq = np.zeros((n, L, len(V52_SEQ_COLS)), dtype=np.float32)
        cols = np.arange(L) - L + 1
        jj = di[:, None] + cols
        in_range = jj >= 0
        jj_safe = np.maximum(jj, 0)
        actual = in_range & self.valid_obs[si[:, None], jj_safe]
        x_seq[:, :, 0] = actual.astype(np.float32)
        for k, c in enumerate(V52_SEQ_COLS[1:], 1):
            x_seq[:, :, k] = np.where(actual, self.arr[c][si[:, None], jj_safe], np.nan)

        snap = np.zeros((n, len(V52_CSZ_COLS) + len(V52_SNAP_EXTRA)), dtype=np.float32)
        pos = 0
        for c in V52_CSZ_COLS:
            snap[:, pos] = self.csz[c][si, di]
            pos += 1
        for c in V52_SNAP_EXTRA:
            if c == "board_chinext":
                snap[:, pos] = self.board_chinext[si]
            elif c == "board_szmain":
                snap[:, pos] = self.board_szmain[si]
            elif c == "board_star":
                snap[:, pos] = self.board_star[si]
            else:
                snap[:, pos] = self.arr[c][si, di]
            pos += 1

        ctx_raw = self.get_ctx(ids)
        w_av = np.isfinite(ctx_raw[:, 10:11]).astype(np.float32)
        m_av = np.isfinite(ctx_raw[:, 21:22]).astype(np.float32)
        return x_seq, snap, np.concatenate([ctx_raw, w_av, m_av], axis=1)


class DualPrep:
    """Train-only standardization bundle fitted strictly <= train_end with disk persistence."""

    def __init__(self):
        self.v51 = None
        self.v52 = None

    def fit(self, store: FastPanelStore, train_ids: np.ndarray) -> DualPrep:
        self.fit_v51(store, train_ids)
        self.fit_v52(store, train_ids)
        return self

    def fit_v51(self, store: FastPanelStore, train_ids: np.ndarray) -> DualPrep:
        rng = np.random.default_rng(20261217)
        sub = train_ids[rng.choice(len(train_ids), min(60000, len(train_ids)), replace=False)]
        sx, s2, cnt = None, None, None
        cs, c2, cn = None, None, None
        for a in range(0, len(sub), 4096):
            x, ctx = store.get_v51_batch(sub[a:a + 4096])
            obs = np.isfinite(x) & (x[:, :, 0:1] > 0)
            if sx is None:
                sx = np.where(obs, x, 0.0).sum(axis=(0, 1))
                s2 = np.where(obs, x * x, 0.0).sum(axis=(0, 1))
                cnt = obs.sum(axis=(0, 1))
                cs = np.nansum(ctx, axis=0)
                c2 = np.nansum(ctx * ctx, axis=0)
                cn = np.isfinite(ctx).sum(0)
            else:
                sx += np.where(obs, x, 0.0).sum(axis=(0, 1))
                s2 += np.where(obs, x * x, 0.0).sum(axis=(0, 1))
                cnt += obs.sum(axis=(0, 1))
                cs += np.nansum(ctx, axis=0)
                c2 += np.nansum(ctx * ctx, axis=0)
                cn += np.isfinite(ctx).sum(0)
        mean = np.where(np.isfinite(sx / np.maximum(cnt, 1)), sx / np.maximum(cnt, 1), 0.0).astype(np.float32)
        std = np.sqrt(np.maximum(s2 / np.maximum(cnt, 1) - mean**2, 0.0)).astype(np.float32)
        std = np.where(std > 1e-6, std, 1.0).astype(np.float32)
        mean[0], std[0] = 0.0, 1.0
        cmean = np.where(np.isfinite(cs / np.maximum(cn, 1)), cs / np.maximum(cn, 1), 0.0).astype(np.float32)
        cstd = np.sqrt(np.maximum(c2 / np.maximum(cn, 1) - cmean**2, 0.0)).astype(np.float32)
        cstd = np.where(cstd > 1e-6, cstd, 1.0).astype(np.float32)
        self.v51 = (mean, std, cmean, cstd)
        return self

    def fit_v52(self, store: FastPanelStore, train_ids: np.ndarray) -> DualPrep:
        rng = np.random.default_rng(20261218)
        sub = train_ids[rng.choice(len(train_ids), min(60000, len(train_ids)), replace=False)]
        sx, s2, cnt = None, None, None
        ss, ss2, scn = None, None, None
        cs, c2, cn = None, None, None
        for a in range(0, len(sub), 4096):
            x, sp, ctx = store.get_v52_batch(sub[a:a + 4096])
            obs = np.isfinite(x) & (x[:, :, 0:1] > 0)
            g_sp = np.isfinite(sp)
            g_c = np.isfinite(ctx)
            if sx is None:
                sx = np.where(obs, x, 0.0).sum((0, 1))
                s2 = np.where(obs, x * x, 0.0).sum((0, 1))
                cnt = obs.sum((0, 1))
                ss = np.where(g_sp, sp, 0.0).sum(0)
                ss2 = np.where(g_sp, sp * sp, 0.0).sum(0)
                scn = g_sp.sum(0)
                cs = np.where(g_c, ctx, 0.0).sum(0)
                c2 = np.where(g_c, ctx * ctx, 0.0).sum(0)
                cn = g_c.sum(0)
            else:
                sx += np.where(obs, x, 0.0).sum((0, 1))
                s2 += np.where(obs, x * x, 0.0).sum((0, 1))
                cnt += obs.sum((0, 1))
                ss += np.where(g_sp, sp, 0.0).sum(0)
                ss2 += np.where(g_sp, sp * sp, 0.0).sum(0)
                scn += g_sp.sum(0)
                cs += np.where(g_c, ctx, 0.0).sum(0)
                c2 += np.where(g_c, ctx * ctx, 0.0).sum(0)
                cn += g_c.sum(0)
        mean = np.where(np.isfinite(sx / np.maximum(cnt, 1)), sx / np.maximum(cnt, 1), 0.0).astype(np.float32)
        std = np.sqrt(np.maximum(s2 / np.maximum(cnt, 1) - mean**2, 0.0)).astype(np.float32)
        std = np.where(std > 1e-6, std, 1.0).astype(np.float32)
        mean[0], std[0] = 0.0, 1.0

        smean = np.where(np.isfinite(ss / np.maximum(scn, 1)), ss / np.maximum(scn, 1), 0.0).astype(np.float32)
        sstd = np.sqrt(np.maximum(ss2 / np.maximum(scn, 1) - smean**2, 0.0)).astype(np.float32)
        sstd = np.where(sstd > 1e-6, sstd, 1.0).astype(np.float32)
        for idx in range(len(smean) - 9, len(smean)):
            smean[idx], sstd[idx] = 0.0, 1.0

        cmean = np.where(np.isfinite(cs / np.maximum(cn, 1)), cs / np.maximum(cn, 1), 0.0).astype(np.float32)
        cstd = np.sqrt(np.maximum(c2 / np.maximum(cn, 1) - cmean**2, 0.0)).astype(np.float32)
        cstd = np.where(cstd > 1e-6, cstd, 1.0).astype(np.float32)
        cmean[-2:], cstd[-2:] = 0.0, 1.0
        self.v52 = (mean, std, smean, sstd, cmean, cstd)
        return self

    def save(self, path: Path):
        m1, s1, cm1, cs1 = self.v51
        m2, s2, sm2, ss2, cm2, cs2 = self.v52
        np.savez(
            path,
            m1=m1, s1=s1, cm1=cm1, cs1=cs1,
            m2=m2, s2=s2, sm2=sm2, ss2=ss2, cm2=cm2, cs2=cs2,
        )

    @classmethod
    def load(cls, path: Path) -> DualPrep:
        z = np.load(path)
        obj = cls()
        obj.v51 = (z["m1"], z["s1"], z["cm1"], z["cs1"])
        obj.v52 = (z["m2"], z["s2"], z["sm2"], z["ss2"], z["cm2"], z["cs2"])
        return obj

    def transform_v51(self, x: np.ndarray, ctx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean, std, cmean, cstd = self.v51
        z = np.clip(np.nan_to_num((x - mean) / std, nan=0.0, posinf=8.0, neginf=-8.0), -8.0, 8.0).astype(np.float32)
        z[:, :, 0] = x[:, :, 0]
        zc = np.clip(np.nan_to_num((ctx - cmean) / cstd, nan=0.0, posinf=8.0, neginf=-8.0), -8.0, 8.0).astype(np.float32)
        return z, zc

    def transform_v52(self, x: np.ndarray, snap: np.ndarray, ctx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mean, std, smean, sstd, cmean, cstd = self.v52
        mask = x[:, :, 0:1] > 0
        z = np.clip(np.nan_to_num((x - mean) / std, nan=0.0, posinf=8.0, neginf=-8.0), -8.0, 8.0).astype(np.float32)
        z = np.where(mask, z, 0.0).astype(np.float32)
        z[:, :, 0] = x[:, :, 0]
        zs = np.clip(np.nan_to_num((snap - smean) / sstd, nan=0.0, posinf=8.0, neginf=-8.0), -8.0, 8.0).astype(np.float32)
        zc = np.clip(np.nan_to_num((ctx - cmean) / cstd, nan=0.0, posinf=8.0, neginf=-8.0), -8.0, 8.0).astype(np.float32)
        return z, zs, zc


def build_r2_snap(store: FastPanelStore, prep: DualPrep, ids: np.ndarray, batch: int = 16384) -> np.ndarray:
    """Build stock-only flat feature matrix for `B2_hgb_exec_v52`."""
    parts = []
    for a in range(0, len(ids), batch):
        x, sp, ctx = store.get_v52_batch(ids[a:a + batch])
        x, sp, ctx = prep.transform_v52(x, sp, ctx)
        raw = x[:, :, 1:19]
        mask = (x[:, :, 0:1] > 0).astype(np.float32)
        cnt = mask.sum(1).clip(min=1.0)
        mean = (raw * mask).sum(1) / cnt
        rec5 = (raw[:, -5:, :] * mask[:, -5:, :]).sum(1) / mask[:, -5:, :].sum(1).clip(min=1.0)
        parts.append(np.concatenate([raw[:, -1, :], mean, rec5 - mean, sp, ctx[:, [0, 1, 7, 11, 12, 18, 22, 23]]], axis=1))
    return np.concatenate(parts, axis=0)


def _precompute_date_groups(dates_arr: np.ndarray, ids: np.ndarray) -> list[tuple[np.datetime64, np.ndarray]]:
    d_dates = dates_arr[ids[:, 0]]
    order = np.argsort(d_dates, kind="mergesort")
    d_sorted = d_dates[order]
    splits = np.flatnonzero(d_sorted[1:] != d_sorted[:-1]) + 1
    bounds = np.r_[0, splits, len(d_sorted)]
    return [(d_sorted[bounds[k]], order[bounds[k]:bounds[k + 1]]) for k in range(len(bounds) - 1)]


def fast_daily_ic(groups: list[tuple], score: np.ndarray, ret: np.ndarray, min_n: int = 30) -> tuple[dict, pd.Series]:
    ans, dts, ns = [], [], []
    for dt, idx in groups:
        s = score[idx]
        r = ret[idx]
        ok = np.isfinite(s) & np.isfinite(r)
        if ok.sum() < min_n:
            continue
        s_ok, r_ok = s[ok], r[ok]
        if s_ok.min() == s_ok.max() or r_ok.min() == r_ok.max():
            continue
        c = float(np.corrcoef(rankdata(s_ok), rankdata(r_ok))[0, 1])
        if np.isfinite(c):
            ans.append(c)
            dts.append(dt)
            ns.append(int(ok.sum()))
    summary = {
        "mean_ic": float(np.mean(ans)) if ans else None,
        "median_ic": float(np.median(ans)) if ans else None,
        "fraction_positive": float(np.mean(np.asarray(ans) > 0)) if ans else None,
        "n_dates": len(ans),
        "mean_cross_section": float(np.mean(ns)) if ns else 0,
    }
    return summary, pd.Series(ans, index=dts, dtype=np.float64)


def fast_daily_auc(groups: list[tuple], score: np.ndarray, y_true: np.ndarray, min_n: int = 30) -> float | None:
    aucs = []
    for _, idx in groups:
        y = y_true[idx]
        s = score[idx]
        ok = (y >= 0) & np.isfinite(s)
        if ok.sum() < min_n:
            continue
        y_ok = y[ok]
        if y_ok.min() == y_ok.max():
            continue
        r = rankdata(s[ok])
        n1 = float(y_ok.sum())
        n0 = float(len(y_ok) - n1)
        aucs.append(float((r[y_ok == 1].sum() - n1 * (n1 + 1.0) / 2.0) / (n1 * n0)))
    return float(np.mean(aucs)) if aucs else None


def fit_model_cal(p_cal: np.ndarray, r_cal: np.ndarray) -> dict:
    dn = p_cal[:, :, :FLAT_CLASS].sum(-1)
    up = p_cal[:, :, FLAT_CLASS + 1:].sum(-1)
    z = logit(np.clip(up / np.maximum(up + dn, 1e-7), 1e-7, 1.0 - 1e-7))
    y = np.where(np.isfinite(r_cal), (r_cal > 0).astype(np.int8), -1)
    return fit_platt(z, y, allow_negative=False)


def eval_pmf_metrics(
    store: FastPanelStore, ids: np.ndarray, p_pmf: np.ndarray, r: np.ndarray,
    cal: dict, extra_score: np.ndarray | None = None, groups: list | None = None,
) -> tuple[dict, dict[int, pd.Series], dict[int, pd.Series], dict[int, pd.Series]]:
    """Evaluate static-calibrated, strictly causal rolling-calibrated, RPS, and IC metrics."""
    dn = p_pmf[:, :, :FLAT_CLASS].sum(-1)
    up = p_pmf[:, :, FLAT_CLASS + 1:].sum(-1)
    raw_p = np.clip(up / np.maximum(up + dn, 1e-7), 1e-7, 1.0 - 1e-7)
    raw_logit = logit(raw_p)
    cal_p = apply_platt(raw_logit, cal)
    roll_p = apply_causal_rolling_platt(raw_logit, ids[:, 0], cal, store.causal_prior) if store.causal_prior is not None else cal_p
    if groups is None:
        groups = _precompute_date_groups(store.dates, ids)

    d_dates = store.dates[ids[:, 0]]
    out = {}
    ic_map, ll_static_map, ll_roll_map = {}, {}, {}
    for j, h in enumerate(H):
        ok = np.isfinite(r[:, j])
        y_true = np.where(ok, (r[:, j] > 0).astype(np.int8), -1)
        m_cal = ll_brier_auc(y_true, cal_p[:, j])
        m_roll = ll_brier_auc(y_true, roll_p[:, j])
        m_raw = ll_brier_auc(y_true, raw_p[:, j])
        m_cal["daily_mean_auc"] = fast_daily_auc(groups, raw_p[:, j], y_true)

        cls_true = pmf_class(r[ok, j])
        ok_cls = cls_true >= 0
        cdf_p = np.cumsum(p_pmf[ok][ok_cls, j], axis=-1)[:, :-1]
        oh = np.zeros((ok_cls.sum(), N_CLASS), dtype=np.float32)
        oh[np.arange(ok_cls.sum()), cls_true[ok_cls]] = 1.0
        rps = float(np.mean((cdf_p - np.cumsum(oh, axis=-1)[:, :-1]) ** 2))

        ic_pmf, s_pmf = fast_daily_ic(groups, raw_p[:, j], r[:, j])
        entry = {"calibrated": m_cal, "rolling_causal_calibrated": m_roll, "raw": m_raw, "rps": rps, "daily_ic": ic_pmf}
        if extra_score is not None:
            ic_aux, s_aux = fast_daily_ic(groups, extra_score[:, j], r[:, j])
            entry["daily_ic_excess_head"] = ic_aux
            ic_map[h] = s_aux
        else:
            ic_map[h] = s_pmf

        # Daily logloss series for paired moving-block bootstrap
        y_ok = (r[ok, j] > 0).astype(np.float64)
        p_st = np.clip(cal_p[ok, j], 1e-7, 1.0 - 1e-7)
        p_rl = np.clip(roll_p[ok, j], 1e-7, 1.0 - 1e-7)
        loss_st = -y_ok * np.log(p_st) - (1.0 - y_ok) * np.log(1.0 - p_st)
        loss_rl = -y_ok * np.log(p_rl) - (1.0 - y_ok) * np.log(1.0 - p_rl)
        ll_static_map[h] = pd.DataFrame({"date": d_dates[ok], "loss": loss_st}).groupby("date")["loss"].mean().sort_index()
        ll_roll_map[h] = pd.DataFrame({"date": d_dates[ok], "loss": loss_rl}).groupby("date")["loss"].mean().sort_index()
        out[str(h)] = entry
    return out, ic_map, ll_static_map, ll_roll_map


def simulate_next_open_t1(
    store: FastPanelStore, ids: np.ndarray, score: np.ndarray, horizon: int = 5,
    top_n: int = 50, cost_bps_list=(0, 5, 10, 20, 30),
) -> dict:
    """Next-Open T+1 executable simulator with limit-up/suspension rejection & exit deferral."""
    di_arr, si_arr = ids[:, 0], ids[:, 1]
    u_dates = np.sort(np.unique(di_arr))
    max_d = store.n_d - 1
    open_adj = store.open_adj
    one_up = np.where(np.isfinite(store.arr["one_up"]), store.arr["one_up"], 0.0)
    lim_up = np.where(np.isfinite(store.arr["lim_up"]), store.arr["lim_up"], 0.0)
    one_dn = np.where(np.isfinite(store.arr["one_dn"]), store.arr["one_dn"], 0.0)
    lim_dn = np.where(np.isfinite(store.arr["lim_dn"]), store.arr["lim_dn"], 0.0)

    order = np.argsort(di_arr, kind="mergesort")
    di_sorted, si_sorted, sc_sorted = di_arr[order], si_arr[order], score[order]
    splits = np.flatnonzero(np.diff(di_sorted)) + 1
    bounds = np.r_[0, splits, len(di_sorted)]

    cohort_gross, cohort_univ = [], []
    cohort_net = {c: [] for c in cost_bps_list}
    n_attempted, n_filled, n_blocked_entry, n_deferred_exit, n_censored = 0, 0, 0, 0, 0

    for k in range(len(u_dates)):
        d = int(u_dates[k])
        entry_d, exit_d = d + 1, d + 1 + horizon
        if entry_d > max_d or exit_d > max_d:
            n_censored += 1
            continue
        a, b = bounds[k], bounds[k + 1]
        s_day, sc_day = si_sorted[a:b], sc_sorted[a:b]
        ok_sc = np.isfinite(sc_day)
        s_day, sc_day = s_day[ok_sc], sc_day[ok_sc]
        if len(s_day) < top_n:
            continue

        u_ent, u_ext = open_adj[s_day, entry_d], open_adj[s_day, exit_d]
        u_buy = np.isfinite(u_ent) & np.isfinite(u_ext) & (one_up[s_day, entry_d] < 0.5) & (lim_up[s_day, entry_d] < 0.5)
        if not u_buy.any():
            continue
        univ_ret = float(np.mean(u_ext[u_buy] / u_ent[u_buy] - 1.0))

        top_idx = np.argpartition(-sc_day, top_n - 1)[:top_n]
        rets = []
        for s in s_day[top_idx]:
            n_attempted += 1
            p_in = open_adj[s, entry_d]
            if not np.isfinite(p_in) or one_up[s, entry_d] > 0.5 or lim_up[s, entry_d] > 0.5:
                n_blocked_entry += 1
                continue
            ex_day = exit_d
            deferred = False
            while ex_day <= max_d and (not np.isfinite(open_adj[s, ex_day]) or one_dn[s, ex_day] > 0.5 or lim_dn[s, ex_day] > 0.5):
                deferred = True
                ex_day += 1
            if ex_day > max_d or not np.isfinite(open_adj[s, ex_day]):
                n_censored += 1
                continue
            if deferred:
                n_deferred_exit += 1
            n_filled += 1
            rets.append(float(open_adj[s, ex_day] / p_in - 1.0))

        if not rets:
            continue
        g_ret = float(np.mean(rets))
        cohort_gross.append(g_ret)
        cohort_univ.append(univ_ret)
        for bps in cost_bps_list:
            c_rate = bps / 10000.0
            cohort_net[bps].append(float((1.0 + g_ret) * (1.0 - c_rate) / (1.0 + c_rate) - 1.0))

    cg, cu = np.asarray(cohort_gross, dtype=np.float64), np.asarray(cohort_univ, dtype=np.float64)
    out = {
        "horizon": horizon,
        "top_n": top_n,
        "n_cohorts": int(len(cg)),
        "attempted_orders": n_attempted,
        "filled_orders": n_filled,
        "fill_rate": round(n_filled / max(n_attempted, 1), 4),
        "blocked_entry_rate": round(n_blocked_entry / max(n_attempted, 1), 4),
        "deferred_exit_rate": round(n_deferred_exit / max(n_filled, 1), 4),
        "mean_cohort_gross_ret": round(float(cg.mean()), 6) if len(cg) else None,
        "mean_cohort_univ_ret": round(float(cu.mean()), 6) if len(cu) else None,
        "mean_cohort_excess_ret": round(float((cg - cu).mean()), 6) if len(cg) else None,
        "annualized_approx_daily_excess": round(float((cg - cu).mean() * (243.0 / horizon)), 4) if len(cg) else None,
        "excess_ir_cohort": round(float((cg - cu).mean() / (np.std(cg - cu) + 1e-9) * np.sqrt(243.0 / horizon)), 3) if len(cg) > 5 else None,
        "net_by_cost_bps_per_side": {},
    }
    for bps in cost_bps_list:
        cn = np.asarray(cohort_net[bps], dtype=np.float64)
        out["net_by_cost_bps_per_side"][str(bps)] = {
            "mean_cohort_net_ret": round(float(cn.mean()), 6) if len(cn) else None,
            "mean_net_minus_univ": round(float((cn - cu).mean()), 6) if len(cn) else None,
            "annualized_net_excess": round(float((cn - cu).mean() * (243.0 / horizon)), 4) if len(cn) else None,
        }
    return out


def eval_deciles_and_oo(store: FastPanelStore, ids: np.ndarray, score: np.ndarray, horizon: int = 5) -> dict:
    di, si = ids[:, 0], ids[:, 1]
    ex, en = di + 1 + horizon, di + 1
    ok_d = ex < store.n_d
    oo = np.full(len(ids), np.nan, dtype=np.float32)
    oo[ok_d] = store.open_adj[si[ok_d], ex[ok_d]] / store.open_adj[si[ok_d], en[ok_d]] - 1.0
    lu = np.zeros(len(ids), dtype=bool)
    ou = np.zeros(len(ids), dtype=bool)
    ok_e = en < store.n_d
    lu[ok_e] = np.where(np.isfinite(store.arr["lim_up"][si[ok_e], en[ok_e]]), store.arr["lim_up"][si[ok_e], en[ok_e]], 0.0) > 0.5
    ou[ok_e] = np.where(np.isfinite(store.arr["one_up"][si[ok_e], en[ok_e]]), store.arr["one_up"][si[ok_e], en[ok_e]], 0.0) > 0.5
    df = pd.DataFrame({"di": di, "sc": score, "oo": oo, "blk": lu | ou}).dropna()
    df["dec"] = df.groupby("di")["sc"].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    dec_tab = df.groupby("dec").agg(oo_all=("oo", "mean"), blk=("blk", "mean")).to_dict("index")
    dec_clean = {str(int(k)): {"oo_mean": round(float(v["oo_all"]), 6), "blk_rate": round(float(v["blk"]), 4)} for k, v in dec_tab.items()}
    ics = [float(np.corrcoef(rankdata(g["sc"]), rankdata(g["oo"]))[0, 1]) for _, g in df.groupby("di") if len(g) >= 30 and g["sc"].nunique() > 1]
    spread = float(dec_tab[9]["oo_all"] - dec_tab[0]["oo_all"]) if 9 in dec_tab and 0 in dec_tab else None
    return {
        "oo_spearman_ic": round(float(np.mean(ics)), 4) if ics else None,
        "decile_9_minus_0": round(spread, 6) if spread is not None else None,
        "deciles": dec_clean,
        "top_50": simulate_next_open_t1(store, ids, score, horizon=horizon, top_n=50),
        "top_200": simulate_next_open_t1(store, ids, score, horizon=horizon, top_n=200),
        "top_500": simulate_next_open_t1(store, ids, score, horizon=horizon, top_n=500),
    }
