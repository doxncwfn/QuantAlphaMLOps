# %%%% [0] markdown (8 lines)
# QuantAlpha v27 — Fixed (Leak-Free) Google Colab Training & Evaluation Notebook

**All future leaks and accounting bugs from `QH_v27.ipynb` / `v27/` fixed:**
1. **Point-in-time `r_mkt` -> `beta_60` & `idio_vol_20`**: Market return averages only point-in-time Top-1000 `mem[t]` (not future 2000–2024 `active_ids` union). Fresh cache tag `F34_v7_pit` prevents loading leaked v6 cache.
2. **Point-in-time 12-Sector matrix `(D, N)`**: Built from `silver.security_history` with `valid_from <= date_t` (never `ORDER BY valid_to DESC`).
3. **No `label` dropna look-ahead**: `prep_mats_with_risk` filters only on non-null `score` (known at `t-1`); `act = sc.notna()` never peeks at day-`t` return availability.
4. **Fixed backtest & ADMM accounting**: `delta_w[0] = 0.0` when `inception_zero_trade=True` (zeroes both linear TC and impact); ADMM holds `w_dr_full` on low-count days instead of zeroing weights; `end_idx = max(t - purge, 0)` in walk-forward schedule.
5. **Colab Drive persistence**: Auto-mounts `/content/drive/MyDrive`, locates `russell1000.duckdb`, and saves per-fold checkpoints/parquets with `RESUME = True`.


# %%%% [1] markdown (1 lines)
## Cell 1 — Colab Environment, Drive Mount, Paths & Config


# %%%% [2] code (198 lines)
from __future__ import annotations

import gc
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

warnings.filterwarnings("ignore")

# 1. Environment & Repo Root Detection (matches Expanding_251126.ipynb)
IN_COLAB = "google.colab" in sys.modules or Path("/content").exists()


def find_repo_root() -> Path:
    curr = Path.cwd().resolve()
    for parent in [curr, *curr.parents]:
        if (parent / ".git").exists() or (parent / "pyproject.toml").exists():
            return parent
        if (parent / "data" / "warehouse" / "russell1000.duckdb").exists():
            return parent
    if IN_COLAB:
        for p in [
            Path("/content/QuantAlphaMLOps"),
            Path("/content/QuantAlphaMLOps_MasterGate"),
        ]:
            if p.exists():
                return p
        return Path("/content")
    return curr


WORK_DIR = find_repo_root()
os.chdir(WORK_DIR)
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

# 2. Install Missing Core Packages (Colab-safe)
CORE_PKGS = (
    "numpy",
    "pandas",
    "polars",
    "scipy",
    "torch",
    "matplotlib",
    "duckdb",
    "pyarrow",
    "seaborn",
)
missing_pkgs = [pkg for pkg in CORE_PKGS if importlib.util.find_spec(pkg) is None]
if missing_pkgs:
    print(f"[Setup] Installing missing packages: {missing_pkgs}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing_pkgs], check=True)

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as TF
from torch import nn

# 3. Optional Google Drive Mount (Colab only)
DRIVE_ROOT = Path("/content/drive/MyDrive")
if IN_COLAB and not DRIVE_ROOT.exists():
    try:
        from google.colab import drive

        drive.mount("/content/drive")
    except Exception as exc:
        print(f"[Drive] Drive mount skipped: {exc}")

# 4. Locate DuckDB Warehouse
CANDIDATE_WH = [
    WORK_DIR / "data" / "warehouse" / "russell1000.duckdb",
    Path("/content/QuantAlphaMLOps/data/warehouse/russell1000.duckdb"),
    Path("/content/russell1000.duckdb"),
    DRIVE_ROOT / "QuantAlphaMLOps" / "data" / "warehouse" / "russell1000.duckdb",
    DRIVE_ROOT / "QuantAlphaMLOps" / "data" / "russell1000.duckdb",
    DRIVE_ROOT / "russell1000.duckdb",
]
WAREHOUSE_PATH = next((p.resolve() for p in CANDIDATE_WH if p.exists()), None)
if WAREHOUSE_PATH is None:
    raise FileNotFoundError(
        "Could not find russell1000.duckdb. Place it in data/warehouse/ or "
        "MyDrive/QuantAlphaMLOps/data/warehouse/ and re-run."
    )
WAREHOUSE = str(WAREHOUSE_PATH)

# 5. Persistent Output & Cache Directory (NEW PIT cache tag — never loads leaked v6 cache)
if IN_COLAB and DRIVE_ROOT.exists():
    OUT_DIR = DRIVE_ROOT / "QuantAlphaMLOps" / "outputs_v27_fixed_pit"
elif Path("/kaggle/working").exists():
    OUT_DIR = Path("/kaggle/working/outputs_v27_fixed_pit")
else:
    OUT_DIR = WORK_DIR / "outputs" / "v27_fixed_pit"

OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR = OUT_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_FILE = OUT_DIR / "dataset_top1000_f34_pit_cache.pt"

# 6. Hyperparameters & Experiment Config (identical architecture/CV to QH_v27)
SEED, START_DATE, TEST_START, TEST_END, N_FOLDS = 42, "2000-07-01", "2010-01-01", "2024-12-31", 14
K, TTL, BUFFER_RATIO, X_WIN, Y_WIN = 1000, 60, 0.10, 20, 30
LOOKBACK, MAX_MISSING = 60, 2

FEATURE_NORM = "rankgauss"
FEATURE_CLIP = 3.0
MKT_WINDOWS = (1, 5, 20, 60)
GATE_TEMP = 5.0
VOL_FLOOR = 0.005

HIDDEN_DIM, LSTM_LAYERS, TFM_LAYERS, HEADS, DROPOUT = 64, 2, 2, 4, 0.2

BATCH_DATES = 16
MAX_EPOCHS = 20
PATIENCE = 4
LR, WEIGHT_DECAY = 3e-4, 1e-4
TRAIN_SUBSAMPLE = 1000
VAL_DAYS, EMBARGO = 400, 5
TIME_DECAY_HALFLIFE = 1500
N_SEEDS = 1
MIN_STOCKS = 20
SOFT_TAU = 0.1
RESUME = True

TAIL_Q = 0.05
TAIL_IC_LAMBDA = 0.50
HIT_Q = 0.10

EXPERIMENTS = {
    "raw_t1": dict(loss="spearman", target="raw_1d", eval_target="raw_1d", purge=2, horizon=1),
    "risk_t1": dict(loss="spearman", target="risk_1d", eval_target="raw_1d", purge=2, horizon=1),
    "risk_t5": dict(loss="spearman", target="risk_5d", eval_target="raw_5d", purge=6, horizon=5),
}
RUN = ["raw_t1", "risk_t1", "risk_t5"]

BOOK_SIZE = 20_000_000.0
ANN_DAYS = 252.0
WARMUP_DAYS = 252
PURGE_DAYS = 6
PLOT_COST_BPS = 2.0
HOLD_DAYS = 5
BUF_ENTER_Q = 0.10
BUF_EXIT_Q = 0.20

SECTOR12_NAMES = [
    "Consumer_NonDurables", "Consumer_Durables", "Manufacturing_Ind",
    "Energy", "Chemicals_Materials", "Tech_BusinessEquip",
    "Telecom_Comm", "Utilities", "Retail_Wholesale",
    "Healthcare", "Financials_RealEstate", "Other_Services",
]

FEATURE_CLUSTERS = {
    "Price/ShortMom": [
        "log_ret", "mom_5", "mom_10", "mom_20", "mom_60",
        "dist_sma_5", "dist_sma_10", "dist_sma_20", "dist_sma_60",
        "dist_high_20", "dist_low_20", "rsi_14",
    ],
    "Volatility": ["vol_5", "vol_20", "vol_60", "vol_ratio_5_60", "parkinson_vol_20"],
    "Price-Volume": ["vol_ratio_20", "log_dollar_volume_20", "amihud_20", "corr_pv_20", "clv", "cmf_20"],
    "SlowMom/Quality": ["mom_120_20", "mom_252_20", "sharpe_60"],
    "Risk/Tail/Micro": [
        "beta_60", "idio_vol_20", "max_ret_20", "skew_20",
        "hl_range", "close_open", "gap", "overnight_vs_intraday_20",
    ],
}


def seed_all(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
N_THREADS = os.cpu_count() or 4
os.environ["POLARS_MAX_THREADS"] = str(N_THREADS)
torch.set_num_threads(N_THREADS)
seed_all(SEED)

gpu_info = f"{torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)" if USE_AMP else "CPU"
print(f"[Init] Colab={IN_COLAB} | Device={DEVICE} ({gpu_info}) | Threads={N_THREADS}")
print(f"[Init] Warehouse={WAREHOUSE}")
print(f"[Init] OutDir={OUT_DIR}")


# %%%% [3] markdown (1 lines)
## Cell 2 — Leak-Free PIT Dataset Builder (PIT `r_mkt` -> `beta_60`/`idio_vol_20` + PIT Sectors)


# %%%% [4] code (482 lines)
def sic_to_sector12_idx(sic_val) -> int:
    try:
        s = int(float(sic_val))
    except (TypeError, ValueError):
        return 11
    if (100 <= s <= 999) or (2000 <= s <= 2399) or (2700 <= s <= 2749) or (2770 <= s <= 2799) or (3100 <= s <= 3199) or (3940 <= s <= 3989):
        return 0
    if (2500 <= s <= 2519) or (2590 <= s <= 2599) or (3630 <= s <= 3659) or (3710 <= s <= 3711) or (3714 <= s <= 3714) or (3716 <= s <= 3716) or (3750 <= s <= 3751) or (3792 <= s <= 3792) or (3900 <= s <= 3939) or (3990 <= s <= 3999):
        return 1
    if (2520 <= s <= 2589) or (2600 <= s <= 2699) or (2750 <= s <= 2769) or (3000 <= s <= 3099) or (3200 <= s <= 3569) or (3580 <= s <= 3629) or (3700 <= s <= 3709) or (3712 <= s <= 3713) or (3715 <= s <= 3715) or (3717 <= s <= 3749) or (3752 <= s <= 3791) or (3793 <= s <= 3799) or (3830 <= s <= 3839) or (3860 <= s <= 3899):
        return 2
    if (1200 <= s <= 1399) or (2900 <= s <= 2999):
        return 3
    if (2800 <= s <= 2829) or (2840 <= s <= 2899):
        return 4
    if (3570 <= s <= 3579) or (3660 <= s <= 3692) or (3694 <= s <= 3699) or (3810 <= s <= 3829) or (7370 <= s <= 7379):
        return 5
    if 4800 <= s <= 4899:
        return 6
    if 4900 <= s <= 4949:
        return 7
    if (5000 <= s <= 5999) or (7200 <= s <= 7299) or (7600 <= s <= 7699):
        return 8
    if (2830 <= s <= 2839) or (3693 <= s <= 3693) or (3840 <= s <= 3859) or (8000 <= s <= 8099):
        return 9
    if 6000 <= s <= 6999:
        return 10
    return 11


def _gpu_rolling_stats(x, windows):
    D_, N_ = x.shape
    valid = torch.isfinite(x)
    z = torch.where(valid, x, 0.0).to(torch.float64)
    z0 = torch.zeros((1, N_), dtype=torch.float64, device=x.device)
    c0 = torch.zeros((1, N_), dtype=torch.int32, device=x.device)
    cs1 = torch.cat([z0, z.cumsum(dim=0)], dim=0)
    cs2 = torch.cat([z0, (z * z).cumsum(dim=0)], dim=0)
    cnt = torch.cat([c0, valid.to(torch.int32).cumsum(dim=0)], dim=0)
    means, stds = {}, {}
    for n in windows:
        pad = torch.full((n - 1, N_), float("nan"), dtype=torch.float32, device=x.device)
        s1 = cs1[n:] - cs1[:-n]
        s2 = cs2[n:] - cs2[:-n]
        ok = (cnt[n:] - cnt[:-n]) == n
        m = torch.where(ok, s1 / n, float("nan")).to(torch.float32)
        var = ((s2 - (s1 * s1) / n) / max(1, n - 1)).clamp(min=0.0)
        sd = torch.where(ok, var.sqrt(), float("nan")).to(torch.float32)
        means[n] = torch.cat([pad, m], dim=0)
        stds[n] = torch.cat([pad, sd], dim=0)
    return means, stds, cnt


def _gpu_rolling_extrema(x, cnt, n):
    D_, N_ = x.shape
    pad = torch.full((n - 1, N_), float("nan"), dtype=torch.float32, device=x.device)
    ok = (cnt[n:] - cnt[:-n]) == n
    x_t = x.T.unsqueeze(1)
    rmax = TF.max_pool1d(torch.nan_to_num(x_t, nan=-1e30), kernel_size=n, stride=1).squeeze(1).T
    rmin = (-TF.max_pool1d(torch.nan_to_num(-x_t, nan=-1e30), kernel_size=n, stride=1)).squeeze(1).T
    return (
        torch.cat([pad, torch.where(ok, rmax, float("nan"))], dim=0),
        torch.cat([pad, torch.where(ok, rmin, float("nan"))], dim=0),
    )


def _gpu_rolling_corr_or_beta(x, y, n, mode="corr"):
    D_, N_ = x.shape
    valid = torch.isfinite(x) & torch.isfinite(y)
    xv = torch.where(valid, x, 0.0).to(torch.float64)
    yv = torch.where(valid, y, 0.0).to(torch.float64)
    z0 = torch.zeros((1, N_), dtype=torch.float64, device=x.device)
    c0 = torch.zeros((1, N_), dtype=torch.int32, device=x.device)
    cs_x = torch.cat([z0, xv.cumsum(dim=0)], dim=0)
    cs_y = torch.cat([z0, yv.cumsum(dim=0)], dim=0)
    cs_xx = torch.cat([z0, (xv * xv).cumsum(dim=0)], dim=0)
    cs_yy = torch.cat([z0, (yv * yv).cumsum(dim=0)], dim=0)
    cs_xy = torch.cat([z0, (xv * yv).cumsum(dim=0)], dim=0)
    cnt = torch.cat([c0, valid.to(torch.int32).cumsum(dim=0)], dim=0)
    ok = (cnt[n:] - cnt[:-n]) == n
    mx = (cs_x[n:] - cs_x[:-n]) / n
    my = (cs_y[n:] - cs_y[:-n]) / n
    cov = (cs_xy[n:] - cs_xy[:-n]) / n - mx * my
    vx = ((cs_xx[n:] - cs_xx[:-n]) / n - mx * mx).clamp(min=0.0)
    vy = ((cs_yy[n:] - cs_yy[:-n]) / n - my * my).clamp(min=0.0)
    val = (
        (cov / (vx.sqrt() * vy.sqrt() + 1e-12)).clamp(-1.0, 1.0)
        if mode == "corr"
        else (cov / (vy + 1e-12)).clamp(-5.0, 5.0)
    )
    pad = torch.full((n - 1, N_), float("nan"), dtype=torch.float32, device=x.device)
    return torch.cat([pad, torch.where(ok, val, float("nan")).to(torch.float32)], dim=0)


def _gpu_rolling_skew(x, n):
    D_, N_ = x.shape
    valid = torch.isfinite(x)
    z = torch.where(valid, x, 0.0).to(torch.float64)
    z0 = torch.zeros((1, N_), dtype=torch.float64, device=x.device)
    c0 = torch.zeros((1, N_), dtype=torch.int32, device=x.device)
    cs1 = torch.cat([z0, z.cumsum(dim=0)], dim=0)
    cs2 = torch.cat([z0, (z * z).cumsum(dim=0)], dim=0)
    cs3 = torch.cat([z0, (z * z * z).cumsum(dim=0)], dim=0)
    cnt = torch.cat([c0, valid.to(torch.int32).cumsum(dim=0)], dim=0)
    ok = (cnt[n:] - cnt[:-n]) == n
    mu = (cs1[n:] - cs1[:-n]) / n
    e2 = (cs2[n:] - cs2[:-n]) / n
    e3 = (cs3[n:] - cs3[:-n]) / n
    var = (e2 - mu * mu).clamp(min=0.0)
    m3 = e3 - 3.0 * mu * e2 + 2.0 * (mu * mu * mu)
    sk = (m3 / (var.pow(1.5) + 1e-12)).clamp(-10.0, 10.0)
    pad = torch.full((n - 1, N_), float("nan"), dtype=torch.float32, device=x.device)
    return torch.cat([pad, torch.where(ok, sk, float("nan")).to(torch.float32)], dim=0)


def build_or_load_dataset():
    cfg_tag = f"{START_DATE}_{TEST_END}_K{K}_TTL{TTL}_L{LOOKBACK}_F34_v7_pit"
    if CACHE_FILE.exists():
        t0 = time.time()
        cache = torch.load(CACHE_FILE, map_location="cpu", weights_only=False)
        if cache.get("cfg_tag") == cfg_tag:
            print(f"[Cache] Loaded PIT cache {CACHE_FILE} in {time.time()-t0:.1f}s ({len(cache['FEATURES'])} features)")
            return cache
        del cache

    t0 = time.time()
    with duckdb.connect(WAREHOUSE, read_only=True) as con:
        con.execute(f"PRAGMA threads={N_THREADS};")
        panel = con.sql(
            f"""SELECT security_id::BIGINT AS security_id, date::DATE AS date,
                       open::FLOAT AS open, high::FLOAT AS high, low::FLOAT AS low,
                       close::FLOAT AS close, volume::FLOAT AS volume,
                       adj_close::FLOAT AS adj_close, ret_total::FLOAT AS ret_total
                FROM silver.v_prices
                WHERE date BETWEEN DATE '{START_DATE}' - INTERVAL 550 DAY AND DATE '{TEST_END}'
                ORDER BY date, security_id"""
        ).pl()
        sec_hist = con.sql(
            """SELECT security_id::BIGINT AS security_id, valid_from::DATE AS valid_from, siccd
               FROM silver.security_history
               WHERE valid_from IS NOT NULL
               ORDER BY security_id, valid_from"""
        ).pl()

    calendar = np.sort(panel["date"].unique().to_numpy()).astype("datetime64[D]")
    all_ids = np.sort(panel["security_id"].unique().to_numpy()).astype(np.int64)
    D_all, N_all = len(calendar), len(all_ids)
    print(f"[Build 1] {panel.height:,} rows | {N_all} stocks | {D_all} days ({time.time()-t0:.0f}s)")

    r_all = np.searchsorted(calendar, panel["date"].to_numpy().astype("datetime64[D]"))
    c_all = np.searchsorted(all_ids, panel["security_id"].to_numpy())
    raw_cols = ["open", "high", "low", "close", "volume", "adj_close", "ret_total"]

    def _pivot_col(col_name):
        arr = np.full((D_all, N_all), np.nan, dtype=np.float32)
        arr[r_all, c_all] = panel[col_name].fill_null(np.nan).to_numpy()
        return arr

    with ThreadPoolExecutor(max_workers=min(len(raw_cols), N_THREADS)) as pool:
        mats = dict(zip(raw_cols, pool.map(_pivot_col, raw_cols)))
    del panel, r_all, c_all

    # Point-in-time Top-1000 universe refreshes (strictly <= idx - 1)
    close_np, vol_np = mats["close"], mats["volume"]
    has_mat = ~np.isnan(close_np)
    dv_mat = np.nan_to_num(close_np * vol_np, nan=0.0).astype(np.float64)
    has_cs = np.vstack([np.zeros((1, N_all), dtype=np.int32), has_mat.astype(np.int32).cumsum(axis=0)])
    dv_cs = np.vstack([np.zeros((1, N_all), dtype=np.float64), dv_mat.cumsum(axis=0)])
    del dv_mat

    first_idx = int(np.searchsorted(calendar, np.datetime64(START_DATE, "D")))
    last_idx = int(np.searchsorted(calendar, np.datetime64(TEST_END, "D"), side="right")) - 1
    # Start PIT universe early enough so burn-in window before first_idx also has valid PIT r_mkt
    pit_start_idx = max(Y_WIN + 1, first_idx - 300)
    refreshes = list(range(pit_start_idx, first_idx, TTL)) + list(range(first_idx, last_idx + 1, TTL))
    buf_size = int(K * BUFFER_RATIO)
    u_rows, prev_set = [], set()
    for j, idx in enumerate(refreshes):
        elig = has_mat[idx - 1] & ((has_cs[idx] - has_cs[idx - Y_WIN]) >= X_WIN)
        cand = all_ids[elig]
        score = dv_cs[idx, elig] - dv_cs[idx - X_WIN, elig]
        order = np.lexsort((cand, -score))
        top = cand[order][: K + buf_size]
        kept = [s for s in top if s in prev_set]
        kept_s = set(kept)
        fill = [s for s in top if s not in kept_s][: K - len(kept)]
        chosen = kept_s | set(fill)
        selected = [int(s) for s in top if s in chosen]
        r_date = calendar[idx]
        until = calendar[refreshes[j + 1]] if j + 1 < len(refreshes) else calendar[last_idx] + np.timedelta64(1, "D")
        for slot in range(K):
            sid = selected[slot] if slot < len(selected) else -1
            u_rows.append((r_date, until, slot, sid, sid == -1))
        prev_set = set(selected)
    del has_mat, has_cs, dv_cs

    # Only rows >= START_DATE define active_ids for model slots
    start_dt64 = np.datetime64(START_DATE, "D")
    active_ids = np.sort(np.unique([r[3] for r in u_rows if (not r[4]) and (r[0] >= start_dt64)])).astype(np.int64)
    act_cols = np.searchsorted(all_ids, active_ids)
    print(f"[Build 2] PIT universe: {len(refreshes)} periods | {len(active_ids)} active stocks")

    # Build full-length PIT membership mask mem_all (D_all, N_all) for strictly causal r_mkt!
    mem_all = np.zeros((D_all, N_all), dtype=bool)
    for r_date, until, _, sid, is_pad in u_rows:
        if not is_pad:
            lo_i = int(np.searchsorted(calendar, r_date))
            hi_i = int(np.searchsorted(calendar, until))
            col_i = int(np.searchsorted(all_ids, sid))
            mem_all[lo_i:hi_i, col_i] = True

    with torch.no_grad():
        # FIX 1: Compute strictly PIT r_mkt over mem_all[t] (NOT future active_ids union!)
        rt_all_t = torch.from_numpy(mats["ret_total"]).to(DEVICE)
        lr_all_t = torch.log1p(rt_all_t.clamp(min=-0.9999))
        mem_all_t = torch.from_numpy(mem_all).to(DEVICE)
        lr_pit_masked = torch.where(mem_all_t, lr_all_t, float("nan"))
        r_mkt_pit_1d = torch.nanmean(lr_pit_masked, dim=1, keepdim=True)  # (D_all, 1)
        del rt_all_t, lr_all_t, mem_all_t, lr_pit_masked, mem_all

        op = torch.from_numpy(mats["open"][:, act_cols]).to(DEVICE)
        hi = torch.from_numpy(mats["high"][:, act_cols]).to(DEVICE)
        lo = torch.from_numpy(mats["low"][:, act_cols]).to(DEVICE)
        cl = torch.from_numpy(mats["close"][:, act_cols]).to(DEVICE)
        vo = torch.from_numpy(mats["volume"][:, act_cols]).to(DEVICE)
        adj = torch.from_numpy(mats["adj_close"][:, act_cols]).to(DEVICE)
        rt = torch.from_numpy(mats["ret_total"][:, act_cols]).to(DEVICE)
        del mats
        D_, N_ = adj.shape
        nan_row = torch.full((1, N_), float("nan"), dtype=torch.float32, device=DEVICE)

        log_ret_raw = torch.log1p(rt.clamp(min=-0.9999))
        log_ret = log_ret_raw.clamp(-0.2231, 0.1823)
        moms = {
            n: torch.cat([torch.full((n, N_), float("nan"), dtype=torch.float32, device=DEVICE), adj[n:] / adj[:-n] - 1.0], dim=0)
            for n in (5, 10, 20, 60)
        }
        sma_means, _, adj_cnt = _gpu_rolling_stats(adj, (5, 10, 20, 60))
        ret_means, vol_stds, ret_cnt = _gpu_rolling_stats(log_ret_raw, (5, 20, 60))
        dist_smas = {n: adj / sma_means[n] - 1.0 for n in (5, 10, 20, 60)}
        rmax_20, rmin_20 = _gpu_rolling_extrema(adj, adj_cnt, 20)
        dist_high_20 = adj / rmax_20 - 1.0
        dist_low_20 = adj / rmin_20 - 1.0
        hl_range = (hi - lo) / (cl + 1e-8)
        close_open = cl / (op + 1e-8) - 1.0
        prev_cl = torch.cat([nan_row, cl[:-1]], dim=0)
        gap = (op / (prev_cl + 1e-8) - 1.0).clamp(-0.5, 0.5)
        diff = torch.cat([nan_row, adj[1:] - adj[:-1]], dim=0)
        up_m, _, _ = _gpu_rolling_stats(diff.clamp(min=0.0), (14,))
        dn_m, _, _ = _gpu_rolling_stats((-diff).clamp(min=0.0), (14,))
        rsi_14 = 100.0 * up_m[14] / (up_m[14] + dn_m[14] + 1e-12)
        vo_means, _, _ = _gpu_rolling_stats(vo, (20,))
        dv_raw = cl * vo
        dv_means, _, _ = _gpu_rolling_stats(dv_raw, (20,))
        vol_ratio_20 = vo / (vo_means[20] + 1e-9)
        log_dollar_volume_20 = torch.log1p(dv_means[20].clamp(min=0.0))

        dv_safe = torch.where(torch.isfinite(dv_raw), dv_raw.clamp(min=1.0), float("nan"))
        amihud_m, _, _ = _gpu_rolling_stats(log_ret_raw.abs() / (dv_safe / 1e6), (20,))
        amihud_20 = torch.log1p(amihud_m[20].clamp(min=0.0))
        log_vol = torch.where(torch.isfinite(vo), torch.log1p(vo.clamp(min=0.0)), float("nan"))
        corr_pv_20 = _gpu_rolling_corr_or_beta(adj, log_vol, 20, mode="corr")
        clv = ((cl - lo) - (hi - cl)) / (hi - lo + 1e-8)
        clv_vo_m, _, _ = _gpu_rolling_stats(clv * vo, (20,))
        cmf_20 = (clv_vo_m[20] / (vo_means[20] + 1e-8)).clamp(-1.0, 1.0)

        mom_120_20 = torch.cat([torch.full((120, N_), float("nan"), dtype=torch.float32, device=DEVICE), adj[100:-20] / adj[:-120] - 1.0], dim=0)
        mom_252_20 = torch.cat([torch.full((252, N_), float("nan"), dtype=torch.float32, device=DEVICE), adj[232:-20] / adj[:-252] - 1.0], dim=0)
        sharpe_60 = ret_means[60] / (vol_stds[60] + 1e-8)
        vol_ratio_5_60 = vol_stds[5] / (vol_stds[60] + 1e-8)

        # Strictly PIT r_mkt used here!
        r_mkt = r_mkt_pit_1d.expand_as(log_ret_raw)
        beta_60 = _gpu_rolling_corr_or_beta(log_ret_raw, r_mkt, 60, mode="beta")
        _, idio_stds, _ = _gpu_rolling_stats(log_ret_raw - beta_60 * r_mkt, (20,))
        idio_vol_20 = idio_stds[20]

        max_ret_20, _ = _gpu_rolling_extrema(log_ret_raw, ret_cnt, 20)
        skew_20 = _gpu_rolling_skew(log_ret, 20)
        hl_log_sq = torch.where(
            torch.isfinite(hi) & torch.isfinite(lo) & (lo > 0),
            torch.log((hi / lo.clamp(min=1e-6)).clamp(min=1.0)).pow(2),
            float("nan"),
        )
        pk_m, _, _ = _gpu_rolling_stats(hl_log_sq, (20,))
        parkinson_vol_20 = (pk_m[20] / (4.0 * math.log(2.0))).clamp(min=0.0).sqrt()
        gap_m, _, _ = _gpu_rolling_stats(gap, (20,))
        co_m, _, _ = _gpu_rolling_stats(close_open, (20,))
        overnight_vs_intraday_20 = gap_m[20] - co_m[20]

        feat_dict = {
            "log_ret": log_ret,
            "mom_5": moms[5], "mom_10": moms[10], "mom_20": moms[20], "mom_60": moms[60],
            "vol_5": vol_stds[5], "vol_20": vol_stds[20], "vol_60": vol_stds[60],
            "dist_sma_5": dist_smas[5], "dist_sma_10": dist_smas[10],
            "dist_sma_20": dist_smas[20], "dist_sma_60": dist_smas[60],
            "dist_high_20": dist_high_20, "dist_low_20": dist_low_20,
            "hl_range": hl_range, "close_open": close_open, "gap": gap,
            "rsi_14": rsi_14, "vol_ratio_20": vol_ratio_20,
            "log_dollar_volume_20": log_dollar_volume_20,
            "amihud_20": amihud_20, "corr_pv_20": corr_pv_20,
            "clv": clv, "cmf_20": cmf_20,
            "mom_120_20": mom_120_20, "mom_252_20": mom_252_20,
            "sharpe_60": sharpe_60, "vol_ratio_5_60": vol_ratio_5_60,
            "beta_60": beta_60, "idio_vol_20": idio_vol_20,
            "max_ret_20": max_ret_20, "skew_20": skew_20,
            "parkinson_vol_20": parkinson_vol_20,
            "overnight_vs_intraday_20": overnight_vs_intraday_20,
        }
        FEATURES = list(feat_dict.keys())
        X_gpu = torch.stack(list(feat_dict.values()), dim=-1)
        X_gpu = torch.where(torch.isinf(X_gpu), float("nan"), X_gpu)
        alive_prev = ~torch.isnan(prev_cl)
        Y_gpu = torch.where(alive_prev, rt, float("nan"))
        cut = max(0, first_idx - LOOKBACK)
        X_dense = X_gpu[cut:].cpu().numpy()
        Y_dense = Y_gpu[cut:].cpu().numpy()
        calendar = calendar[cut:]
        del op, hi, lo, cl, vo, adj, rt, X_gpu, Y_gpu, r_mkt_pit_1d
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    D_, N_, NF_ = X_dense.shape
    slots = np.full((D_, K), -1, dtype=np.int32)
    for r_date, until, slot, sid, is_pad in u_rows:
        if (not is_pad) and (r_date >= start_dt64):
            lo_i = int(np.searchsorted(calendar, r_date))
            hi_i = int(np.searchsorted(calendar, until))
            slots[lo_i:hi_i, slot] = int(np.searchsorted(active_ids, sid))

    # FIX 2: Build Point-in-Time 2D sector codes (D_, N_) strictly using valid_from <= date_t
    sectors_pit = np.full((D_, N_), 11, dtype=np.int8)
    id_to_col = {int(sid): idx for idx, sid in enumerate(active_ids)}
    h_sids = sec_hist["security_id"].to_numpy()
    h_vf = sec_hist["valid_from"].to_numpy().astype("datetime64[D]")
    h_sic = sec_hist["siccd"].to_list()
    uniq_h, st_i = np.unique(h_sids, return_index=True)
    en_i = np.append(st_i[1:], len(h_sids))
    for u_sid, s_i, e_i in zip(uniq_h, st_i, en_i):
        col = id_to_col.get(int(u_sid))
        if col is None:
            continue
        vf_arr = h_vf[s_i:e_i]
        sec_arr = np.array([sic_to_sector12_idx(x) for x in h_sic[s_i:e_i]], dtype=np.int8)
        pos = np.searchsorted(vf_arr, calendar, side="right") - 1
        ok_p = pos >= 0
        if ok_p.any():
            sectors_pit[ok_p, col] = sec_arr[pos[ok_p]]

    bad_day = np.isnan(X_dense).any(axis=2).astype(np.int32)
    bad_cs = np.vstack([np.zeros((1, N_), dtype=np.int32), np.cumsum(bad_day, axis=0)])
    decision_indices = np.where((slots[:, 0] >= 0) & (np.arange(D_) >= LOOKBACK))[0]

    cache = {
        "cfg_tag": cfg_tag,
        "calendar": calendar,
        "active_ids": active_ids,
        "FEATURES": FEATURES,
        "X_dense": X_dense,
        "Y_dense": Y_dense,
        "slots": slots,
        "bad_cs": bad_cs,
        "decision_indices": decision_indices,
        "sectors_pit": sectors_pit,
    }
    torch.save(cache, CACHE_FILE)
    print(f"[Build 3] {NF_} PIT features + PIT sectors done in {time.time()-t0:.0f}s | saved ({CACHE_FILE.stat().st_size/1e6:.0f} MB)")
    return cache


@torch.no_grad()
def cs_normalize(X, mem, mode=FEATURE_NORM, chunk=128):
    D_, N_, NF_ = X.shape
    out = torch.empty((D_, N_, NF_), dtype=torch.float16)
    for s in range(0, D_, chunk):
        e = min(D_, s + chunk)
        x = torch.from_numpy(X[s:e]).to(DEVICE)
        valid = ~torch.isnan(x)
        m = torch.from_numpy(mem[s:e]).to(DEVICE)
        use = valid & m[:, :, None]
        if mode == "rankgauss":
            ref = torch.sort(x.masked_fill(~use, float("inf")), dim=1).values.permute(0, 2, 1).contiguous()
            n_ref = use.sum(dim=1).float().clamp(min=2.0)[:, :, None]
            vals = torch.nan_to_num(x, nan=0.0).permute(0, 2, 1).contiguous()
            lo_c = torch.searchsorted(ref, vals, right=False).float()
            hi_c = torch.searchsorted(ref, vals, right=True).float()
            u = 0.5 * (lo_c + hi_c) / n_ref
            lo_b = 0.5 / n_ref
            u = torch.minimum(torch.maximum(u, lo_b), 1.0 - lo_b)
            z = (math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)).permute(0, 2, 1)
        else:
            xm = x.masked_fill(~use, float("nan"))
            med = torch.nanmedian(xm, dim=1, keepdim=True).values
            mad = torch.nanmedian((xm - med).abs(), dim=1, keepdim=True).values * 1.4826
            z = ((x - med) / mad.clamp(min=1e-8)).clamp(-FEATURE_CLIP, FEATURE_CLIP)
        z = torch.where(valid, z, torch.zeros_like(z))
        out[s:e] = z.half().cpu()
    return out


def build_market_features(X, mem, names):
    fi = {n: i for i, n in enumerate(names)}
    def col(n): return np.where(mem, X[:, :, fi[n]], np.nan)
    lr = col("log_ret")
    series = {
        "mkt_ret": np.nanmean(lr, axis=1),
        "disp": np.nanstd(lr, axis=1),
        "breadth": np.nanmean(np.where(np.isnan(lr), np.nan, (lr > 0).astype(np.float32)), axis=1),
        "vol20": np.nanmean(col("vol_20"), axis=1),
        "vratio": np.nanmean(col("vol_ratio_20"), axis=1),
        "mom20": np.nanmean(col("mom_20"), axis=1),
        "hl": np.nanmean(col("hl_range"), axis=1),
    }
    S = pd.DataFrame(series)
    feats = [S.rolling(w, min_periods=w).mean().shift(1).add_suffix(f"_{w}") for w in MKT_WINDOWS]
    M = pd.concat(feats, axis=1)
    mu = M.expanding(min_periods=60).mean().shift(1)
    sd = M.expanding(min_periods=60).std().shift(1)
    Mz = ((M - mu) / (sd + 1e-8)).clip(-5, 5).fillna(0.0)
    return Mz.values.astype(np.float32)


def setup_dataset(cache):
    t0 = time.time()
    X, Y, slots, features = cache["X_dense"], cache["Y_dense"], cache["slots"], cache["FEATURES"]
    D_, N_, NF_ = X.shape
    fi = {n: i for i, n in enumerate(features)}
    mem = np.zeros((D_, N_), dtype=bool)
    rr = np.repeat(np.arange(D_), slots.shape[1])
    cc = slots.reshape(-1)
    ok = cc >= 0
    mem[rr[ok], cc[ok]] = True

    nan_row = np.full((1, N_), np.nan, dtype=np.float32)
    sigma_raw = np.fmax(X[:, :, fi["vol_20"]], X[:, :, fi["vol_60"]])
    sigma_prev = np.vstack([nan_row, sigma_raw[:-1]])
    sigma_prev = np.where(np.isnan(sigma_prev), np.nan, np.maximum(sigma_prev, VOL_FLOOR)).astype(np.float32)
    beta_prev = np.vstack([nan_row, X[:-1, :, fi["beta_60"]]]).astype(np.float32)
    mom60_prev = np.vstack([nan_row, X[:-1, :, fi["mom_60"]]]).astype(np.float32)
    adv20_prev = np.vstack([nan_row, np.expm1(np.clip(X[:-1, :, fi["log_dollar_volume_20"]], 0.0, 28.0))]).astype(np.float32)

    one_p = 1.0 + Y.astype(np.float64)
    Y_raw_5d = np.full((D_, N_), np.nan, dtype=np.float32)
    if D_ > 5:
        Y_raw_5d[:-4] = (one_p[:-4] * one_p[1:-3] * one_p[2:-2] * one_p[3:-1] * one_p[4:] - 1.0).astype(np.float32)
    Y_risk_1d = np.where(np.isfinite(Y) & np.isfinite(sigma_prev), Y / sigma_prev, np.nan).astype(np.float32)
    Y_risk_5d = np.where(np.isfinite(Y_raw_5d) & np.isfinite(sigma_prev), Y_raw_5d / (sigma_prev * math.sqrt(5.0)), np.nan).astype(np.float32)

    M = build_market_features(X, mem, features)
    Xn = cs_normalize(X, mem)
    ds = SimpleNamespace(
        calendar=cache["calendar"],
        active_ids=cache["active_ids"],
        features=features,
        slots=slots,
        decision_indices=cache["decision_indices"],
        sectors_pit=cache["sectors_pit"],
        D=D_, N=N_, n_feat=NF_, m_dim=M.shape[1],
        Xn_g=Xn.to(DEVICE),
        Y_map={
            "raw_1d": torch.from_numpy(Y).to(DEVICE),
            "risk_1d": torch.from_numpy(Y_risk_1d).to(DEVICE),
            "raw_5d": torch.from_numpy(Y_raw_5d).to(DEVICE),
            "risk_5d": torch.from_numpy(Y_risk_5d).to(DEVICE),
        },
        sigma_prev=sigma_prev,
        beta_prev=beta_prev,
        mom60_prev=mom60_prev,
        adv20_prev=adv20_prev,
        slots_g=torch.from_numpy(slots).long().to(DEVICE),
        bad_cs_g=torch.from_numpy(cache["bad_cs"]).to(DEVICE),
        M_g=torch.from_numpy(M).to(DEVICE),
        look_off=torch.arange(-LOOKBACK, 0, device=DEVICE),
    )
    print(f"[Setup] {NF_} PIT features + PIT sectors + lagged risk in {time.time()-t0:.1f}s | X on {DEVICE}: {ds.Xn_g.numel()*2/1e9:.2f} GB")
    return ds


cache = build_or_load_dataset()
DS = setup_dataset(cache)
del cache
gc.collect()


# %%%% [5] markdown (1 lines)
## Cell 3 — Model (`HybridLstmTfm`), Losses, Purged Walk-Forward Folds & Trainer


# %%%% [6] code (377 lines)
def iter_batches(indices, target_key="raw_1d", eval_key="raw_1d", batch_size=BATCH_DATES, shuffle=False, sub_k=None):
    idx = np.array(indices, copy=True)
    if shuffle:
        np.random.shuffle(idx)
    Yt_g = DS.Y_map[target_key]
    Ye_g = DS.Y_map[eval_key]
    Y1_g = DS.Y_map["raw_1d"]
    for i in range(0, len(idx), batch_size):
        t_t = torch.as_tensor(idx[i : i + batch_size], dtype=torch.long, device=DEVICE)
        cols = DS.slots_g[t_t]
        if sub_k is not None and sub_k < cols.shape[1]:
            cols = cols[:, torch.randperm(cols.shape[1], device=DEVICE)[:sub_k]]
        safe = cols.clamp(min=0)
        real = cols >= 0
        miss = DS.bad_cs_g[t_t[:, None], safe] - DS.bad_cs_g[(t_t - LOOKBACK)[:, None], safe]
        mask = real & (miss <= MAX_MISSING)
        t_win = t_t[:, None, None] + DS.look_off[None, None, :]
        xw = DS.Xn_g[t_win, safe[:, :, None]].float().masked_fill(~mask[:, :, None, None], 0.0)
        yt = torch.where(real, Yt_g[t_t[:, None], safe], float("nan"))
        ye = torch.where(real, Ye_g[t_t[:, None], safe], float("nan"))
        y1 = torch.where(real, Y1_g[t_t[:, None], safe], float("nan"))
        yield {
            "x": xw, "mask": mask,
            "y_train": torch.nan_to_num(yt, nan=0.0), "y_train_mask": mask & ~torch.isnan(yt),
            "y_eval": torch.nan_to_num(ye, nan=0.0), "y_eval_mask": mask & ~torch.isnan(ye),
            "y_1d": torch.nan_to_num(y1, nan=0.0), "y_1d_mask": mask & ~torch.isnan(y1),
            "mkt": DS.M_g[t_t], "date_index": t_t, "cols": cols,
        }


class HybridLstmTfm(nn.Module):
    def __init__(self, n_features, m_dim, hidden=HIDDEN_DIM):
        super().__init__()
        self.gate = nn.Linear(m_dim, n_features)
        self.embed = nn.Sequential(nn.Linear(n_features, hidden), nn.GELU())
        self.lstm = nn.LSTM(hidden, hidden, num_layers=LSTM_LAYERS, batch_first=True,
                            dropout=DROPOUT if LSTM_LAYERS > 1 else 0.0)
        self.pool_proj = nn.Linear(2 * hidden, hidden)
        self.pool_ln = nn.LayerNorm(hidden)
        layer = nn.TransformerEncoderLayer(hidden, HEADS, dim_feedforward=hidden * 2, dropout=DROPOUT,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.tfm = nn.TransformerEncoder(layer, num_layers=TFM_LAYERS, enable_nested_tensor=False)
        self.out_ln = nn.LayerNorm(hidden)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(hidden, 1))

    def forward(self, x, mask, mkt, return_alpha=False):
        B, K_, L_, F_ = x.shape
        alpha = F_ * torch.softmax(self.gate(mkt) / GATE_TEMP, dim=-1)
        x = x * alpha[:, None, None, :]
        h_all, _ = self.lstm(self.embed(x).reshape(B * K_, L_, -1))
        last = h_all[:, -1, :]
        att = torch.softmax((h_all * last[:, None, :]).sum(-1) / math.sqrt(h_all.shape[-1]), dim=1)
        pooled = (att[:, :, None] * h_all).sum(1)
        e = self.pool_ln(self.pool_proj(torch.cat([last, pooled], dim=-1)))
        tokens = e.reshape(B, K_, -1)
        pad = ~mask
        empty = pad.all(dim=1)
        if empty.any():
            pad = pad.clone()
            pad[empty, 0] = False
        z = self.out_ln(self.tfm(tokens, src_key_padding_mask=pad))
        scores = self.head(torch.cat([tokens, z], dim=-1)).squeeze(-1).masked_fill(~mask, 0.0)
        return (scores, alpha) if return_alpha else scores


def masked_corr(a, b, m):
    mf = m.float()
    n = mf.sum(1, keepdim=True).clamp(min=1.0)
    a = (a - (a * mf).sum(1, keepdim=True) / n) * mf
    b = (b - (b * mf).sum(1, keepdim=True) / n) * mf
    return (a * b).sum(1) / (torch.sqrt((a * a).sum(1) + 1e-12) * torch.sqrt((b * b).sum(1) + 1e-12))


def masked_rank(x, m):
    xf = x.float().masked_fill(~m, float("-inf"))
    rank = xf.argsort(dim=1).argsort(dim=1).float()
    return rank - (~m).sum(1, keepdim=True).float()


def soft_rank(p, m, tau=SOFT_TAU):
    mf = m.float()
    n = mf.sum(1, keepdim=True).clamp(min=2.0)
    mu = (p * mf).sum(1, keepdim=True) / n
    sd = torch.sqrt((((p - mu) * mf) ** 2).sum(1, keepdim=True) / (n - 1) + 1e-8)
    z = (p - mu) / sd
    diff = (z.unsqueeze(2) - z.unsqueeze(1)) / tau
    return (torch.sigmoid(diff) * mf.unsqueeze(1)).sum(2) - 0.5


def compute_spearman_loss(scores, y, valid, w):
    wt = w * (valid.sum(1) >= MIN_STOCKS).float()
    if float(wt.sum()) <= 0:
        return scores.sum() * 0.0
    target_r = torch.where(valid, masked_rank(y, valid), torch.zeros_like(y))
    per_day = 1.0 - masked_corr(soft_rank(scores, valid), target_r, valid)
    return (per_day * wt).sum() / wt.sum()


def daily_rank_ic(scores, labels, valid):
    ic = masked_corr(masked_rank(scores, valid), masked_rank(labels, valid), valid)
    return ic[valid.sum(1) >= MIN_STOCKS]


def daily_tail_ic(scores, labels, valid, q=TAIL_Q):
    n = valid.sum(1, keepdim=True).float().clamp(min=1.0)
    pct = (masked_rank(scores, valid) + 0.5) / n
    tail_mask = valid & ((pct >= 1.0 - q) | (pct <= q))
    tic = masked_corr(masked_rank(scores, tail_mask), masked_rank(labels, tail_mask), tail_mask)
    ok = (valid.sum(1) >= MIN_STOCKS) & (tail_mask.sum(1) >= 6)
    return tic[ok]


def build_walk_forward_folds(decision_idx, cal, purge=2):
    d_dates = cal[decision_idx]
    t0 = int(np.searchsorted(d_dates, np.datetime64(TEST_START, "D")))
    t1 = int(np.searchsorted(d_dates, np.datetime64(TEST_END, "D"), side="right"))
    folds = []
    for i, test_pos in enumerate(np.array_split(np.arange(t0, t1), N_FOLDS), 1):
        if len(test_pos) == 0:
            continue
        hist_end = max(0, int(test_pos[0]) - purge - EMBARGO)
        val_start = max(0, hist_end - VAL_DAYS)
        train_end = max(0, val_start - purge)
        folds.append({
            "name": f"fold_{i:02d}",
            "train": decision_idx[:train_end],
            "val": decision_idx[val_start:hist_end],
            "test": decision_idx[test_pos],
        })
    return folds


def make_day_weights(train_idx):
    w = torch.ones(DS.D, device=DEVICE)
    if TIME_DECAY_HALFLIFE:
        age = torch.as_tensor(train_idx[-1] - train_idx, dtype=torch.float32, device=DEVICE)
        w[torch.as_tensor(train_idx, dtype=torch.long, device=DEVICE)] = 0.5 ** (age / TIME_DECAY_HALFLIFE)
    return w


@torch.no_grad()
def eval_metrics(model, indices, cfg):
    model.eval()
    ics, tics = [], []
    for b in iter_batches(indices, cfg["target"], cfg["eval_target"], BATCH_DATES):
        with torch.amp.autocast("cuda", enabled=USE_AMP):
            sc = model(b["x"], b["mask"], b["mkt"])
        scf = sc.float()
        ics.append(daily_rank_ic(scf, b["y_eval"], b["y_eval_mask"]))
        tics.append(daily_tail_ic(scf, b["y_eval"], b["y_eval_mask"], q=TAIL_Q))
    ics = torch.cat(ics) if ics else torch.empty(0)
    tics = torch.cat(tics) if tics else torch.empty(0)
    ic_m = float(ics.mean()) if len(ics) else -1.0
    tic_m = float(tics.mean()) if len(tics) else -1.0
    return ic_m, tic_m, ic_m + TAIL_IC_LAMBDA * tic_m


def train_one(fold, cfg, seed, day_w):
    seed_all(seed)
    model = HybridLstmTfm(DS.n_feat, DS.m_dim).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2, min_lr=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    best_score, best_ic, best_tic = -np.inf, -np.inf, -np.inf
    best_state, best_ep, wait, hist = None, 0, 0, []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        tot, nb = torch.zeros((), device=DEVICE), 0
        for b in iter_batches(fold["train"], cfg["target"], cfg["eval_target"], BATCH_DATES, shuffle=True, sub_k=TRAIN_SUBSAMPLE):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                scores = model(b["x"], b["mask"], b["mkt"])
            loss = compute_spearman_loss(scores.float(), b["y_train"], b["y_train_mask"], day_w[b["date_index"]])
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot += loss.detach()
            nb += 1
        val_ic, val_tic, val_score = eval_metrics(model, fold["val"], cfg)
        hist.append(dict(epoch=epoch, train_loss=float(tot) / max(nb, 1),
                         val_ic=val_ic, val_tail_ic=val_tic, val_score=val_score, lr=opt.param_groups[0]["lr"]))
        sched.step(val_score)
        if val_score > best_score:
            best_score, best_ic, best_tic, best_ep, wait = val_score, val_ic, val_tic, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_ic, best_tic, best_score, best_ep, hist


@torch.no_grad()
def predict_with_alpha(model, indices, cfg):
    model.eval()
    S, M_, Y1, YM1, YE, YME, T, A = [], [], [], [], [], [], [], []
    for b in iter_batches(indices, cfg["target"], cfg["eval_target"], BATCH_DATES):
        with torch.amp.autocast("cuda", enabled=USE_AMP):
            sc, al = model(b["x"], b["mask"], b["mkt"], return_alpha=True)
        S.append(sc.float().cpu()); M_.append(b["mask"].cpu())
        Y1.append(b["y_1d"].cpu()); YM1.append(b["y_1d_mask"].cpu())
        YE.append(b["y_eval"].cpu()); YME.append(b["y_eval_mask"].cpu())
        T.append(b["date_index"].cpu()); A.append(al.float().cpu())
    return (torch.cat(S), torch.cat(M_), torch.cat(Y1), torch.cat(YM1),
            torch.cat(YE), torch.cat(YME), torch.cat(T).numpy(), torch.cat(A).numpy())


def zs(s, m):
    mf = m.float()
    n = mf.sum(1, keepdim=True).clamp(min=1.0)
    mu = (s * mf).sum(1, keepdim=True) / n
    sd = torch.sqrt((((s - mu) * mf) ** 2).sum(1, keepdim=True) / n + 1e-8)
    return (s - mu) / sd * mf


def save_checkpoint(model, path: Path, meta: dict) -> None:
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "arch": {
            "n_features": DS.n_feat,
            "m_dim": DS.m_dim,
            "hidden": HIDDEN_DIM,
            "lstm_layers": LSTM_LAYERS,
            "tfm_layers": TFM_LAYERS,
            "heads": HEADS,
            "dropout": DROPOUT,
            "gate_temp": GATE_TEMP,
        },
        "data_cfg": {
            "features": list(DS.features),
            "mkt_windows": list(MKT_WINDOWS),
            "lookback": LOOKBACK,
            "feature_norm": FEATURE_NORM,
            "feature_clip": FEATURE_CLIP,
            "vol_floor": VOL_FLOOR,
            "sector12_names": list(SECTOR12_NAMES),
        },
        "meta": meta,
    }
    torch.save(payload, path)


def run_experiment(name):
    cfg = EXPERIMENTS[name]
    folds = build_walk_forward_folds(DS.decision_indices, DS.calendar, purge=cfg["purge"])
    print(f"\n==================== {name.upper()} (target={cfg['target']}, eval={cfg['eval_target']}, purge={cfg['purge']}) ====================")
    frames, alpha_frames = [], []
    for f in folds:
        path = OUT_DIR / f"preds_{name}_{f['name']}.parquet"
        apath = OUT_DIR / f"alpha_{name}_{f['name']}.parquet"
        ckpt0 = CKPT_DIR / f"model_{name}_{f['name']}_seed{SEED}.pt"
        if RESUME and path.exists() and ckpt0.exists():
            frames.append(pd.read_parquet(path))
            if apath.exists():
                alpha_frames.append(pd.read_parquet(apath))
            print(f"  {f['name']} resumed from disk (preds + ckpt)")
            continue
        t_f = time.time()
        day_w = make_day_weights(f["train"])
        acc, alpha_acc, val_ics, val_tics, eps, hist0 = None, None, [], [], [], None
        for s in range(N_SEEDS):
            seed_s = SEED + s
            model, v_ic, v_tic, _, ep, hist = train_one(f, cfg, seed_s, day_w)
            if s == 0:
                hist0 = hist
            save_checkpoint(
                model,
                CKPT_DIR / f"model_{name}_{f['name']}_seed{seed_s}.pt",
                meta={
                    "exp_name": name,
                    "fold": f["name"],
                    "seed": seed_s,
                    "cfg": cfg,
                    "val_ic": float(v_ic),
                    "val_tail_ic": float(v_tic),
                    "best_epoch": int(ep),
                    "train_start": str(DS.calendar[f["train"][0]]),
                    "train_end": str(DS.calendar[f["train"][-1]]),
                    "val_start": str(DS.calendar[f["val"][0]]),
                    "val_end": str(DS.calendar[f["val"][-1]]),
                    "test_start": str(DS.calendar[f["test"][0]]),
                    "test_end": str(DS.calendar[f["test"][-1]]),
                },
            )
            sc, m, y1, ym1, ye, yme, t_idx, al = predict_with_alpha(model, f["test"], cfg)
            sc_z = zs(sc, m)
            acc = sc_z if acc is None else acc + sc_z
            alpha_acc = al if alpha_acc is None else alpha_acc + al
            val_ics.append(v_ic); val_tics.append(v_tic); eps.append(ep)
            del model
            if USE_AMP:
                torch.cuda.empty_cache()
        acc /= N_SEEDS
        alpha_acc /= N_SEEDS
        test_ic = float(daily_rank_ic(acc, ye, yme).mean())
        test_tic = float(daily_tail_ic(acc, ye, yme, q=TAIL_Q).mean())
        mm, yy, yym = m.numpy(), y1.numpy(), ym1.numpy()
        rows, sl = np.nonzero(mm)
        t_rows = t_idx[rows]
        df = pd.DataFrame({
            "date": DS.calendar[t_rows],
            "security_id": DS.active_ids[DS.slots[t_rows, sl]],
            "score": acc.numpy()[rows, sl],
            "label": np.where(yym[rows, sl], yy[rows, sl], np.nan),
            "fold": f["name"],
        })
        df.to_parquet(path, index=False)
        adf = pd.DataFrame(alpha_acc, columns=DS.features)
        adf.insert(0, "date", DS.calendar[t_idx])
        adf.to_parquet(apath, index=False)
        json.dump(hist0, open(OUT_DIR / f"hist_{name}_{f['name']}.json", "w"))
        frames.append(df)
        alpha_frames.append(adf)
        print(
            f"  {f['name']} ({DS.calendar[f['test'][0]]}..{DS.calendar[f['test'][-1]]}) | "
            f"val[IC={np.mean(val_ics):+.4f}, Tail={np.mean(val_tics):+.4f}] | "
            f"test[IC={test_ic:+.4f}, Tail={test_tic:+.4f}] | ep={eps} | {time.time()-t_f:.0f}s"
        )

    preds = pd.concat(frames, ignore_index=True)
    preds.to_parquet(OUT_DIR / f"predictions_{name}.parquet", index=False)
    alpha_df = pd.concat(alpha_frames, ignore_index=True) if alpha_frames else None
    if alpha_df is not None:
        alpha_df["date"] = pd.to_datetime(alpha_df["date"])
        alpha_df = alpha_df.sort_values("date").drop_duplicates("date").set_index("date")
        alpha_df.to_parquet(OUT_DIR / f"gate_alpha_{name}.parquet")
    return preds, alpha_df, folds


def train_and_save_final_prod_model(name: str) -> Path:
    """Train final production model on all history through TEST_END (purged last VAL_DAYS val) for local inference."""
    cfg = EXPERIMENTS[name]
    out_ckpt = CKPT_DIR / f"final_model_{name}.pt"
    if RESUME and out_ckpt.exists():
        print(f"  [Final Prod] {out_ckpt.name} already exists — resumed.")
        return out_ckpt
    t0 = time.time()
    d_dates = DS.calendar[DS.decision_indices]
    t1 = int(np.searchsorted(d_dates, np.datetime64(TEST_END, "D"), side="right"))
    hist_end = max(0, t1 - cfg["purge"])
    val_start = max(0, hist_end - VAL_DAYS)
    train_end = max(0, val_start - cfg["purge"])
    prod_fold = {
        "name": "final_prod",
        "train": DS.decision_indices[:train_end],
        "val": DS.decision_indices[val_start:hist_end],
    }
    day_w = make_day_weights(prod_fold["train"])
    model, v_ic, v_tic, _, ep, _ = train_one(prod_fold, cfg, SEED, day_w)
    save_checkpoint(
        model,
        out_ckpt,
        meta={
            "exp_name": name,
            "fold": "final_prod",
            "seed": SEED,
            "cfg": cfg,
            "val_ic": float(v_ic),
            "val_tail_ic": float(v_tic),
            "best_epoch": int(ep),
            "train_start": str(DS.calendar[prod_fold["train"][0]]),
            "train_end": str(DS.calendar[prod_fold["train"][-1]]),
            "val_start": str(DS.calendar[prod_fold["val"][0]]),
            "val_end": str(DS.calendar[prod_fold["val"][-1]]),
        },
    )
    del model
    if USE_AMP:
        torch.cuda.empty_cache()
    print(f"  [Final Prod] Saved {out_ckpt.name} | val[IC={v_ic:+.4f}, Tail={v_tic:+.4f}] | ep={ep} | {time.time()-t0:.0f}s")
    return out_ckpt


# %%%% [7] markdown (1 lines)
## Cell 4 — Run 14-Fold Purged Walk-Forward Training (`raw_t1`, `risk_t1`, `risk_t5`)


# %%%% [8] code (24 lines)
PREDS_MAP = {}
ALPHA_MAP = {}
FINAL_CKPTS = {}
for exp_name in RUN:
    preds_df, alpha_df, _ = run_experiment(exp_name)
    PREDS_MAP[exp_name] = preds_df
    ALPHA_MAP[exp_name] = alpha_df
    FINAL_CKPTS[exp_name] = str(train_and_save_final_prod_model(exp_name))

manifest = {
    "out_dir": str(OUT_DIR),
    "ckpt_dir": str(CKPT_DIR),
    "cache_file": str(CACHE_FILE),
    "final_models": FINAL_CKPTS,
    "fold_models": {
        exp_name: sorted(str(p) for p in CKPT_DIR.glob(f"model_{exp_name}_fold_*.pt"))
        for exp_name in RUN
    },
    "experiments": EXPERIMENTS,
}
manifest_path = CKPT_DIR / "inference_manifest.json"
manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"\n[Train Complete] Predictions & checkpoints saved to {OUT_DIR}")
print(f"[Manifest] {manifest_path}")


# %%%% [9] markdown (1 lines)
## Cell 5 — Leak-Free Portfolio Construction, Fixed ADMM-L1, Metrics & Charts


# %%%% [10] code (262 lines)
def backtest_weights_daily_fixed(
    W: np.ndarray,
    r1d: np.ndarray,
    dates: pd.DatetimeIndex,
    cost_bps: float = 2.0,
    borrow_ann: float = 0.005,
    adv20_np: np.ndarray | None = None,
    sigma_np: np.ndarray | None = None,
    impact_eta: float = 0.10,
    book_size: float = BOOK_SIZE,
    inception_zero_trade: bool = False,
) -> dict[str, pd.Series]:
    W_c = np.nan_to_num(W, nan=0.0).astype(np.float64)
    R = np.nan_to_num(r1d, nan=0.0).astype(np.float64)
    gross = np.einsum("ij,ij->i", W_c, R)

    drifted = np.zeros_like(W_c)
    if len(W_c) > 1:
        denom = np.maximum(1.0 + gross[:-1], 1e-6)[:, None]
        drifted[1:] = (W_c[:-1] * (1.0 + R[:-1])) / denom

    delta_w = np.abs(W_c - drifted)
    if inception_zero_trade and len(delta_w) > 0:
        delta_w[0] = 0.0  # FIX: zeroes both linear TC and market impact at t=0
    traded = delta_w.sum(axis=1)

    tc_linear = traded * (cost_bps / 1e4)
    net = gross - tc_linear
    borrow = np.maximum(-W_c, 0.0).sum(axis=1) * (borrow_ann / ANN_DAYS)

    impact = np.zeros_like(gross)
    if adv20_np is not None and sigma_np is not None:
        ADV = np.maximum(np.nan_to_num(adv20_np, nan=50e6), 1e6)
        SIG = np.clip(np.nan_to_num(sigma_np, nan=0.02), 0.005, 0.25)
        part = np.minimum((delta_w * book_size) / ADV, 1.0)
        impact = (delta_w * impact_eta * SIG * np.sqrt(part)).sum(axis=1)

    return {
        "gross": pd.Series(gross, index=dates),
        "net": pd.Series(net, index=dates),
        "net_allin": pd.Series(gross - tc_linear - borrow - impact, index=dates),
        "traded": pd.Series(traded, index=dates),
    }


def prep_mats_pit(preds: pd.DataFrame):
    # FIX: Never dropna on label! Filter only on score (known at t-1).
    df = preds.dropna(subset=["score"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    sc = df.pivot(index="date", columns="security_id", values="score")
    rt = df.pivot(index="date", columns="security_id", values="label")
    keep = sc.notna().sum(axis=1) >= MIN_STOCKS
    sc, rt = sc.loc[keep], rt.loc[keep]
    act = sc.notna()
    r_clean = rt.where(act).fillna(0.0)

    d_idx = np.searchsorted(DS.calendar, sc.index.to_numpy().astype("datetime64[D]"))
    c_idx = np.searchsorted(DS.active_ids, sc.columns.to_numpy(dtype=np.int64))
    sig = pd.DataFrame(DS.sigma_prev[np.ix_(d_idx, c_idx)], index=sc.index, columns=sc.columns)
    bet = pd.DataFrame(DS.beta_prev[np.ix_(d_idx, c_idx)], index=sc.index, columns=sc.columns)
    adv = pd.DataFrame(DS.adv20_prev[np.ix_(d_idx, c_idx)], index=sc.index, columns=sc.columns).clip(lower=1e6)
    sec_pit = DS.sectors_pit[np.ix_(d_idx, c_idx)]  # (T, N) int8 strictly PIT
    sig_fill = sig.T.fillna(sig.median(axis=1)).T.fillna(0.02).clip(lower=VOL_FLOOR)
    return sc, r_clean, act, sig_fill, bet, adv, sec_pit


def xs_zscore(sc: pd.DataFrame) -> pd.DataFrame:
    mu = sc.mean(axis=1)
    sd = sc.std(axis=1).replace(0.0, np.nan)
    return sc.sub(mu, axis=0).div(sd, axis=0)


def causal_ema_panel(sc: pd.DataFrame, span: int = 3) -> pd.DataFrame:
    return sc.ewm(span=span, adjust=False, min_periods=1).mean().where(sc.notna())


def solve_admm_tail_l1_pit(
    score_df: pd.DataFrame,
    sigma_np: np.ndarray,
    beta_np: np.ndarray,
    sec_pit_2d: np.ndarray,
    r1_np: np.ndarray,
    adv_np: np.ndarray | None = None,
    tail_deadzone: float = 0.80,
    base_gross: float = 1.80,
    l1_cost_bps: float = 4.0,
    ic_daily: float = 0.025,
    max_single_w: float = 0.025,
    max_gross: float = 2.00,
    max_adv_frac: float = 0.05,
    n_admm_iters: int = 24,
) -> np.ndarray:
    S_raw = score_df.to_numpy(dtype=np.float64)
    T, N = S_raw.shape
    K_sec = len(SECTOR12_NAMES)
    l1_cost = l1_cost_bps / 1e4
    max_dw_mat = (max_adv_frac * np.maximum(np.nan_to_num(adv_np, nan=50e6), 1e6)) / BOOK_SIZE if adv_np is not None else None

    W = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        if t > 0:
            gp = float(np.dot(W[t - 1], r1_np[t - 1]))
            w_dr_full = W[t - 1] * (1.0 + r1_np[t - 1]) / max(1.0 + gp, 0.25)
        else:
            w_dr_full = np.zeros(N, dtype=np.float64)

        sc_t = S_raw[t]
        act = np.isfinite(sc_t)
        n_act = int(act.sum())
        if n_act < 20:
            W[t] = w_dr_full  # FIX: hold drifted positions instead of liquidating to 0
            continue

        z_sc = sc_t[act]
        sd_z = float(np.std(z_sc))
        if sd_z < 1e-12:
            W[t] = w_dr_full
            continue
        z_sc = (z_sc - float(np.mean(z_sc))) / sd_z
        if tail_deadzone > 0.0:
            ts = np.sign(z_sc) * np.maximum(np.abs(z_sc) - tail_deadzone, 0.0)
            ts_sd = float(np.std(ts))
            if ts_sd > 1e-12:
                ts = (ts - float(np.mean(ts))) / ts_sd
        else:
            ts = z_sc

        sig = np.clip(np.nan_to_num(sigma_np[t, act], nan=0.02), 0.005, 0.20)
        alpha = ic_daily * sig * ts
        gam_t = max(ic_daily * float(np.sum(np.abs(ts) / sig)) / max(base_gross, 0.15), 1.0)
        beta = np.nan_to_num(beta_np[t, act], nan=1.0)
        w0 = w_dr_full[act]

        s_t_act = sec_pit_2d[t, act]
        Sa = np.zeros((K_sec, n_act), dtype=np.float64)
        Sa[s_t_act, np.arange(n_act)] = 1.0
        non_empty = Sa.sum(axis=1) > 0
        vz = (sig - sig.mean()) / max(float(sig.std()), 1e-6)
        C = np.vstack([Sa[non_empty], (beta - beta.mean()).reshape(1, -1), vz.reshape(1, -1)])
        K_c = C.shape[0]

        diag_q = gam_t * (sig ** 2)
        rho = max(float(np.median(diag_q)) * 1.5, 1e-3)
        inv_D = 1.0 / (diag_q + rho)
        M = (C * inv_D[None, :]) @ C.T
        M[np.arange(K_c), np.arange(K_c)] += 1e-10
        L_chol = np.linalg.cholesky(M)

        lo = np.full(n_act, -max_single_w, dtype=np.float64)
        hi = np.full(n_act, max_single_w, dtype=np.float64)
        if max_dw_mat is not None and t > 0:
            mdw = max_dw_mat[t, act]
            lo = np.maximum(lo, w0 - mdw)
            hi = np.minimum(hi, w0 + mdw)

        w_cur = np.clip(w0, lo, hi)
        z_cur = w_cur.copy()
        u_cur = np.zeros(n_act, dtype=np.float64)
        kappa = l1_cost / rho
        for _ in range(n_admm_iters):
            v = inv_D * (alpha + rho * (z_cur - u_cur))
            lam_eq = np.linalg.solve(L_chol.T, np.linalg.solve(L_chol, C @ v))
            w_cur = v - inv_D * (C.T @ lam_eq)
            d_tmp = w_cur + u_cur - w0
            z_cur = np.clip(w0 + np.sign(d_tmp) * np.maximum(np.abs(d_tmp) - kappa, 0.0), lo, hi)
            u_cur = u_cur + w_cur - z_cur

        g_cur = float(np.abs(z_cur).sum())
        if g_cur > max_gross:
            z_cur *= max_gross / g_cur
        W[t, act] = z_cur
    return W


def evaluate_suite():
    # Align all 3 models on raw_t1 dates/stocks (PIT, no label dropna)
    sc_raw, r_df, act, sig_df, bet_df, adv_df, sec_pit = prep_mats_pit(PREDS_MAP["raw_t1"])
    sc_r1 = prep_mats_pit(PREDS_MAP["risk_t1"])[0].reindex_like(sc_raw)
    sc_r5 = prep_mats_pit(PREDS_MAP["risk_t5"])[0].reindex_like(sc_raw)

    z_raw, z_r1, z_r5 = xs_zscore(sc_raw), xs_zscore(sc_r1), xs_zscore(sc_r5)
    z_ew3 = xs_zscore((z_raw + z_r1 + z_r5) / 3.0)
    z_all3_ema3 = xs_zscore(causal_ema_panel(z_ew3, span=3))

    r1_np = r_df.to_numpy(dtype=np.float64)
    sig_np = sig_df.to_numpy(dtype=np.float64)
    bet_np = bet_df.to_numpy(dtype=np.float64)
    adv_np = adv_df.to_numpy(dtype=np.float64)

    portfolios = {
        "ADMM_All3Sm_L1_3bp": solve_admm_tail_l1_pit(z_all3_ema3, sig_np, bet_np, sec_pit, r1_np, adv_np, l1_cost_bps=3.0),
        "ADMM_All3Sm_L1_4bp": solve_admm_tail_l1_pit(z_all3_ema3, sig_np, bet_np, sec_pit, r1_np, adv_np, l1_cost_bps=4.0),
        "ADMM_All3Sm_L1_5bp": solve_admm_tail_l1_pit(z_all3_ema3, sig_np, bet_np, sec_pit, r1_np, adv_np, l1_cost_bps=5.0),
        "ADMM_EW3_L1_4bp": solve_admm_tail_l1_pit(z_ew3, sig_np, bet_np, sec_pit, r1_np, adv_np, l1_cost_bps=4.0),
        "ADMM_risk_t5_L1_5bp": solve_admm_tail_l1_pit(z_r5, sig_np, bet_np, sec_pit, r1_np, adv_np, l1_cost_bps=5.0),
    }

    def _sh(s):
        x = s.iloc[WARMUP_DAYS:]
        return float(x.mean() / (x.std(ddof=1) + 1e-12) * math.sqrt(ANN_DAYS))

    def _cagr(s):
        x = s.iloc[WARMUP_DAYS:]
        nav = (1.0 + x).cumprod()
        return float((nav.iloc[-1] ** (ANN_DAYS / len(x)) - 1.0) * 100.0) if nav.iloc[-1] > 0 else -100.0

    def _mdd(s):
        x = s.iloc[WARMUP_DAYS:]
        nav = (1.0 + x).cumprod()
        return float(-(nav / nav.cummax() - 1.0).min() * 100.0)

    rows, ser2, ser5 = {}, {}, {}
    for nm, W in portfolios.items():
        bt0 = backtest_weights_daily_fixed(W, r1_np, sc_raw.index, cost_bps=0.0, adv20_np=adv_np, sigma_np=sig_np)
        bt2 = backtest_weights_daily_fixed(W, r1_np, sc_raw.index, cost_bps=2.0, adv20_np=adv_np, sigma_np=sig_np)
        bt5 = backtest_weights_daily_fixed(W, r1_np, sc_raw.index, cost_bps=5.0, adv20_np=adv_np, sigma_np=sig_np)
        sh_g, sh_5 = _sh(bt0["gross"]), _sh(bt5["net"])
        be_bps = sh_g / max((sh_g - sh_5) / 5.0, 1e-6) if sh_g > 0 else 0.0
        rows[nm] = {
            "Gross_Sh": sh_g,
            "Net2_Sh": _sh(bt2["net"]),
            "Net5_Sh": sh_5,
            "AllIn2_Sh": _sh(bt2["net_allin"]),
            "AllIn5_Sh": _sh(bt5["net_allin"]),
            "CAGR2(%)": _cagr(bt2["net"]),
            "CAGR5(%)": _cagr(bt5["net"]),
            "MDD2(%)": _mdd(bt2["net"]),
            "MDD5(%)": _mdd(bt5["net"]),
            "Turn1W(%/d)": float(bt2["traded"].iloc[WARMUP_DAYS:].mean() * 50.0),
            "BE(bps)": be_bps,
        }
        ser2[nm] = bt2["net"].iloc[WARMUP_DAYS:]
        ser5[nm] = bt5["net"].iloc[WARMUP_DAYS:]

    summary_df = pd.DataFrame(rows).T
    summary_df.to_csv(OUT_DIR / "summary_fixed_pit.csv")
    print("\n================ LEAK-FREE FIXED SUMMARY (OOS 2011–2024) ================")
    print(summary_df.round(3).to_string())

    # Plot Cumulative Net PnL (@2bps & @5bps) + Underwater Drawdown
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.3, 0.9]})
    for nm in portfolios:
        n2 = (1.0 + ser2[nm]).cumprod()
        n5 = (1.0 + ser5[nm]).cumprod()
        dd2 = (n2 / n2.cummax() - 1.0) * 100.0
        m = rows[nm]
        axes[0].plot(n2.index, (n2 - 1.0) * 100.0, lw=1.8, label=f"{nm} | Sh2={m['Net2_Sh']:.2f}, CAGR={m['CAGR2(%)']:.1f}%, MDD={m['MDD2(%)']:.1f}%")
        axes[1].plot(n5.index, (n5 - 1.0) * 100.0, lw=1.8, label=f"{nm} | Sh5={m['Net5_Sh']:.2f}, Tvr={m['Turn1W(%/d)']:.1f}%/d")
        axes[2].plot(dd2.index, dd2.values, lw=1.4, label=nm)
    axes[0].set_title("v27 Fully Retrained Leak-Free PIT — Cumulative Net Return @ 2 bps (OOS 2011–2024)")
    axes[0].set_ylabel("Compounded Return (%)"); axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=8.5)
    axes[1].set_title("Cumulative Net Return @ 5 bps (OOS 2011–2024)")
    axes[1].set_ylabel("Compounded Return (%)"); axes[1].grid(True, alpha=0.3); axes[1].legend(fontsize=8.5)
    axes[2].set_title("Underwater Drawdown @ 2 bps (%)")
    axes[2].set_ylabel("Drawdown (%)"); axes[2].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "pnl_and_drawdown_fixed_pit.png", dpi=150)
    plt.show()
    return summary_df


summary_df = evaluate_suite()


# %%%% [11] markdown (1 lines)
## Cell 6 — Local Prediction Helper (Load Saved `final_model_*.pt` on Mac CPU / MPS / CUDA)


# %%%% [12] code (25 lines)
# @title
def load_saved_model(ckpt_path: str | Path, device: str | torch.device | None = None):
    """Load any saved fold or final_model_*.pt checkpoint for local inference."""
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    device = torch.device(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ckpt["arch"]
    model = HybridLstmTfm(n_features=a["n_features"], m_dim=a["m_dim"], hidden=a["hidden"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["data_cfg"], ckpt["meta"], device


# Smoke check: verify final_model_risk_t5.pt reloads cleanly on CPU for local inference
_sample_ckpt = CKPT_DIR / "final_model_risk_t5.pt"
if _sample_ckpt.exists():
    _m, _dcfg, _meta, _dev = load_saved_model(_sample_ckpt, device="cpu")
    print(f"[Local Reload OK] {_sample_ckpt.name} | features={len(_dcfg['features'])} | val_ic={_meta['val_ic']:+.4f} | train={_meta['train_start']}..{_meta['train_end']}")
    del _m


# %%%% [13] markdown (3 lines)
## Cell 7 — Complete 24 Baseline Sleeves, Cost-Resilient ADMM/ERC Engine & Institutional Metrics

Self-contained portfolio construction and institutional evaluation engine (zero lookahead, `$20M` book, `2010` causal warmup, strict OOS `2011-01-03..2024-12-31`). Works both immediately after Cells 1–4 in Colab or standalone from saved `OUT_DIR` / `outputs/v27_fixed` artifacts.

# %%%% [14] code (577 lines)
from scipy.optimize import minimize as _sp_minimize
from scipy.stats import norm as _sp_norm


# ---------------------------------------------------------------------------
# 1. Self-Contained Data & FF6 Loader (works inline after Cells 1-4 or standalone)
# ---------------------------------------------------------------------------
def _load_eval_context():
    """Load aligned PIT predictions, lagged risk matrices, 2D PIT sectors, and FF6 factors."""
    g = globals()
    out_dir = Path(g["OUT_DIR"]) if "OUT_DIR" in g and Path(g["OUT_DIR"]).exists() else Path("outputs/v27_fixed")
    if not (out_dir / "predictions_raw_t1.parquet").exists() and Path("outputs/v27_fixed/predictions_raw_t1.parquet").exists():
        out_dir = Path("outputs/v27_fixed")

    wh_path = Path(g["WAREHOUSE"]) if "WAREHOUSE" in g and Path(g["WAREHOUSE"]).exists() else Path("data/warehouse/russell1000.duckdb")

    exps = ("raw_t1", "risk_t1", "risk_t5")
    if "PREDS_MAP" in g and all(e in g["PREDS_MAP"] for e in exps):
        preds_map = g["PREDS_MAP"]
    else:
        preds_map = {e: pd.read_parquet(out_dir / f"predictions_{e}.parquet") for e in exps}

    # Strictly filter on non-null score only (never dropna on label -> zero lookahead!)
    base_df = preds_map["raw_t1"].dropna(subset=["score"]).copy()
    base_df["date"] = pd.to_datetime(base_df["date"])
    sc_raw = base_df.pivot(index="date", columns="security_id", values="score").sort_index()
    rt_raw = base_df.pivot(index="date", columns="security_id", values="label").reindex_like(sc_raw)
    keep = sc_raw.notna().sum(axis=1) >= 20
    sc_raw, rt_raw = sc_raw.loc[keep], rt_raw.loc[keep]
    dates = pd.DatetimeIndex(sc_raw.index)
    sec_ids = np.array(sc_raw.columns, dtype=np.int64)
    fold_ser = base_df.groupby("date")["fold"].first().reindex(dates)

    scores = {"raw_t1": sc_raw.astype(np.float64)}
    for e in ("risk_t1", "risk_t5"):
        df_e = preds_map[e].dropna(subset=["score"]).copy()
        df_e["date"] = pd.to_datetime(df_e["date"])
        scores[e] = df_e.pivot(index="date", columns="security_id", values="score").reindex(index=dates, columns=sec_ids).astype(np.float64)

    ret1d_df = rt_raw.astype(np.float64)

    # Load strictly lagged (t-1) risk matrices and PIT 2D sectors from DS or PIT cache
    if "DS" in g and hasattr(g["DS"], "sigma_prev"):
        ds_obj = g["DS"]
        d_idx = np.searchsorted(ds_obj.calendar, dates.to_numpy().astype("datetime64[D]"))
        c_idx = np.searchsorted(ds_obj.active_ids, sec_ids)
        sigma_prev = pd.DataFrame(ds_obj.sigma_prev[np.ix_(d_idx, c_idx)], index=dates, columns=sec_ids, dtype=np.float64)
        beta_prev = pd.DataFrame(ds_obj.beta_prev[np.ix_(d_idx, c_idx)], index=dates, columns=sec_ids, dtype=np.float64)
        adv20_prev = pd.DataFrame(ds_obj.adv20_prev[np.ix_(d_idx, c_idx)], index=dates, columns=sec_ids, dtype=np.float64).clip(lower=1e6)
        sec_pit = np.asarray(ds_obj.sectors_pit[np.ix_(d_idx, c_idx)])
    else:
        cands = sorted(out_dir.glob("dataset_top1000_f34*cache*.pt"))
        if not cands:
            raise FileNotFoundError(f"No PIT cache .pt found in {out_dir}")
        pt = torch.load(cands[0], map_location="cpu", weights_only=False)
        cal = pd.to_datetime(pt["calendar"]).to_numpy()
        act_ids = pt["active_ids"]
        feats = pt["FEATURES"]
        X_pt = pt["X_dense"]
        d_idx = np.searchsorted(cal, dates.to_numpy())
        c_idx = np.searchsorted(act_ids, sec_ids)
        def _lag(fn):
            fi = feats.index(fn)
            return pd.DataFrame(X_pt[np.ix_(d_idx - 1, c_idx, [fi])][:, :, 0].astype(np.float64), index=dates, columns=sec_ids)
        sigma_prev = np.maximum(np.maximum(_lag("vol_20"), _lag("vol_60")), 0.005)
        beta_prev = _lag("beta_60")
        adv20_prev = np.expm1(_lag("log_dollar_volume_20").clip(lower=0.0, upper=28.0)).clip(lower=1e6)
        sec_pit = np.asarray(pt["sectors_pit"][np.ix_(d_idx, c_idx)]) if "sectors_pit" in pt else np.full((len(dates), len(sec_ids)), 11, dtype=np.int8)

    sigma_prev = sigma_prev.T.fillna(sigma_prev.median(axis=1)).T.fillna(0.02).clip(lower=0.005)

    # Load Fama-French 5 + Momentum (FF6) + Risk-Free Rate from DuckDB
    ff6_df = pd.DataFrame(0.0, index=dates, columns=["mktrf", "smb", "hml", "rmw", "cma", "umd", "rf"])
    if wh_path.exists():
        with duckdb.connect(str(wh_path), read_only=True) as con:
            d0, d1 = dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d")
            df_ff = con.execute(
                f"SELECT date AS dt, mktrf, smb, hml, rmw, cma, umd, rf FROM silver.market_factor "
                f"WHERE date BETWEEN DATE '{d0}' AND DATE '{d1}' ORDER BY date"
            ).df()
            df_ff["dt"] = pd.to_datetime(df_ff["dt"])
            ff6_df = df_ff.set_index("dt").reindex(dates).ffill().fillna(0.0)

    return SimpleNamespace(
        out_dir=out_dir, dates=dates, security_ids=sec_ids, scores=scores,
        ret1d_df=ret1d_df, fold_ser=fold_ser, sigma_prev_df=sigma_prev,
        beta60_df=beta_prev, adv20_df=adv20_prev, sectors=sec_pit, ff6_df=ff6_df,
    )


# ---------------------------------------------------------------------------
# 2. 8 Base Portfolio Constructions + Consolidation & Risk Overlays
# ---------------------------------------------------------------------------
STRATEGIES_8 = (
    "rank_RAW", "top10_RAW", "top10_InvVol", "top10_Buf10_20",
    "top10_InvVol_Buf", "top10_BetaNeu_InvVol_Buf", "top10_HOLD5", "top10_InvVol_HOLD5",
)

def _renorm_legs(w: pd.DataFrame) -> pd.DataFrame:
    W = np.nan_to_num(w.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    pos, neg = np.maximum(W, 0.0), np.maximum(-W, 0.0)
    ps, ns = pos.sum(axis=1, keepdims=True), neg.sum(axis=1, keepdims=True)
    pos = np.where(ps > 1e-12, pos / np.maximum(ps, 1e-12), 0.0)
    neg = np.where(ns > 1e-12, neg / np.maximum(ns, 1e-12), 0.0)
    out = np.where((ps > 1e-12) & (ns > 1e-12), pos - neg, 0.0)
    return pd.DataFrame(out, index=w.index, columns=w.columns)

def _neutralize_beta(sc_df: pd.DataFrame, beta_df: pd.DataFrame) -> pd.DataFrame:
    S, B = sc_df.to_numpy(dtype=np.float64), beta_df.to_numpy(dtype=np.float64)
    out = np.full_like(S, np.nan)
    valid = np.isfinite(S) & np.isfinite(B)
    for t in range(S.shape[0]):
        v = valid[t]
        if v.sum() < 20:
            out[t] = S[t]
            continue
        sv, bv = S[t, v], B[t, v]
        bc = bv - bv.mean()
        den = float(np.dot(bc, bc))
        out[t, v] = sv - (float(np.dot(sv - sv.mean(), bc) / den) * bc if den > 1e-12 else 0.0)
    return pd.DataFrame(out, index=sc_df.index, columns=sc_df.columns)

def _strat_top10_buf(sc_df: pd.DataFrame, inv_vol_df: pd.DataFrame | None = None, q_in: float = 0.10, q_out: float = 0.20) -> pd.DataFrame:
    pct = sc_df.rank(axis=1, pct=True).to_numpy(dtype=np.float64)
    ACT = sc_df.notna().to_numpy(dtype=bool)
    IV = np.ones_like(pct) if inv_vol_df is None else np.nan_to_num(inv_vol_df.to_numpy(dtype=np.float64), nan=0.0)
    T, N = pct.shape
    W = np.zeros((T, N), dtype=np.float64)
    l_st, s_st = np.zeros(N, dtype=bool), np.zeros(N, dtype=bool)
    for t in range(T):
        p, a, iv = pct[t], ACT[t], IV[t]
        p_ok = np.where(a & np.isfinite(p), p, 0.5)
        l_st = a & ((p_ok > 1.0 - q_in) | (l_st & (p_ok > 1.0 - q_out)))
        s_st = a & ((p_ok <= q_in) | (s_st & (p_ok <= q_out)))
        wl, ws = np.where(l_st, iv, 0.0), np.where(s_st, iv, 0.0)
        if wl.sum() > 1e-12: wl /= wl.sum()
        if ws.sum() > 1e-12: ws /= ws.sum()
        W[t] = wl - ws
    return pd.DataFrame(W, index=sc_df.index, columns=sc_df.columns)

def _apply_overlapping_hold(w_target: pd.DataFrame, r1d_df: pd.DataFrame, hold_days: int = 5) -> pd.DataFrame:
    W = np.nan_to_num(w_target.to_numpy(dtype=np.float64), nan=0.0)
    R = np.nan_to_num(r1d_df.to_numpy(dtype=np.float64), nan=0.0)
    T, N = W.shape
    tranches = np.zeros((hold_days, N), dtype=np.float64)
    W_out = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        if t > 0:
            rt_p = R[t - 1]
            g = tranches @ rt_p
            tranches = tranches * (1.0 + rt_p[None, :]) / np.maximum(1.0 + g[:, None], 0.25)
        tranches[t % hold_days] = W[t]
        W_out[t] = tranches[: min(t + 1, hold_days)].mean(axis=0)
    return _renorm_legs(pd.DataFrame(W_out, index=w_target.index, columns=w_target.columns))

def _build_8_sleeves(sc_df: pd.DataFrame, r1d_df: pd.DataFrame, sigma_df: pd.DataFrame, beta_df: pd.DataFrame) -> dict[str, np.ndarray]:
    inv_vol = (1.0 / sigma_df).where(sc_df.notna()).fillna(0.0)
    rk = sc_df.rank(axis=1)
    w_rank = _renorm_legs(rk.sub(rk.mean(axis=1), axis=0).where(sc_df.notna()).fillna(0.0))
    p = sc_df.rank(axis=1, pct=True)
    raw10 = ((p > 0.90).astype(float) - (p <= 0.10).astype(float)).where(sc_df.notna()).fillna(0.0)
    w_t10 = _renorm_legs(raw10)
    w_t10_iv = _renorm_legs(raw10 * inv_vol)
    sc_bn = _neutralize_beta(sc_df, beta_df)
    return {
        "rank_RAW": w_rank.to_numpy(dtype=np.float64),
        "top10_RAW": w_t10.to_numpy(dtype=np.float64),
        "top10_InvVol": w_t10_iv.to_numpy(dtype=np.float64),
        "top10_Buf10_20": _strat_top10_buf(sc_df, None).to_numpy(dtype=np.float64),
        "top10_InvVol_Buf": _strat_top10_buf(sc_df, inv_vol).to_numpy(dtype=np.float64),
        "top10_BetaNeu_InvVol_Buf": _strat_top10_buf(sc_bn, inv_vol).to_numpy(dtype=np.float64),
        "top10_HOLD5": _apply_overlapping_hold(w_t10, r1d_df, 5).to_numpy(dtype=np.float64),
        "top10_InvVol_HOLD5": _apply_overlapping_hold(w_t10_iv, r1d_df, 5).to_numpy(dtype=np.float64),
    }

def _apply_constraints_pit(
    W_in: np.ndarray, beta_np=None, sectors_2d=None, adv_np=None, r1d_np=None,
    max_single_w=0.025, max_gross=1.80, max_abs_beta=0.08, max_sector_net=0.15, max_adv_frac=0.05,
) -> np.ndarray:
    W = np.nan_to_num(W_in.astype(np.float64), nan=0.0)
    T, _N = W.shape
    if max_single_w is not None:
        W = np.clip(W, -max_single_w, max_single_w)
    if max_sector_net is not None and sectors_2d is not None:
        uniq_s = np.unique(sectors_2d)
        for sec in uniq_s:
            sm = (sectors_2d == sec)
            sec_net = np.where(sm, W, 0.0).sum(axis=1)
            for t in np.nonzero(sec_net > max_sector_net)[0]:
                m = sm[t]
                pos = np.maximum(W[t, m], 0.0)
                W[t, m] -= (pos / max(float(pos.sum()), 1e-12)) * (sec_net[t] - max_sector_net)
            for t in np.nonzero(sec_net < -max_sector_net)[0]:
                m = sm[t]
                neg = np.maximum(-W[t, m], 0.0)
                W[t, m] += (neg / max(float(neg.sum()), 1e-12)) * (-sec_net[t] - max_sector_net)
    if max_abs_beta is not None and beta_np is not None:
        B = np.nan_to_num(beta_np, nan=1.0)
        for t in range(T):
            w_t = W[t]
            act = np.abs(w_t) > 1e-10
            if act.sum() < 10:
                continue
            pb = float(np.dot(w_t, B[t]))
            if abs(pb) > max_abs_beta:
                ba = B[t, act]
                bc = ba - ba.mean()
                den = float(np.dot(bc, bc))
                if den > 1e-10:
                    w_new = w_t.copy()
                    w_new[act] -= ((pb - math.copysign(max_abs_beta, pb)) / den) * bc
                    g_old, g_new = float(np.abs(w_t).sum()), float(np.abs(w_new).sum())
                    if g_new > 1e-12:
                        w_new *= g_old / g_new
                    W[t] = w_new
    if max_single_w is not None:
        W = np.clip(W, -max_single_w, max_single_w)
    if max_gross is not None:
        g = np.abs(W).sum(axis=1)
        W = W * np.where(g > max_gross, max_gross / np.maximum(g, 1e-12), 1.0)[:, None]
    if max_adv_frac is not None and adv_np is not None and r1d_np is not None:
        ADV = np.maximum(np.nan_to_num(adv_np, nan=50e6), 1e6)
        R = np.nan_to_num(r1d_np, nan=0.0)
        max_dw = (max_adv_frac * ADV) / BOOK_SIZE
        for t in range(1, T):
            gp = float(np.dot(W[t - 1], R[t - 1]))
            dr = W[t - 1] * (1.0 + R[t - 1]) / max(1.0 + gp, 0.25)
            W[t] = dr + np.clip(W[t] - dr, -max_dw[t], max_dw[t])
    return W

# ---------------------------------------------------------------------------
# 3. Cost-Resilient Primitives: Kalman, Woodbury-ADMM L1-QP, Smooth G5+NTB, LW-ERC
# ---------------------------------------------------------------------------
def _xs_z(df: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1).clip(lower=1e-8), axis=0).clip(-clip, clip)

def _causal_ema(df: pd.DataFrame, span: float) -> pd.DataFrame:
    alpha = 2.0 / (span + 1.0)
    X = df.to_numpy(dtype=np.float64)
    T, N = X.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    st, has = np.zeros(N, dtype=np.float64), np.zeros(N, dtype=bool)
    for t in range(T):
        x = X[t]
        ok = np.isfinite(x)
        upd, new = ok & has, ok & (~has)
        if upd.any(): st[upd] = alpha * x[upd] + (1.0 - alpha) * st[upd]
        if new.any(): st[new] = x[new]
        has = ok.copy(); st[~ok] = 0.0
        out[t, ok] = st[ok]
    return pd.DataFrame(out, index=df.index, columns=df.columns)

def _causal_kalman(df: pd.DataFrame, q_ratio: float = 0.30, phi: float = 0.88) -> pd.DataFrame:
    X = df.to_numpy(dtype=np.float64)
    T, N = X.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    xh, P, act = np.zeros(N), np.ones(N), np.zeros(N, dtype=bool)
    phi_t, ac_hist = float(phi), []
    for t in range(T):
        z = X[t]
        ok = np.isfinite(z)
        if t >= 2:
            p1, p2 = X[t - 1], X[t - 2]
            both = np.isfinite(p1) & np.isfinite(p2)
            if both.sum() >= 30:
                a, b = p1[both], p2[both]
                sa, sb = float(np.std(a)), float(np.std(b))
                if sa > 1e-8 and sb > 1e-8:
                    ac_hist.append(float(np.clip(np.dot(a - a.mean(), b - b.mean()) / (len(a) * sa * sb), 0.25, 0.96)))
                    if len(ac_hist) > 63: ac_hist.pop(0)
                    phi_t = float(np.clip(np.mean(ac_hist), 0.50, 0.95))
        upd, new = ok & act, ok & (~act)
        if upd.any():
            xp = phi_t * xh[upd]
            Pp = (phi_t * phi_t) * P[upd] + q_ratio
            K_g = Pp / (Pp + 1.0)
            xh[upd] = xp + K_g * (z[upd] - xp)
            P[upd] = (1.0 - K_g) * Pp
        if new.any():
            xh[new] = z[new]; P[new] = 0.50
        act = ok.copy(); xh[~ok] = 0.0; P[~ok] = 1.0
        out[t, ok] = xh[ok]
    return pd.DataFrame(out, index=df.index, columns=df.columns)

def _solve_admm_l1(
    score_df: pd.DataFrame, sigma_np: np.ndarray, beta_np: np.ndarray, sec_2d: np.ndarray, r1_np: np.ndarray,
    adv_np: np.ndarray, tail_deadzone: float = 0.80, base_gross: float = 1.80, l1_cost_bps: float = 4.0,
    max_single_w: float = 0.025, max_gross: float = 2.00, n_iter: int = 35,
) -> np.ndarray:
    S_raw = score_df.to_numpy(dtype=np.float64)
    T, N = S_raw.shape
    uniq_s = np.unique(sec_2d)
    K_sec = len(uniq_s)
    sec_idx = np.searchsorted(uniq_s, sec_2d)
    l1_cost = l1_cost_bps / 1e4
    max_dw = (0.05 * np.maximum(np.nan_to_num(adv_np, nan=50e6), 1e6)) / BOOK_SIZE
    W = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        if t > 0:
            gp = float(np.dot(W[t - 1], r1_np[t - 1]))
            w_dr = W[t - 1] * (1.0 + r1_np[t - 1]) / max(1.0 + gp, 0.25)
        else:
            w_dr = np.zeros(N, dtype=np.float64)
        sc_t = S_raw[t]
        act = np.isfinite(sc_t)
        n_act = int(act.sum())
        if n_act < 20:
            W[t] = w_dr
            continue
        z_sc = sc_t[act]
        sd_z = float(np.std(z_sc))
        if sd_z < 1e-12:
            W[t] = w_dr
            continue
        z_sc = (z_sc - float(np.mean(z_sc))) / sd_z
        if tail_deadzone > 0.0:
            ts = np.sign(z_sc) * np.maximum(np.abs(z_sc) - tail_deadzone, 0.0)
            ts_sd = float(np.std(ts))
            if ts_sd > 1e-12: ts = (ts - float(np.mean(ts))) / ts_sd
        else:
            ts = z_sc
        sig = np.clip(np.nan_to_num(sigma_np[t, act], nan=0.02), 0.005, 0.20)
        alpha = 0.025 * sig * ts
        gam_t = max(0.025 * float(np.sum(np.abs(ts) / sig)) / max(base_gross, 0.15), 1.0)
        beta = np.nan_to_num(beta_np[t, act], nan=1.0)
        w0 = w_dr[act]
        Sa = np.zeros((K_sec, n_act), dtype=np.float64)
        Sa[sec_idx[t, act], np.arange(n_act)] = 1.0
        vz = (sig - sig.mean()) / max(float(sig.std()), 1e-6)
        C = np.vstack([Sa[Sa.sum(axis=1) > 0], (beta - beta.mean()).reshape(1, -1), vz.reshape(1, -1)])
        K_c = C.shape[0]
        diag_q = gam_t * (sig ** 2)
        rho = max(float(np.median(diag_q)) * 1.5, 1e-3)
        inv_D = 1.0 / (diag_q + rho)
        M = (C * inv_D[None, :]) @ C.T
        M[np.arange(K_c), np.arange(K_c)] += 1e-10
        L_chol = np.linalg.cholesky(M)
        lo = np.maximum(-max_single_w, w0 - max_dw[t, act]) if t > 0 else np.full(n_act, -max_single_w)
        hi = np.minimum(max_single_w, w0 + max_dw[t, act]) if t > 0 else np.full(n_act, max_single_w)
        z_cur, u_cur = w0.copy(), np.zeros(n_act, dtype=np.float64)
        tau = l1_cost / rho
        for _ in range(n_iter):
            d_rhs = inv_D * (alpha + rho * (z_cur - u_cur))
            nu = np.linalg.solve(L_chol.T, np.linalg.solve(L_chol, C @ d_rhs))
            w_cur = d_rhs - inv_D * (C.T @ nu)
            v = w_cur + u_cur - w0
            z_next = np.clip(w0 + np.sign(v) * np.maximum(np.abs(v) - tau, 0.0), lo, hi)
            gr = float(np.abs(z_next).sum())
            if gr > max_gross: z_next *= max_gross / gr
            u_cur = u_cur + (w_cur - z_next)
            z_cur = z_next
        W[t, act] = z_cur
    return W

def _solve_admm_proj(W_tar: np.ndarray, beta_np: np.ndarray, sec_2d: np.ndarray, r1_np: np.ndarray, adv_np: np.ndarray, l1_weight: float = 0.0015, n_iter: int = 25) -> np.ndarray:
    T, N = W_tar.shape
    uniq_s = np.unique(sec_2d)
    K_sec = len(uniq_s)
    sec_idx = np.searchsorted(uniq_s, sec_2d)
    max_dw = (0.05 * np.maximum(np.nan_to_num(adv_np, nan=50e6), 1e6)) / BOOK_SIZE
    W = np.zeros((T, N), dtype=np.float64)
    rho = 1.5; inv_d = 1.0 / (1.0 + rho); tau = l1_weight / rho
    for t in range(T):
        w_dr = W[t - 1] * (1.0 + r1_np[t - 1]) / max(1.0 + float(np.dot(W[t - 1], r1_np[t - 1])), 0.25) if t > 0 else np.zeros(N)
        wt_full = np.nan_to_num(W_tar[t], nan=0.0)
        act = (np.abs(wt_full) > 1e-10) | (np.abs(w_dr) > 1e-10)
        n_act = int(act.sum())
        if n_act < 15: W[t] = w_dr; continue
        wt, w0 = wt_full[act], w_dr[act]
        beta = np.nan_to_num(beta_np[t, act], nan=1.0)
        Sa = np.zeros((K_sec, n_act), dtype=np.float64)
        Sa[sec_idx[t, act], np.arange(n_act)] = 1.0
        C = np.vstack([Sa[Sa.sum(axis=1) > 0], (beta - beta.mean()).reshape(1, -1)])
        K_c = C.shape[0]
        M = (C @ C.T) * inv_d; M[np.arange(K_c), np.arange(K_c)] += 1e-10
        L_chol = np.linalg.cholesky(M)
        lo = np.maximum(-0.025, w0 - max_dw[t, act]) if t > 0 else np.full(n_act, -0.025)
        hi = np.minimum(0.025, w0 + max_dw[t, act]) if t > 0 else np.full(n_act, 0.025)
        z_cur, u_cur = w0.copy(), np.zeros(n_act)
        for _ in range(n_iter):
            d_rhs = inv_d * (wt + rho * (z_cur - u_cur))
            nu = np.linalg.solve(L_chol.T, np.linalg.solve(L_chol, C @ d_rhs))
            w_cur = d_rhs - inv_d * (C.T @ nu)
            v = w_cur + u_cur - w0
            z_next = np.clip(w0 + np.sign(v) * np.maximum(np.abs(v) - tau, 0.0), lo, hi)
            gr = float(np.abs(z_next).sum())
            if gr > 1.80: z_next *= 1.80 / gr
            u_cur = u_cur + (w_cur - z_next); z_cur = z_next
        W[t, act] = z_cur
    return W

def _apply_method_g_overlay(
    W0: np.ndarray, ctx, r1_np: np.ndarray, adv_np: np.ndarray, beta_np: np.ndarray,
    smooth_deadband: float = 0.0, smooth_ema: float = 1.0, post_ntb: float = 0.0, full_constraints: bool = True,
) -> np.ndarray:
    T = W0.shape[0]
    pr = np.einsum("ij,ij->i", W0, r1_np)
    rs = pd.Series(pr)
    v20 = rs.rolling(20, min_periods=10).std().shift(1).to_numpy() * math.sqrt(ANN_DAYS)
    v63 = rs.rolling(63, min_periods=20).std().shift(1).to_numpy() * math.sqrt(ANN_DAYS)
    vh = np.where(np.isfinite(v20) & np.isfinite(v63), np.maximum(v20, 0.5 * v20 + 0.5 * v63), 0.10)
    sc = np.clip(0.09 / np.maximum(vh, 0.025), 0.35, 1.35); sc[:25] = 1.0
    if full_constraints:
        nav = np.cumprod(1.0 + np.clip(pr, -0.5, 1.0))
        hwm = np.maximum.accumulate(np.maximum(nav, 1.0))
        dd_lag = np.zeros(T); dd_lag[1:] = -(nav[:-1] / hwm[:-1] - 1.0)
        sc *= np.clip(1.0 - np.maximum(dd_lag - 0.035, 0.0) / 0.085, 0.45, 1.0)
        cv = np.full(T, 0.01)
        for t in range(65, T):
            win = pr[t - 63 : t]; q05 = np.percentile(win, 5.0)
            cv[t] = max(-float(win[win <= q05].mean()), 1e-4)
        sc *= np.clip(0.0125 / np.maximum(cv, 0.005), 0.50, 1.0)
    if smooth_deadband > 0.0 or smooth_ema < 1.0:
        sc_sm = np.ones(T); cur = 1.0
        for t in range(25, T):
            if abs(sc[t] - cur) / max(cur, 1e-6) > smooth_deadband:
                cur = smooth_ema * sc[t] + (1.0 - smooth_ema) * cur
            sc_sm[t] = cur
        sc = sc_sm
    if full_constraints:
        W = _apply_constraints_pit(W0 * sc[:, None], beta_np=beta_np, sectors_2d=ctx.sectors, adv_np=adv_np, r1d_np=r1_np)
    else:
        W = _apply_constraints_pit(W0 * sc[:, None], max_single_w=0.035, max_gross=None, max_abs_beta=None, max_sector_net=None, max_adv_frac=None)
    if post_ntb > 0.0:
        W_out = np.zeros_like(W); W_out[0] = W[0]
        B = np.nan_to_num(beta_np, nan=1.0)
        for t in range(1, T):
            gp = float(np.dot(W_out[t - 1], r1_np[t - 1]))
            dr = W_out[t - 1] * (1.0 + r1_np[t - 1]) / max(1.0 + gp, 0.25)
            diff = W[t] - dr
            w = dr + np.sign(diff) * np.maximum(np.abs(diff) - post_ntb, 0.0)
            pb = float(np.dot(w, B[t]))
            if abs(pb) > 0.10:
                act = np.abs(w) > 1e-10
                if act.sum() >= 10:
                    bc = B[t, act] - B[t, act].mean()
                    den = float(np.dot(bc, bc))
                    if den > 1e-10: w[act] -= ((pb - math.copysign(0.08, pb)) / den) * bc
            g = float(np.abs(w).sum())
            if g > 1.80: w *= 1.80 / g
            W_out[t] = w
        W = W_out
    return W

def _ledoit_wolf_cov(X: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X.astype(np.float64), nan=0.0)
    T, N = X.shape
    if N == 1: return np.array([[max(float(np.var(X, ddof=1)), 1e-10)]])
    if T < 5: return np.eye(N) * 1e-4
    Xc = X - X.mean(axis=0, keepdims=True)
    S = (Xc.T @ Xc) / T
    F = (float(np.trace(S)) / N) * np.eye(N)
    d2 = float(np.sum((S - F) ** 2))
    if d2 < 1e-16: return S + 1e-8 * np.eye(N)
    phi = float(np.sum(((Xc ** 2).T @ (Xc ** 2)) / T - S ** 2)) / T
    sh = float(np.clip(phi / d2, 0.0, 1.0))
    cov = 0.5 * ((1.0 - sh) * S + sh * F); cov = cov + cov.T
    ev, eu = np.linalg.eigh(cov)
    return (eu * np.maximum(ev, 1e-10)) @ eu.T

def _solve_erc(cov: np.ndarray, w_max: float = 0.45) -> np.ndarray:
    N = cov.shape[0]
    if N == 1: return np.array([1.0])
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    w0 = np.clip((1.0 / sd) / np.sum(1.0 / sd), 0.0, w_max); w0 /= w0.sum()
    cs = cov * 1e4
    def obj(w):
        Sw = cs @ w; pv = max(float(w @ Sw), 1e-12)
        return float(np.sum(((w * Sw) / pv - 1.0 / N) ** 2)) * 1e4
    res = _sp_minimize(obj, w0, method="SLSQP", bounds=[(0.0, w_max)] * N,
                       constraints=[{"type": "eq", "fun": lambda w: float(w.sum() - 1.0)}], options={"ftol": 1e-11, "maxiter": 160})
    w = np.clip(res.x if res.success else w0, 0.0, w_max)
    return w / max(float(w.sum()), 1e-12)

def _causal_erc_schedule(ret_df: pd.DataFrame, dates: pd.DatetimeIndex, w_max: float = 0.45, ema_alpha: float = 0.40, hyst_tau: float = 0.02) -> pd.DataFrame:
    R = ret_df.to_numpy(dtype=np.float64)
    T, N = R.shape
    sched = np.zeros((T, N), dtype=np.float64)
    w_cur = np.ones(N, dtype=np.float64) / N
    sched[:WARMUP_DAYS] = w_cur
    for t in range(WARMUP_DAYS, T):
        if t == WARMUP_DAYS or ((t - WARMUP_DAYS) % 21 == 0):
            end_i = max(t - PURGE_DAYS, 0)
            if end_i >= 20:
                wt = _solve_erc(_ledoit_wolf_cov(R[:end_i]), w_max=w_max)
                wb = ema_alpha * wt + (1.0 - ema_alpha) * w_cur if (t > WARMUP_DAYS and ema_alpha < 1.0) else wt
                wb /= max(float(wb.sum()), 1e-12)
                if not (t > WARMUP_DAYS and hyst_tau > 0.0 and float(np.abs(wb - w_cur).sum()) < hyst_tau):
                    w_cur = wb
        sched[t] = w_cur
    return pd.DataFrame(sched, index=dates, columns=ret_df.columns)

def _consolidate(sched: pd.DataFrame, w_pool: dict[str, np.ndarray]) -> np.ndarray:
    A = np.nan_to_num(sched.to_numpy(dtype=np.float64), nan=0.0)
    W0 = next(iter(w_pool.values()))
    W_out = np.zeros_like(W0)
    for j, col in enumerate(sched.columns):
        aj = A[:, j]
        if float(np.abs(aj).max()) > 1e-12:
            W_out += aj[:, None] * w_pool[col]
    return W_out

# ---------------------------------------------------------------------------
# 4. Complete Institutional Daily MTM Backtest & Inference Metrics
# ---------------------------------------------------------------------------
def backtest_weights_daily_full(
    W: np.ndarray, r1_np: np.ndarray, dates: pd.DatetimeIndex, cost_bps: float = 2.0,
    adv20_np: np.ndarray | None = None, sigma_np: np.ndarray | None = None, rf_np: np.ndarray | None = None,
    book_size: float = BOOK_SIZE, inception_zero_trade: bool = False,
) -> dict[str, pd.Series]:
    W_c = np.nan_to_num(W.astype(np.float64), nan=0.0)
    R = np.nan_to_num(r1_np.astype(np.float64), nan=0.0)
    T = len(W_c)
    gross = np.einsum("ti,ti->t", W_c, R)
    drifted = np.zeros_like(W_c)
    drifted[1:] = (W_c[:-1] * (1.0 + R[:-1])) / np.maximum(1.0 + gross[:-1, None], 1e-6)
    delta_w = np.abs(W_c - drifted)
    if inception_zero_trade and T > 0:
        delta_w[0] = 0.0
    traded = delta_w.sum(axis=1)
    long_exp = np.maximum(W_c, 0.0).sum(axis=1)
    short_exp = np.maximum(-W_c, 0.0).sum(axis=1)
    tc_lin = traded * (cost_bps / 1e4)
    borrow = short_exp * (0.0050 / ANN_DAYS)
    rf_arr = np.zeros(T) if rf_np is None else np.nan_to_num(rf_np, nan=0.0)
    fin = np.maximum(long_exp - 1.0, 0.0) * (np.maximum(rf_arr, 0.0) + 0.0050 / ANN_DAYS)
    if adv20_np is not None and sigma_np is not None:
        ADV = np.maximum(np.nan_to_num(adv20_np, nan=50e6), 1e6)
        SIG = np.clip(np.nan_to_num(sigma_np, nan=0.02), 0.003, 0.25)
        impact = (delta_w * 0.10 * SIG * np.sqrt(np.minimum((delta_w * book_size) / ADV, 1.0))).sum(axis=1)
    else:
        impact = np.zeros(T)
    return {
        "gross": pd.Series(gross, index=dates),
        "net": pd.Series(gross - tc_lin, index=dates),
        "net_allin": pd.Series(gross - tc_lin - borrow - fin - impact, index=dates),
        "traded": pd.Series(traded, index=dates),
        "gross_exp": pd.Series(long_exp + short_exp, index=dates),
    }

def _lo_hac_sharpe(r: pd.Series, max_lag: int = 5) -> float:
    x = r.dropna().to_numpy(dtype=np.float64)
    sd = float(x.std(ddof=1))
    if len(x) < 20 or sd < 1e-12: return 0.0
    xc = x - float(x.mean()); var = float(np.dot(xc, xc))
    rho_sum = sum((1.0 - k / (max_lag + 1.0)) * float(np.dot(xc[k:], xc[:-k]) / var) for k in range(1, max_lag + 1)) if var > 1e-16 else 0.0
    return float((x.mean() / sd * math.sqrt(ANN_DAYS)) / math.sqrt(max(1.0 + 2.0 * rho_sum, 0.25)))

def _newey_west_ols(y: np.ndarray, X: np.ndarray, max_lag: int = 5) -> tuple[np.ndarray, np.ndarray]:
    n = X.shape[0]
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    Xe = X * (y - X @ beta)[:, None]
    S = (Xe.T @ Xe) / n
    for lag in range(1, max_lag + 1):
        G = (Xe[lag:].T @ Xe[:-lag]) / n
        S += (1.0 - lag / (max_lag + 1.0)) * (G + G.T)
    se = np.sqrt(np.maximum(np.diag(n * (XtX_inv @ S @ XtX_inv)), 1e-18))
    return beta, beta / se

def _ledoit_wolf_test(ra: np.ndarray, rb: np.ndarray, max_lag: int = 5) -> tuple[float, float, float]:
    a, b = np.asarray(ra, dtype=np.float64), np.asarray(rb, dtype=np.float64)
    n = len(a)
    ma, mb = float(a.mean()), float(b.mean())
    s2a, s2b = float(np.mean(a ** 2)), float(np.mean(b ** 2))
    va, vb = max(s2a - ma ** 2, 1e-16), max(s2b - mb ** 2, 1e-16)
    d1 = ma / math.sqrt(va) - mb / math.sqrt(vb)
    grad = np.array([s2a / (va ** 1.5), -s2b / (vb ** 1.5), -0.5 * ma / (va ** 1.5), 0.5 * mb / (vb ** 1.5)])
    Y = np.column_stack([a - ma, b - mb, a ** 2 - s2a, b ** 2 - s2b])
    Psi = (Y.T @ Y) / n
    for lag in range(1, max_lag + 1):
        G = (Y[lag:].T @ Y[:-lag]) / n
        Psi += (1.0 - lag / (max_lag + 1.0)) * (G + G.T)
    z = d1 / math.sqrt(max(float(grad @ Psi @ grad) / n, 1e-18))
    return float(d1 * math.sqrt(ANN_DAYS)), float(z), float(2.0 * (1.0 - _sp_norm.cdf(abs(z))))

print("[Cell 7] Portfolio, Woodbury-ADMM L1-QP, Hierarchical ERC & Institutional Metrics engine ready.")

# %%%% [15] markdown (1 lines)
## Cell 8 — Execute 24 Baseline Sleeves + Cost-Resilient Ensembles & Full OOS Metrics (2011–2024)

# %%%% [16] code (194 lines)
t_eval = time.time()
CTX = _load_eval_context()
EVAL_DIR = CTX.out_dir / "portfolio_eval"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

r1_np = CTX.ret1d_df.fillna(0.0).to_numpy(dtype=np.float64)
adv_np = CTX.adv20_df.to_numpy(dtype=np.float64)
sig_np = CTX.sigma_prev_df.to_numpy(dtype=np.float64)
bet_np = CTX.beta60_df.to_numpy(dtype=np.float64)
rf_np = CTX.ff6_df["rf"].to_numpy(dtype=np.float64)
sl_oos = slice(WARMUP_DAYS, None)

# 1. Build all 24 Baseline Sleeves (raw_t1, risk_t1, risk_t5 x 8 constructions)
W_24: dict[str, np.ndarray] = {}
R2_24: dict[str, pd.Series] = {}
for exp in ("raw_t1", "risk_t1", "risk_t5"):
    w8 = _build_8_sleeves(CTX.scores[exp], CTX.ret1d_df, CTX.sigma_prev_df, CTX.beta60_df)
    for sname, W_s in w8.items():
        cid = f"{exp}__{sname}"
        W_24[cid] = W_s
        R2_24[cid] = backtest_weights_daily_full(W_s, r1_np, CTX.dates, cost_bps=2.0)["net"]
R2_24_df = pd.DataFrame(R2_24, index=CTX.dates)

# 2. Core v27 Baselines (A1_EW_All24, F4_Hier_Dual1d5d_ERC, G_HierBest_G5, G_ScoreBest_G1)
W_ew24 = _apply_constraints_pit(sum(W_24.values()) / len(W_24), max_single_w=0.05, max_gross=None, max_abs_beta=None, max_sector_net=None, max_adv_frac=None)

# F4: Two-Level Dual-Horizon Hierarchical ERC (1d Core vs 5d Slow Diversifier)
c_1d = [f"{e}__{s}" for e in ("raw_t1", "risk_t1") for s in STRATEGIES_8]
c_5d = [f"risk_t5__{s}" for s in STRATEGIES_8]
sch_1d = _causal_erc_schedule(R2_24_df[c_1d], CTX.dates, w_max=0.45, ema_alpha=0.50, hyst_tau=0.0)
sch_5d = _causal_erc_schedule(R2_24_df[c_5d], CTX.dates, w_max=0.45, ema_alpha=0.50, hyst_tau=0.0)
grp_f4 = pd.DataFrame({
    "H1d": (R2_24_df[c_1d].to_numpy() * sch_1d.to_numpy()).sum(axis=1),
    "H5d": (R2_24_df[c_5d].to_numpy() * sch_5d.to_numpy()).sum(axis=1),
}, index=CTX.dates)
sch_f4_l1 = _causal_erc_schedule(grp_f4, CTX.dates, w_max=0.60, ema_alpha=0.50, hyst_tau=0.0)
sch_f4 = pd.DataFrame(0.0, index=CTX.dates, columns=list(W_24.keys()))
sch_f4[c_1d] = sch_f4_l1["H1d"].to_numpy()[:, None] * sch_1d.to_numpy()
sch_f4[c_5d] = sch_f4_l1["H5d"].to_numpy()[:, None] * sch_5d.to_numpy()
W_f4 = _apply_constraints_pit(_consolidate(sch_f4, W_24), max_single_w=0.05, max_gross=None, max_abs_beta=None, max_sector_net=None, max_adv_frac=None)
W_g5_base = _apply_method_g_overlay(W_f4, CTX, r1_np, adv_np, bet_np, smooth_deadband=0.0, smooth_ema=1.0, post_ntb=0.0, full_constraints=True)

# B5 + G_ScoreBest_G1_VolTgt09
rk3 = sum(CTX.scores[e].rank(axis=1, pct=True) - 0.5 for e in ("raw_t1", "risk_t1", "risk_t5")) / 3.0
W_b5 = _strat_top10_buf(_neutralize_beta(rk3, CTX.beta60_df), (1.0 / CTX.sigma_prev_df).where(rk3.notna()).fillna(0.0)).to_numpy(dtype=np.float64)
W_g1_score = _apply_method_g_overlay(W_b5, CTX, r1_np, adv_np, bet_np, full_constraints=False)

# 3. Cost-Resilient Sleeves (Woodbury-ADMM L1-QP + Smooth Method G NTB + ADMM Projection)
z_raw, z_r1, z_r5 = _xs_z(CTX.scores["raw_t1"]), _xs_z(CTX.scores["risk_t1"]), _xs_z(CTX.scores["risk_t5"])
z_ew3 = (z_raw + z_r1 + z_r5) / 3.0
z_all3_ema3 = 0.50 * z_r5 + 0.35 * _causal_ema(z_r1, 3.0) + 0.15 * _causal_ema(z_raw, 3.0)
z_all3_kal = 0.50 * z_r5 + 0.35 * _causal_kalman(z_r1) + 0.15 * _causal_kalman(z_raw)
z_r5r1_ema3 = 0.60 * z_r5 + 0.40 * _causal_ema(z_r1, 3.0)

W_admm_kal3 = _solve_admm_l1(z_all3_kal, sig_np, bet_np, CTX.sectors, r1_np, adv_np, l1_cost_bps=4.0)
W_admm_all3 = _solve_admm_l1(z_all3_ema3, sig_np, bet_np, CTX.sectors, r1_np, adv_np, l1_cost_bps=3.0)
W_admm_r5 = _solve_admm_l1(z_r5, sig_np, bet_np, CTX.sectors, r1_np, adv_np, l1_cost_bps=5.0)
W_admm_ew3 = _solve_admm_l1(z_ew3, sig_np, bet_np, CTX.sectors, r1_np, adv_np, l1_cost_bps=4.0)
W_admm_r5r1 = _solve_admm_l1(z_r5r1_ema3, sig_np, bet_np, CTX.sectors, r1_np, adv_np, l1_cost_bps=4.0)
W_admm_dz0 = _solve_admm_l1(z_all3_ema3, sig_np, bet_np, CTX.sectors, r1_np, adv_np, tail_deadzone=0.0, l1_cost_bps=4.0)

W_f4_ntb8 = _apply_method_g_overlay(W_f4, CTX, r1_np, adv_np, bet_np, smooth_deadband=0.10, smooth_ema=0.30, post_ntb=0.0008, full_constraints=True)
pr_f4 = np.einsum("ij,ij->i", W_f4, r1_np)
v20 = pd.Series(pr_f4).rolling(20, min_periods=10).std().shift(1).to_numpy() * math.sqrt(ANN_DAYS)
v63 = pd.Series(pr_f4).rolling(63, min_periods=20).std().shift(1).to_numpy() * math.sqrt(ANN_DAYS)
sc_vt = np.clip(0.09 / np.maximum(np.where(np.isfinite(v20) & np.isfinite(v63), np.maximum(v20, 0.5 * v20 + 0.5 * v63), 0.12), 0.025), 0.35, 1.35)
sc_sm = np.ones_like(sc_vt); cur = 1.0
for t in range(25, len(sc_vt)):
    if abs(sc_vt[t] - cur) / cur > 0.10: cur = 0.35 * sc_vt[t] + 0.65 * cur
    sc_sm[t] = cur
W_f4_proj15 = _solve_admm_proj(W_f4 * sc_sm[:, None], bet_np, CTX.sectors, r1_np, adv_np, l1_weight=0.0015)

# 4. Consolidated Trade-Netted Hierarchical ERC Ensembles on Net-5bps
cr_pool = {
    "P3A_ADMM_Kal3_L1_4bp": W_admm_kal3,
    "P3A_ADMM_All3Sm_L1_3bp": W_admm_all3,
    "P3A_SLV_r5_L1_5bp": W_admm_r5,
    "P3A_ADMM_EW3_L1_4bp": W_admm_ew3,
    "P3A_ADMM_R5R1_L1_4bp": W_admm_r5r1,
    "P3B_F4_G5_Sm_NTB8bp": W_f4_ntb8,
    "P3B_F4_ADMM_Proj_L1_15": W_f4_proj15,
}
R5_cr = pd.DataFrame({k: backtest_weights_daily_full(W, r1_np, CTX.dates, cost_bps=5.0)["net"] for k, W in cr_pool.items()}, index=CTX.dates)

# (a) Cross-Paradigm Flat ERC (Net-5bps)
cross5 = ["P3A_ADMM_Kal3_L1_4bp", "P3A_ADMM_All3Sm_L1_3bp", "P3A_SLV_r5_L1_5bp", "P3A_ADMM_EW3_L1_4bp", "P3B_F4_G5_Sm_NTB8bp"]
W_cross_erc = _consolidate(_causal_erc_schedule(R5_cr[cross5], CTX.dates, w_max=0.40), cr_pool)

# (b) Flagship Dual-Paradigm Two-Level Hierarchical ERC (Net-5bps)
l2_admm = ["P3A_ADMM_Kal3_L1_4bp", "P3A_ADMM_All3Sm_L1_3bp", "P3A_SLV_r5_L1_5bp", "P3A_ADMM_EW3_L1_4bp"]
l2_f4 = ["P3B_F4_G5_Sm_NTB8bp", "P3B_F4_ADMM_Proj_L1_15"]
s_admm = _causal_erc_schedule(R5_cr[l2_admm], CTX.dates, w_max=0.45)
s_f4 = _causal_erc_schedule(R5_cr[l2_f4], CTX.dates, w_max=0.65)
grp_dp = pd.DataFrame({
    "ADMM_Core": (R5_cr[l2_admm].to_numpy() * s_admm.to_numpy()).sum(axis=1),
    "F4_CostRes": (R5_cr[l2_f4].to_numpy() * s_f4.to_numpy()).sum(axis=1),
}, index=CTX.dates)
s_l1 = _causal_erc_schedule(grp_dp, CTX.dates, w_max=0.65)
s_hier = pd.DataFrame(0.0, index=CTX.dates, columns=l2_admm + l2_f4)
s_hier[l2_admm] = s_l1["ADMM_Core"].to_numpy()[:, None] * s_admm.to_numpy()
s_hier[l2_f4] = s_l1["F4_CostRes"].to_numpy()[:, None] * s_f4.to_numpy()
W_hier_dp = _consolidate(s_hier, cr_pool)

# (c) Ultra-Low-Turnover (<10%/d) ERC & (d) Return-Oriented 1.5x Scaled
sub10_c = ["P3A_SLV_r5_L1_5bp", "P3A_ADMM_Kal3_L1_4bp", "P3A_ADMM_R5R1_L1_4bp", "P3B_F4_ADMM_Proj_L1_15"]
W_sub10 = _consolidate(_causal_erc_schedule(R5_cr[sub10_c], CTX.dates, w_max=0.45), cr_pool)
W_ret150 = _apply_constraints_pit(1.50 * W_hier_dp, max_single_w=0.030, max_gross=2.40, max_abs_beta=None, max_sector_net=None, adv_np=adv_np, r1d_np=r1_np, max_adv_frac=0.05)

# 5. Compute Full Institutional OOS Metrics (2011-01-03..2024-12-31) + Ledoit-Wolf p-values
ff_oos = CTX.ff6_df.iloc[sl_oos]
X_ff = np.column_stack([np.ones(len(ff_oos)), ff_oos["mktrf"], ff_oos["smb"], ff_oos["hml"], ff_oos["rmw"], ff_oos["cma"], ff_oos["umd"]])
rf_oos = ff_oos["rf"].to_numpy(dtype=np.float64)

def _metrics_row(name: str, group: str, W: np.ndarray) -> tuple[dict, dict, dict]:
    bt2 = backtest_weights_daily_full(W, r1_np, CTX.dates, cost_bps=2.0, adv20_np=adv_np, sigma_np=sig_np, rf_np=rf_np)
    bt5 = backtest_weights_daily_full(W, r1_np, CTX.dates, cost_bps=5.0, adv20_np=adv_np, sigma_np=sig_np, rf_np=rf_np)
    rg, r2, r5 = bt2["gross"].iloc[sl_oos], bt2["net"].iloc[sl_oos], bt5["net"].iloc[sl_oos]
    ra2, ra5 = bt2["net_allin"].iloc[sl_oos], bt5["net_allin"].iloc[sl_oos]
    sh = lambda s: float(s.mean() / (s.std(ddof=1) + 1e-12) * math.sqrt(ANN_DAYS))
    nav2 = (1.0 + r2.clip(lower=-0.95)).cumprod()
    nav5 = (1.0 + r5.clip(lower=-0.95)).cumprod()
    cagr2 = float((nav2.iloc[-1] ** (ANN_DAYS / len(r2)) - 1.0) * 100.0)
    mdd2 = float(-(nav2 / np.maximum.accumulate(np.maximum(nav2, 1.0)) - 1.0).min() * 100.0)
    mdd5 = float(-(nav5 / np.maximum.accumulate(np.maximum(nav5, 1.0)) - 1.0).min() * 100.0)
    d1w = float(bt2["traded"].iloc[sl_oos].mean() * 50.0)
    b_ff, t_ff = _newey_west_ols(r2.to_numpy(dtype=np.float64) - rf_oos, X_ff, max_lag=5)
    row = {
        "Strategy": name, "Group": group,
        "Gross_Sh": round(sh(rg), 3), "Net2_Sh": round(sh(r2), 3), "Net5_Sh": round(sh(r5), 3),
        "AllIn2_Sh": round(sh(ra2), 3), "AllIn5_Sh": round(sh(ra5), 3), "HAC2_Sh": round(_lo_hac_sharpe(r2), 3),
        "CAGR2(%)": round(cagr2, 2), "CompMDD2(%)": round(mdd2, 2), "CompMDD5(%)": round(mdd5, 2),
        "1Way(%/d)": round(d1w, 2), "FF6_Alpha2(%)": round(float(b_ff[0] * ANN_DAYS * 100.0), 2),
        "FF6_t": round(float(t_ff[0]), 2),
    }
    return row, bt2, bt5

rows_24 = []
for cid, W_s in W_24.items():
    r_row, _, _ = _metrics_row(cid, "Base_24", W_s)
    rows_24.append(r_row)
df_24 = pd.DataFrame(rows_24).sort_values("Net2_Sh", ascending=False).reset_index(drop=True)
df_24.to_csv(EVAL_DIR / "full_24_sleeves_oos.csv", index=False)

final_portfolios = {
    "P3C_ENS_Cross_Hier_DualParadigm": ("CostRes_Ensemble", W_hier_dp),
    "P3C_ENS_Cross_ERC_ADMM_F4": ("CostRes_Ensemble", W_cross_erc),
    "P3C_ENS_ReturnOriented_150x": ("CostRes_Ensemble", W_ret150),
    "P3C_ENS_UltraLowTurn_Sub10": ("CostRes_Ensemble", W_sub10),
    "P3A_Abl_NoDeadzone_dz0_L1_4bp": ("ADMM_L1_QP", W_admm_dz0),
    "P3A_ADMM_Kal3_L1_4bp": ("ADMM_L1_QP", W_admm_kal3),
    "P3A_ADMM_All3Sm_L1_3bp": ("ADMM_L1_QP", W_admm_all3),
    "P3A_SLV_r5_L1_5bp": ("ADMM_L1_QP", W_admm_r5),
    "P3B_F4_G5_Sm_NTB8bp": ("MethodG_NTB", W_f4_ntb8),
    "v27_G_HierBest_G5": ("v27_Baseline", W_g5_base),
    "v27_G_ScoreBest_G1": ("v27_Baseline", W_g1_score),
    "v27_risk_t5_BetaNeu_Buf": ("v27_Baseline", W_24["risk_t5__top10_BetaNeu_InvVol_Buf"]),
    "v27_A1_EW_All24": ("v27_Baseline", W_ew24),
}

rows_ens, BTS2, BTS5 = [], {}, {}
for nm, (grp, W_m) in final_portfolios.items():
    r_row, bt2, bt5 = _metrics_row(nm, grp, W_m)
    rows_ens.append(r_row)
    BTS2[nm], BTS5[nm] = bt2, bt5

# Add Ledoit-Wolf p-values vs v27_G_HierBest_G5 & v27_risk_t5_BetaNeu_Buf
g5_r2 = BTS2["v27_G_HierBest_G5"]["net"].iloc[sl_oos].to_numpy()
g5_r5 = BTS5["v27_G_HierBest_G5"]["net"].iloc[sl_oos].to_numpy()
r5b_r5 = BTS5["v27_risk_t5_BetaNeu_Buf"]["net"].iloc[sl_oos].to_numpy()
sig_rows = []
for r_row in rows_ens:
    nm = r_row["Strategy"]
    r2_a = BTS2[nm]["net"].iloc[sl_oos].to_numpy()
    r5_a = BTS5[nm]["net"].iloc[sl_oos].to_numpy()
    d2, z2, p2 = _ledoit_wolf_test(r2_a, g5_r2)
    d5, z5, p5 = _ledoit_wolf_test(r5_a, g5_r5)
    dr5, zr5, pr5 = _ledoit_wolf_test(r5_a, r5b_r5)
    r_row["LW_p_N5_vs_G5"] = round(p5, 4)
    sig_rows.append({
        "Strategy": nm, "dN2_vs_G5": round(d2, 3), "z_N2_vs_G5": round(z2, 2), "p_N2_vs_G5": round(p2, 4),
        "dN5_vs_G5": round(d5, 3), "z_N5_vs_G5": round(z5, 2), "p_N5_vs_G5": round(p5, 4),
        "dN5_vs_r5Buf": round(dr5, 3), "z_N5_vs_r5Buf": round(zr5, 2), "p_N5_vs_r5Buf": round(pr5, 4),
    })

df_ens = pd.DataFrame(rows_ens)
df_sig = pd.DataFrame(sig_rows)
df_ens.to_csv(EVAL_DIR / "cost_resilient_full_metrics_oos.csv", index=False)
df_sig.to_csv(EVAL_DIR / "ledoit_wolf_significance_oos.csv", index=False)

print("\n=== 1. ALL 24 BASELINE SLEEVES (OOS 2011-01-03..2024-12-31, $20M Book) ===")
print(df_24[["Strategy", "Gross_Sh", "Net2_Sh", "Net5_Sh", "AllIn2_Sh", "HAC2_Sh", "CAGR2(%)", "CompMDD2(%)", "1Way(%/d)", "FF6_t"]].to_string(index=False))

print(f"\n=== 2. COST-RESILIENT ENSEMBLES vs v27 BASELINES (Completed in {time.time() - t_eval:.1f}s) ===")
print(df_ens[["Strategy", "Gross_Sh", "Net2_Sh", "Net5_Sh", "AllIn2_Sh", "AllIn5_Sh", "HAC2_Sh", "CAGR2(%)", "CompMDD2(%)", "1Way(%/d)", "FF6_Alpha2(%)", "FF6_t", "LW_p_N5_vs_G5"]].to_string(index=False))

# %%%% [17] markdown (1 lines)
## Cell 9 — Diagnostic Charts (Turnover-Sharpe Frontier, Cost Decay & $20M Net-5bps PnL/Drawdown)

# %%%% [18] code (78 lines)
oos_dates = CTX.dates[sl_oos]
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
ax1, ax2, ax3, ax4 = axes.ravel()

# Panel 1: Daily 1-Way Turnover vs Net5 Sharpe Pareto Frontier
ax1.axvspan(0, 30.0, color="#2ca02c", alpha=0.07)
ax1.axhline(1.00, color="#2ca02c", linestyle="--", lw=1.2, label="Target Net5 > 1.00")
ax1.axvline(30.0, color="#d62728", linestyle="--", lw=1.2, label="Cap 30%/day")
ax1.scatter(df_24["1Way(%/d)"], df_24["Net5_Sh"], c="#7f7f7f", marker="o", s=35, alpha=0.65, label="24 Base Sleeves")
for grp, col, mk, sz in [
    ("v27_Baseline", "#d62728", "X", 95),
    ("MethodG_NTB", "#9467bd", "P", 80),
    ("ADMM_L1_QP", "#1f77b4", "D", 70),
    ("CostRes_Ensemble", "#2ca02c", "*", 150),
]:
    sub = df_ens[df_ens["Group"] == grp]
    ax1.scatter(sub["1Way(%/d)"], sub["Net5_Sh"], c=col, marker=mk, s=sz, label=grp, edgecolors="black", linewidths=0.4)
for k, lbl in [
    ("P3C_ENS_Cross_Hier_DualParadigm", "Flagship Hier-DP"),
    ("P3A_Abl_NoDeadzone_dz0_L1_4bp", "ADMM dz=0"),
    ("v27_G_HierBest_G5", "v27 G5"),
    ("v27_risk_t5_BetaNeu_Buf", "v27 r5_BN"),
]:
    r = df_ens[df_ens["Strategy"] == k].iloc[0]
    ax1.annotate(lbl, (r["1Way(%/d)"], r["Net5_Sh"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
ax1.set_title("OOS Net5 Sharpe vs Daily 1-Way Turnover")
ax1.set_xlabel("Daily 1-Way Turnover (% of Equity Book)")
ax1.set_ylabel("OOS Net5 Sharpe")
ax1.grid(alpha=0.25); ax1.legend(loc="upper right", fontsize=7.5)

# Panel 2: Cost Decay Curve (0, 2, 5, 7.5, 10, 15 bps)
bps_grid = [0.0, 2.0, 5.0, 7.5, 10.0, 15.0]
plot_strats = [
    ("P3C_ENS_Cross_Hier_DualParadigm", "Flagship Dual-Paradigm ERC", "#2ca02c", "-", 2.0),
    ("P3C_ENS_UltraLowTurn_Sub10", "UltraLowTurn (<10%/d)", "#17becf", "--", 1.7),
    ("P3A_ADMM_Kal3_L1_4bp", "ADMM-Kal3 (L1=4bp)", "#1f77b4", "-.", 1.6),
    ("v27_G_HierBest_G5", "v27 G_HierBest_G5", "#d62728", ":", 1.9),
    ("v27_risk_t5_BetaNeu_Buf", "v27 risk_t5_BetaNeu", "#8c564b", ":", 1.5),
]
for nm, lbl, col, ls, lw in plot_strats:
    W_m = final_portfolios[nm][1]
    shs = []
    for bps in bps_grid:
        s = backtest_weights_daily_full(W_m, r1_np, CTX.dates, cost_bps=bps)["net"].iloc[sl_oos]
        shs.append(float(s.mean() / (s.std(ddof=1) + 1e-12) * math.sqrt(ANN_DAYS)))
    ax2.plot(bps_grid, shs, marker="o", label=lbl, color=col, linestyle=ls, linewidth=lw, markersize=4)
ax2.axhline(1.50, color="#1f77b4", ls="--", alpha=0.5, lw=0.9)
ax2.axhline(1.00, color="#2ca02c", ls="--", alpha=0.6, lw=0.9)
ax2.axhline(0.0, color="black", lw=0.8)
ax2.set_title("Transaction Cost Decay Curve (0 to 15 bps/side)")
ax2.set_xlabel("One-Way Cost (bps/side)"); ax2.set_ylabel("OOS Net Sharpe")
ax2.grid(alpha=0.25); ax2.legend(loc="upper right", fontsize=7.8)

# Panels 3 & 4: $20M Book Compounded Net PnL @ 5 bps & Underwater Drawdown @ 5 bps
book_m = BOOK_SIZE / 1e6
for nm, lbl, col, ls, lw in [
    ("P3C_ENS_Cross_Hier_DualParadigm", "Flagship Dual-Paradigm ERC", "#2ca02c", "-", 1.8),
    ("P3C_ENS_ReturnOriented_150x", "Return-Oriented 1.5x", "#1f77b4", "-", 1.6),
    ("P3C_ENS_UltraLowTurn_Sub10", "UltraLowTurn (<10%/d)", "#17becf", "--", 1.5),
    ("v27_G_HierBest_G5", "v27 G_HierBest_G5", "#d62728", ":", 1.7),
    ("v27_risk_t5_BetaNeu_Buf", "v27 risk_t5_BetaNeu", "#8c564b", ":", 1.3),
]:
    r5 = BTS5[nm]["net"].iloc[sl_oos]
    nav5 = (1.0 + r5.clip(lower=-0.95)).cumprod()
    pnl5 = book_m * (nav5 - 1.0)
    dd5 = (nav5 / np.maximum.accumulate(np.maximum(nav5, 1.0)) - 1.0) * 100.0
    ax3.plot(oos_dates, pnl5, label=f"{lbl}: +USD {pnl5.iloc[-1]:.1f}M", color=col, linestyle=ls, linewidth=lw)
    ax4.plot(oos_dates, dd5, label=f"{lbl} (Max {dd5.min():.1f}%)", color=col, linestyle=ls, linewidth=lw)
ax3.set_title("Compounded Net PnL @ 5 bps (USD M on 20M Book)")
ax3.set_ylabel("Compounded PnL (USD M)"); ax3.grid(alpha=0.25); ax3.legend(loc="upper left", fontsize=7.8)
ax4.set_title("Underwater Drawdown @ 5 bps (%)")
ax4.set_ylabel("Drawdown (%)"); ax4.grid(alpha=0.25); ax4.legend(loc="lower left", fontsize=7.8)

plt.tight_layout()
fig_path = EVAL_DIR / "fig_cost_resilient_summary.png"
plt.savefig(fig_path, dpi=150)
plt.show()
print(f"[Saved] {fig_path}")

# %%%% [19] markdown (3 lines)
## Cell 10 — 2016–2020 Regime Forensics & Causal EWMA PCA-ADMM Engine

Strictly causal diagnostics explaining the mid-2016 to early-2020 PnL stall (`2016-06-01..2020-02-28`, `fold_07`–`fold_09`) and self-contained statistical-factor (`EWMA PCA-30/40`) Block-Woodbury ADMM L1-QP with PIT Size/Liquidity neutrality and inside-ADMM hysteresis vol-targeting (`<= t - 1`).

# %%%% [20] code (386 lines)
# [Cell 10] 2016-2020 Regime Forensics & Causal EWMA PCA-ADMM Engine
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ERAS_FORENSICS = {
    "Pre_11_16": ("2011-01-03", "2016-05-31"),
    "Stall_16_20": ("2016-06-01", "2020-02-28"),
    "Post_20_24": ("2020-03-02", "2024-12-31"),
    "Full_OOS": ("2011-01-03", "2024-12-31"),
}


def _sh_ann(s: pd.Series) -> float:
    return float(s.mean() / (s.std(ddof=1) + 1e-12) * math.sqrt(ANN_DAYS))


def precompute_causal_ewma_pca(
    r1_mat: np.ndarray,
    n_pca: int = 40,
    window: int = 252,
    rebal: int = 21,
    halflife: float = 126.0,
) -> tuple[list[np.ndarray | None], list[np.ndarray | None]]:
    """Strictly causal trailing EWMA PCA loadings V_t (N, k) & eigenvalues lam_t (k,) using <= t-1 returns only."""
    T, _N = r1_mat.shape
    V_list: list[np.ndarray | None] = [None] * T
    lam_list: list[np.ndarray | None] = [None] * T
    if n_pca <= 0:
        return V_list, lam_list
    V_cur, lam_cur, last_t = None, None, -999
    ages = np.arange(window - 1, -1, -1, dtype=np.float64)
    w = np.exp(-math.log(2.0) * ages / max(halflife, 1.0))
    w /= float(w.sum())
    w_col, sqrt_w = w[:, None], np.sqrt(w)[:, None]
    for t in range(T):
        if t >= window and (t - last_t >= rebal or V_cur is None):
            R_win = np.clip(np.nan_to_num(r1_mat[t - window : t], nan=0.0), -0.25, 0.25)
            mu = (R_win * w_col).sum(axis=0, keepdims=True)
            _u, s_vals, vt = np.linalg.svd((R_win - mu) * sqrt_w, full_matrices=False)
            k_eff = min(n_pca, len(s_vals))
            lam_cur = (s_vals[:k_eff] ** 2).copy()
            V_cur = vt[:k_eff].T.copy()
            last_t = t
        V_list[t], lam_list[t] = V_cur, lam_cur
    return V_list, lam_list


def solve_factor_risk_admm(
    score_df: pd.DataFrame,
    sigma_mat: np.ndarray,
    beta_mat: np.ndarray,
    sec_2d: np.ndarray,
    r1_mat: np.ndarray,
    adv_mat: np.ndarray | None = None,
    pca_cache: tuple[list[np.ndarray | None], list[np.ndarray | None]] | None = None,
    n_pca: int = 0,
    pca_risk_mult: float = 0.0,
    idio_var_frac: float = 1.0,
    extra_neutral_mats: list[np.ndarray] | None = None,
    tail_deadzone: float = 0.0,
    base_gross: float = 1.80,
    l1_cost_bps: float = 5.0,
    ic_daily: float = 0.025,
    vol_target_ann: float | None = None,
    vol_deadband: float = 0.12,
    vol_ema: float = 0.25,
    vol_scale_bounds: tuple[float, float] = (0.50, 1.80),
    max_single_w: float = 0.025,
    max_gross: float = 2.40,
    max_adv_frac: float = 0.05,
    n_iter: int = 35,
) -> np.ndarray:
    """Calibrated Block-Woodbury PCA-ADMM L1-QP with exact Cw=0 neutrality & inside-ADMM causal vol-targeting."""
    S_raw = score_df.to_numpy(dtype=np.float64)
    T, N = S_raw.shape
    sec_arr = np.asarray(sec_2d)
    sec_is_2d = sec_arr.ndim == 2
    uniq_secs = np.unique(sec_arr)
    K_sec = len(uniq_secs)
    sec_idx = np.searchsorted(uniq_secs, sec_arr)
    S_onehot = None if sec_is_2d else np.eye(K_sec, dtype=np.float64)[sec_idx].T

    l1_cost = l1_cost_bps / 1e4
    max_dw_mat = None if adv_mat is None else (max_adv_frac * np.maximum(np.nan_to_num(adv_mat, nan=50e6), 1e6)) / BOOK_SIZE
    W = np.zeros((T, N), dtype=np.float64)
    port_rets = np.zeros(T, dtype=np.float64)
    g_scale = 1.0

    use_pca_cfg = (pca_cache is not None) and (n_pca > 0) and (pca_risk_mult > 0.0)
    V_list = pca_cache[0] if use_pca_cfg else None
    lam_list = pca_cache[1] if use_pca_cfg else None

    for t in range(T):
        if t > 0:
            gp = float(np.dot(W[t - 1], r1_mat[t - 1]))
            port_rets[t - 1] = gp
            w_dr = W[t - 1] * (1.0 + r1_mat[t - 1]) / max(1.0 + gp, 0.25)
        else:
            w_dr = np.zeros(N, dtype=np.float64)

        if vol_target_ann is not None and t >= 30:
            v20 = float(np.std(port_rets[max(0, t - 20) : t], ddof=1)) * math.sqrt(ANN_DAYS)
            v63 = float(np.std(port_rets[max(0, t - 63) : t], ddof=1)) * math.sqrt(ANN_DAYS) if t >= 63 else v20
            vhat = max(0.5 * v20 + 0.5 * v63, 0.012)
            raw_sc = float(np.clip(vol_target_ann / vhat, vol_scale_bounds[0], vol_scale_bounds[1]))
            if abs(raw_sc - g_scale) / max(g_scale, 1e-6) > vol_deadband:
                g_scale = vol_ema * raw_sc + (1.0 - vol_ema) * g_scale

        tgt_gross_t = base_gross * g_scale
        sc_t = S_raw[t]
        act = np.isfinite(sc_t)
        n_act = int(act.sum())
        if n_act < 20:
            W[t] = w_dr
            continue

        z_sc = sc_t[act]
        sd_z = float(np.std(z_sc))
        if sd_z < 1e-12:
            W[t] = w_dr
            continue
        z_sc = (z_sc - float(np.mean(z_sc))) / sd_z
        if tail_deadzone > 0.0:
            ts = np.sign(z_sc) * np.maximum(np.abs(z_sc) - tail_deadzone, 0.0)
            ts_sd = float(np.std(ts))
            ts = (ts - float(np.mean(ts))) / ts_sd if ts_sd > 1e-12 else ts
        else:
            ts = z_sc

        sig = np.clip(np.nan_to_num(sigma_mat[t, act], nan=0.02), 0.005, 0.20)
        alpha = ic_daily * sig * ts
        beta = np.nan_to_num(beta_mat[t, act], nan=1.0)
        w0 = w_dr[act]

        if sec_is_2d:
            Sa = np.zeros((K_sec, n_act), dtype=np.float64)
            Sa[sec_idx[t, act], np.arange(n_act)] = 1.0
        else:
            Sa = S_onehot[:, act]
        vz = (sig - float(sig.mean())) / max(float(sig.std()), 1e-6)
        c_rows = [Sa[Sa.sum(axis=1) > 0], (beta - float(beta.mean())).reshape(1, -1), vz.reshape(1, -1)]
        if extra_neutral_mats:
            for em in extra_neutral_mats:
                ev = np.nan_to_num(em[t, act], nan=0.0)
                esd = float(np.std(ev))
                if esd > 1e-8:
                    c_rows.append(((ev - float(np.mean(ev))) / esd).reshape(1, -1))
        C = np.vstack(c_rows)
        K_c = C.shape[0]

        d_base = idio_var_frac * (sig ** 2)
        inv_d0 = 1.0 / d_base
        use_pca = (V_list is not None) and (V_list[t] is not None)
        if use_pca:
            k_eff = min(n_pca, V_list[t].shape[1])
            U0 = V_list[t][act, :k_eff] * np.sqrt(pca_risk_mult * lam_list[t][:k_eff])[None, :]
            AU0 = inv_d0[:, None] * U0
            S0 = np.eye(k_eff) + U0.T @ AU0
            d0_a = inv_d0 * alpha
            sig_inv_a = d0_a - AU0 @ np.linalg.solve(S0, U0.T @ d0_a)
            raw_g = float(np.abs(sig_inv_a).sum())
        else:
            raw_g = float(np.sum(np.abs(alpha) * inv_d0))
        gam_t = max(raw_g / max(tgt_gross_t, 0.15), 1.0)

        diag_q = gam_t * d_base
        rho = max(float(np.median(diag_q)) * 1.5, 1e-3)
        inv_D = 1.0 / (diag_q + rho)

        if use_pca:
            U = U0 * math.sqrt(gam_t)
            AU = inv_D[:, None] * U
            AU_Pinv = AU @ np.linalg.inv(np.eye(U.shape[1]) + U.T @ AU)
            ACt = inv_D[:, None] * C.T
            Hinv_Ct = ACt - AU_Pinv @ (U.T @ ACt)
            M = C @ Hinv_Ct
            M[np.arange(K_c), np.arange(K_c)] += 1e-10
            Hinv_Ct_Minv = Hinv_Ct @ np.linalg.inv(M)
        else:
            ACt = inv_D[:, None] * C.T
            M = C @ ACt
            M[np.arange(K_c), np.arange(K_c)] += 1e-10
            ACt_Minv = ACt @ np.linalg.inv(M)

        lo = np.full(n_act, -max_single_w, dtype=np.float64)
        hi = np.full(n_act, max_single_w, dtype=np.float64)
        if max_dw_mat is not None and t > 0:
            lo = np.maximum(lo, w0 - max_dw_mat[t, act])
            hi = np.minimum(hi, w0 + max_dw_mat[t, act])

        z_cur = w0.copy()
        u_cur = np.zeros(n_act, dtype=np.float64)
        tau = l1_cost / rho
        eff_max_g = min(max_gross, max(tgt_gross_t * 1.25, 2.00)) if vol_target_ann is not None else max_gross
        for _ in range(n_iter):
            d_rhs = inv_D * (alpha + rho * (z_cur - u_cur))
            if use_pca:
                h_rhs = d_rhs - AU_Pinv @ (U.T @ d_rhs)
                w_cur = h_rhs - Hinv_Ct_Minv @ (C @ h_rhs)
            else:
                w_cur = d_rhs - ACt_Minv @ (C @ d_rhs)
            v = w_cur + u_cur - w0
            z_next = np.clip(w0 + np.sign(v) * np.maximum(np.abs(v) - tau, 0.0), lo, hi)
            gr = float(np.abs(z_next).sum())
            if gr > eff_max_g:
                z_next *= eff_max_g / gr
            u_cur = u_cur + (w_cur - z_next)
            z_cur = z_next
        W[t, act] = z_cur
    return W


def solve_closed_form_l2_pca(
    score_df: pd.DataFrame,
    sigma_mat: np.ndarray,
    beta_mat: np.ndarray,
    sec_2d: np.ndarray,
    r1_mat: np.ndarray,
    pca_cache: tuple[list[np.ndarray | None], list[np.ndarray | None]] | None = None,
    n_pca: int = 40,
    pca_risk_mult: float = 1.0,
    idio_var_frac: float = 0.35,
    l2_mult: float = 0.0,
    base_gross: float = 1.80,
    ic_daily: float = 0.025,
    max_single_w: float = 0.025,
    max_gross: float = 2.00,
) -> np.ndarray:
    """Single-step closed-form Garleanu-Pedersen L2-cost PCA QP (l2_mult=0 gives frictionless aim portfolio)."""
    S_raw = score_df.to_numpy(dtype=np.float64)
    T, N = S_raw.shape
    sec_arr = np.asarray(sec_2d)
    sec_is_2d = sec_arr.ndim == 2
    uniq_secs = np.unique(sec_arr)
    K_sec = len(uniq_secs)
    sec_idx = np.searchsorted(uniq_secs, sec_arr)
    S_onehot = None if sec_is_2d else np.eye(K_sec, dtype=np.float64)[sec_idx].T
    W = np.zeros((T, N), dtype=np.float64)
    V_list = pca_cache[0] if (pca_cache is not None and n_pca > 0 and pca_risk_mult > 0.0) else None
    lam_list = pca_cache[1] if (pca_cache is not None and n_pca > 0 and pca_risk_mult > 0.0) else None

    for t in range(T):
        if t > 0:
            gp = float(np.dot(W[t - 1], r1_mat[t - 1]))
            w_dr = W[t - 1] * (1.0 + r1_mat[t - 1]) / max(1.0 + gp, 0.25)
        else:
            w_dr = np.zeros(N, dtype=np.float64)
        sc_t = S_raw[t]
        act = np.isfinite(sc_t)
        n_act = int(act.sum())
        if n_act < 20:
            W[t] = w_dr
            continue
        z_sc = sc_t[act]
        sd_z = float(np.std(z_sc))
        if sd_z < 1e-12:
            W[t] = w_dr
            continue
        ts = (z_sc - float(np.mean(z_sc))) / sd_z
        sig = np.clip(np.nan_to_num(sigma_mat[t, act], nan=0.02), 0.005, 0.20)
        alpha = ic_daily * sig * ts
        beta = np.nan_to_num(beta_mat[t, act], nan=1.0)
        w0 = w_dr[act]
        if sec_is_2d:
            Sa = np.zeros((K_sec, n_act), dtype=np.float64)
            Sa[sec_idx[t, act], np.arange(n_act)] = 1.0
        else:
            Sa = S_onehot[:, act]
        vz = (sig - float(sig.mean())) / max(float(sig.std()), 1e-6)
        C = np.vstack([Sa[Sa.sum(axis=1) > 0], (beta - float(beta.mean())).reshape(1, -1), vz.reshape(1, -1)])
        K_c = C.shape[0]
        d_base = idio_var_frac * (sig ** 2)
        inv_d0 = 1.0 / d_base
        use_pca = (V_list is not None) and (V_list[t] is not None)
        if use_pca:
            k_eff = min(n_pca, V_list[t].shape[1])
            U0 = V_list[t][act, :k_eff] * np.sqrt(pca_risk_mult * lam_list[t][:k_eff])[None, :]
            AU0 = inv_d0[:, None] * U0
            S0 = np.eye(k_eff) + U0.T @ AU0
            d0_a = inv_d0 * alpha
            raw_g = float(np.abs(d0_a - AU0 @ np.linalg.solve(S0, U0.T @ d0_a)).sum())
        else:
            raw_g = float(np.sum(np.abs(alpha) * inv_d0))
        gam_t = max(raw_g / max(base_gross, 0.15), 1.0)
        diag_q = gam_t * d_base
        lam_l2 = l2_mult * diag_q if l2_mult > 0.0 else 0.0
        inv_D = 1.0 / (diag_q + lam_l2)
        d_rhs = inv_D * (alpha + (lam_l2 * w0 if l2_mult > 0.0 else 0.0))
        if use_pca:
            U = U0 * math.sqrt(gam_t)
            AU = inv_D[:, None] * U
            AU_Pinv = AU @ np.linalg.inv(np.eye(U.shape[1]) + U.T @ AU)
            ACt = inv_D[:, None] * C.T
            Hinv_Ct = ACt - AU_Pinv @ (U.T @ ACt)
            M = C @ Hinv_Ct
            M[np.arange(K_c), np.arange(K_c)] += 1e-10
            h_rhs = d_rhs - AU_Pinv @ (U.T @ d_rhs)
            w_cur = h_rhs - Hinv_Ct @ np.linalg.solve(M, C @ h_rhs)
        else:
            ACt = inv_D[:, None] * C.T
            M = C @ ACt
            M[np.arange(K_c), np.arange(K_c)] += 1e-10
            w_cur = d_rhs - ACt @ np.linalg.solve(M, C @ d_rhs)
        w_cur = np.clip(w_cur, -max_single_w, max_single_w)
        gr = float(np.abs(w_cur).sum())
        if gr > max_gross:
            w_cur *= max_gross / gr
        W[t, act] = w_cur
    return W


# --- Run Section 1 Forensics on CTX ---
t_f = time.time()
PCA252_CACHE = precompute_causal_ewma_pca(r1_np, n_pca=40, window=252, rebal=21, halflife=126.0)
z_raw_f = _xs_z(CTX.scores["raw_t1"])
z_r1_f = _xs_z(CTX.scores["risk_t1"])
z_r5_f = _xs_z(CTX.scores["risk_t5"])
z_ew3_f = (z_raw_f + z_r1_f + z_r5_f) / 3.0
z_kal3_f = 0.50 * z_r5_f + 0.35 * _causal_kalman(z_r1_f, 0.30, 0.88) + 0.15 * _causal_kalman(z_raw_f, 0.30, 0.88)

# 1A. Signal IC by Era
sig_era_rows = []
for exp in ("raw_t1", "risk_t1", "risk_t5"):
    sc = CTX.scores[exp]
    ic1 = sc.corrwith(CTX.ret1d_df, axis=1, method="spearman")
    rk = sc.rank(axis=1, pct=True)
    ac1 = rk.corrwith(rk.shift(1), axis=1)
    for ename, (d0, d1) in ERAS_FORENSICS.items():
        m = (CTX.dates >= d0) & (CTX.dates <= d1)
        sig_era_rows.append({
            "Model": exp, "Era": ename, "Days": int(m.sum()),
            "IC_1d": round(float(ic1.loc[m].mean()), 4),
            "ICIR_1d": round(_sh_ann(ic1.loc[m].dropna()), 2),
            "RankAC1": round(float(ac1.loc[m].mean()), 3),
        })
df_forensics_ic = pd.DataFrame(sig_era_rows)

# 1B. PCA-40 Aim Portfolio Lag-Decay Audit (t+0..t+5)
lag_rows = []
m_pre = (CTX.dates >= "2011-01-03") & (CTX.dates <= "2016-05-31")
m_st = (CTX.dates >= "2016-06-01") & (CTX.dates <= "2020-02-28")
m_po = (CTX.dates >= "2020-03-02") & (CTX.dates <= "2024-12-31")
for snm, sc in [("risk_t1", z_r1_f), ("EW3", z_ew3_f), ("Kal3", z_kal3_f), ("risk_t5", z_r5_f)]:
    W_aim = solve_closed_form_l2_pca(sc, sig_np, bet_np, CTX.sectors, r1_np, pca_cache=PCA252_CACHE, n_pca=40, l2_mult=0.0)
    for k in (0, 1, 2, 3, 4, 5):
        Wk = np.zeros_like(W_aim)
        Wk[k:] = W_aim[: len(W_aim) - k]
        rg = pd.Series(np.einsum("ij,ij->i", Wk, r1_np), index=CTX.dates)
        lag_rows.append({
            "Signal": snm, "Delay_k": k,
            "Full_GrossSh": round(_sh_ann(rg.iloc[sl_oos]), 3),
            "Pre_GrossSh": round(_sh_ann(rg.loc[m_pre]), 3),
            "Stall_GrossSh": round(_sh_ann(rg.loc[m_st]), 3),
            "Post_GrossSh": round(_sh_ann(rg.loc[m_po]), 3),
        })
df_forensics_lag = pd.DataFrame(lag_rows)

# 1C. Gross vs Cost Drag by Era on Prior Flagship & v27 G5
era_cost_rows = []
for ref_nm in ("P3C_ENS_Cross_Hier_DualParadigm", "v27_G_HierBest_G5"):
    for ename, (d0, d1) in ERAS_FORENSICS.items():
        m = (CTX.dates >= d0) & (CTX.dates <= d1)
        rg = BTS2[ref_nm]["gross"].loc[m]
        r5 = BTS5[ref_nm]["net"].loc[m]
        era_cost_rows.append({
            "Strategy": ref_nm, "Era": ename,
            "GrossRet(%)": round(float(rg.mean() * ANN_DAYS * 100.0), 2),
            "TC5(%)": round(float((rg - r5).mean() * ANN_DAYS * 100.0), 2),
            "Gross_Sh": round(_sh_ann(rg), 3), "Net5_Sh": round(_sh_ann(r5), 3),
            "1Way(%/d)": round(float(BTS2[ref_nm]["traded"].loc[m].mean() * 50.0), 2),
        })
df_forensics_era = pd.DataFrame(era_cost_rows)

print(f"[Cell 10] Section 1 Forensics completed in {time.time() - t_f:.1f}s")
print("\n=== 1A. SIGNAL SPEARMAN IC BY ERA (2016-06..2020-02 STALL HALVED IC) ===")
print(df_forensics_ic.to_string(index=False))
print("\n=== 1B. PCA-40 AIM PORTFOLIO LAG-DECAY (85-92% OF STALL ALPHA VANISHES BY t+1) ===")
print(df_forensics_lag[df_forensics_lag["Delay_k"].isin([0, 1, 2, 5])].to_string(index=False))
print("\n=== 1C. GROSS ALPHA vs COST DRAG BY ERA (TURNOVER FELL >50% IN STALL) ===")
print(df_forensics_era.to_string(index=False))

# %%%% [21] markdown (3 lines)
## Cell 11 — High-Sharpe Cost-Resilient PCA-ADMM Frontier, Ablation Ladder & 14-Fold Evaluation

Executes the 4 causal upgrades (`dz=0.0 + L1=5bp`, Inside-ADMM causal 4% Vol-Targeting, PIT Size/Liquidity neutrality, and Soft-PCA30 / Full-PCA40 statistical factor risk models) + Net-5bps ERC ensembles (`R6_ENS_Core4_InVT_ERC`, `R6_ENS_Core4_Return150x`, `R6_ENS_DualHorizon_Net2Champ_ERC`) with Ledoit-Wolf significance vs `P3C_ENS_Cross_Hier_DualParadigm` and 14-fold Net5 stability.

# %%%% [22] code (104 lines)
# [Cell 11] High-Sharpe Cost-Resilient PCA-ADMM Frontier & 14-Fold Evaluation
t_r6 = time.time()
R6_DIR = CTX.out_dir / "regime_forensics_opt_nb"
R6_DIR.mkdir(parents=True, exist_ok=True)

ldv_np = np.log1p(np.maximum(np.nan_to_num(adv_np, nan=50e6), 1e6))
z_r1r5_f = 0.55 * z_r1_f + 0.45 * z_r5_f

def _run_f_admm(sc, **kw):
    return solve_factor_risk_admm(sc, sig_np, bet_np, CTX.sectors, r1_np, adv_mat=adv_np, **kw)

r6_ports: dict[str, tuple[str, np.ndarray]] = {
    "REF_v27_G_HierBest_G5": ("Reference_Baseline", final_portfolios["v27_G_HierBest_G5"][1]),
    "REF_P3C_Flagship_HierDP": ("Reference_Baseline", final_portfolios["P3C_ENS_Cross_Hier_DualParadigm"][1]),
    "CEIL_PCA40_EW3_L1_0bp": ("Structural_Ceiling", solve_closed_form_l2_pca(z_ew3_f, sig_np, bet_np, CTX.sectors, r1_np, pca_cache=PCA252_CACHE, n_pca=40, l2_mult=0.0)),
    "CF_L2_GP_PCA40_Kal3_m8": ("L2_Comparison", solve_closed_form_l2_pca(z_kal3_f, sig_np, bet_np, CTX.sectors, r1_np, pca_cache=PCA252_CACHE, n_pca=40, l2_mult=8.0)),
    "R1_DZ0_Kal3_L1_5bp": ("Ablation_Ladder", _run_f_admm(z_kal3_f, l1_cost_bps=5.0)),
    "R2_DZ0_Kal3_InVT4_L1_5bp": ("Ablation_Ladder", _run_f_admm(z_kal3_f, l1_cost_bps=5.0, vol_target_ann=0.04)),
    "R3_DZ0_Kal3+Sz_InVT4_L1_5bp": ("Ablation_Ladder", _run_f_admm(z_kal3_f, extra_neutral_mats=[ldv_np], l1_cost_bps=5.0, vol_target_ann=0.04)),
    "R4_SPCA30_Kal3+Sz_InVT4_L1_5bp": ("Ablation_Ladder", _run_f_admm(z_kal3_f, pca_cache=PCA252_CACHE, n_pca=30, pca_risk_mult=0.25, idio_var_frac=0.75, extra_neutral_mats=[ldv_np], l1_cost_bps=5.0, vol_target_ann=0.04)),
    "R5_PCA40_Kal3+Sz_InVT4_L1_4.5bp": ("Ablation_Ladder", _run_f_admm(z_kal3_f, pca_cache=PCA252_CACHE, n_pca=40, pca_risk_mult=1.0, idio_var_frac=0.35, extra_neutral_mats=[ldv_np], l1_cost_bps=4.5, vol_target_ann=0.04)),
    "R5_PCA40_Kal3+Sz_InVT4_L1_5bp": ("Single_Sleeve", _run_f_admm(z_kal3_f, pca_cache=PCA252_CACHE, n_pca=40, pca_risk_mult=1.0, idio_var_frac=0.35, extra_neutral_mats=[ldv_np], l1_cost_bps=5.0, vol_target_ann=0.04)),
    "FAST_PCA40_r1r5+Sz_InVT4_L1_3bp": ("Fast_Net2_Frontier", _run_f_admm(z_r1r5_f, pca_cache=PCA252_CACHE, n_pca=40, pca_risk_mult=1.0, idio_var_frac=0.35, extra_neutral_mats=[ldv_np], l1_cost_bps=3.0, vol_target_ann=0.04)),
    "FAST_PCA40_r1r5+Sz_InVT4_L1_2bp": ("Fast_Net2_Frontier", _run_f_admm(z_r1r5_f, pca_cache=PCA252_CACHE, n_pca=40, pca_risk_mult=1.0, idio_var_frac=0.35, extra_neutral_mats=[ldv_np], l1_cost_bps=2.0, vol_target_ann=0.04)),
}

# Build strictly causal Net-5bps ERC ensembles (purge=6, warmup=252)
r6_w_pool = {k: v[1] for k, v in r6_ports.items()}
r6_r5_pool = pd.DataFrame({
    k: backtest_weights_daily_full(W, r1_np, CTX.dates, cost_bps=5.0)["net"]
    for k, W in r6_w_pool.items()
}, index=CTX.dates)

core4_cols = ["R2_DZ0_Kal3_InVT4_L1_5bp", "R3_DZ0_Kal3+Sz_InVT4_L1_5bp", "R4_SPCA30_Kal3+Sz_InVT4_L1_5bp", "R5_PCA40_Kal3+Sz_InVT4_L1_4.5bp"]
sch_core4 = _causal_erc_schedule(r6_r5_pool[core4_cols], CTX.dates, w_max=0.45, ema_alpha=0.40, hyst_tau=0.02)
W_core4_erc = _consolidate(sch_core4, r6_w_pool)
W_core4_150x = _apply_constraints_pit(1.50 * W_core4_erc, adv_np=adv_np, r1d_np=r1_np, max_single_w=0.030, max_gross=2.80, max_abs_beta=None, max_sector_net=None, max_adv_frac=0.05)

dual_cols = ["R3_DZ0_Kal3+Sz_InVT4_L1_5bp", "R4_SPCA30_Kal3+Sz_InVT4_L1_5bp", "R5_PCA40_Kal3+Sz_InVT4_L1_5bp", "FAST_PCA40_r1r5+Sz_InVT4_L1_2bp"]
sch_dual = _causal_erc_schedule(r6_r5_pool[dual_cols], CTX.dates, w_max=0.45, ema_alpha=0.40, hyst_tau=0.02)
W_dual_erc = _consolidate(sch_dual, r6_w_pool)

r6_ports["R6_ENS_Core4_InVT_ERC"] = ("Champion_Ensemble", W_core4_erc)
r6_ports["R6_ENS_Core4_Return150x"] = ("Champion_Ensemble", W_core4_150x)
r6_ports["R6_ENS_DualHorizon_Net2Champ_ERC"] = ("Champion_Ensemble", W_dual_erc)

# Evaluate full metrics, Stall sub-period, FF6 Alpha5, Ledoit-Wolf vs Prior Flagship & 14-fold Net5
R6_BT2, R6_BT5 = {}, {}
for nm, (_grp, W) in r6_ports.items():
    R6_BT2[nm] = backtest_weights_daily_full(W, r1_np, CTX.dates, cost_bps=2.0, adv20_np=adv_np, sigma_np=sig_np, rf_np=rf_np)
    R6_BT5[nm] = backtest_weights_daily_full(W, r1_np, CTX.dates, cost_bps=5.0, adv20_np=adv_np, sigma_np=sig_np, rf_np=rf_np)

ff_oos = CTX.ff6_df.iloc[sl_oos]
X_ff = np.column_stack([np.ones(len(ff_oos)), ff_oos["mktrf"], ff_oos["smb"], ff_oos["hml"], ff_oos["rmw"], ff_oos["cma"], ff_oos["umd"]])
rf_oos = ff_oos["rf"].to_numpy(dtype=np.float64)
fl_r5_ref = R6_BT5["REF_P3C_Flagship_HierDP"]["net"].iloc[sl_oos].to_numpy(dtype=np.float64)

r6_rows = []
for nm, (grp, _W) in r6_ports.items():
    rg = R6_BT2[nm]["gross"].iloc[sl_oos]
    r2 = R6_BT2[nm]["net"].iloc[sl_oos]
    r5 = R6_BT5[nm]["net"].iloc[sl_oos]
    ra5 = R6_BT5[nm]["net_allin"].iloc[sl_oos]
    nav5 = (1.0 + r5.clip(lower=-0.95)).cumprod()
    cagr5 = float((nav5.iloc[-1] ** (ANN_DAYS / len(r5)) - 1.0) * 100.0)
    mdd5 = float(-(nav5 / np.maximum.accumulate(np.maximum(nav5, 1.0)) - 1.0).min() * 100.0)
    d1w = float(R6_BT2[nm]["traded"].iloc[sl_oos].mean() * 50.0)
    b5, t5 = _newey_west_ols(r5.to_numpy(dtype=np.float64) - rf_oos, X_ff)
    d_fl, z_fl, p_fl = _ledoit_wolf_test(r5.to_numpy(dtype=np.float64), fl_r5_ref)
    r6_rows.append({
        "Strategy": nm, "Group": grp,
        "Gross_Sh": round(_sh_ann(rg), 3), "Net2_Sh": round(_sh_ann(r2), 3), "Net5_Sh": round(_sh_ann(r5), 3),
        "AllIn5_Sh": round(_sh_ann(ra5), 3), "HAC5_Sh": round(_lo_hac_sharpe(r5), 3),
        "CAGR5(%)": round(cagr5, 2), "MDD5(%)": round(mdd5, 2), "1Way(%/d)": round(d1w, 2),
        "FF6_A5(%)": round(float(b5[0] * ANN_DAYS * 100.0), 2), "FF6_t": round(float(t5[0]), 2),
        "Pre_N5": round(_sh_ann(R6_BT5[nm]["net"].loc[m_pre]), 2),
        "Stall_N5": round(_sh_ann(R6_BT5[nm]["net"].loc[m_st]), 2),
        "Post_N5": round(_sh_ann(R6_BT5[nm]["net"].loc[m_po]), 2),
        "LW_dN5_vs_Fl": round(d_fl, 3), "LW_p_vs_Fl": round(p_fl, 4),
    })
df_r6_lb = pd.DataFrame(r6_rows).sort_values("Net5_Sh", ascending=False).reset_index(drop=True)
df_r6_lb.to_csv(R6_DIR / "regime_forensics_frontier_leaderboard.csv", index=False)

# 14-Fold Net5 Stability Table
folds_oos = sorted(CTX.fold_ser.iloc[sl_oos].dropna().unique().tolist())
fold_rows = []
for nm in ("R6_ENS_Core4_InVT_ERC", "R6_ENS_Core4_Return150x", "R6_ENS_DualHorizon_Net2Champ_ERC", "REF_P3C_Flagship_HierDP", "REF_v27_G_HierBest_G5"):
    r5s = R6_BT5[nm]["net"]
    rd = {"Strategy": nm}
    vals = []
    for fd in folds_oos:
        mask = (CTX.fold_ser == fd) & (np.arange(len(CTX.dates)) >= WARMUP_DAYS)
        v = _sh_ann(r5s.loc[mask])
        rd[fd.replace("fold_", "F")] = round(v, 2)
        vals.append(v)
    rd["Pos"] = f"{sum(v > 0 for v in vals)}/{len(vals)}"
    rd["Stall(07-09)"] = round(float(np.mean([rd["F07"], rd["F08"], rd["F09"]])), 2)
    fold_rows.append(rd)
df_r6_folds = pd.DataFrame(fold_rows)

print(f"=== HIGH-SHARPE COST-RESILIENT FRONTIER LEADERBOARD (Completed in {time.time() - t_r6:.1f}s) ===")
print(df_r6_lb.drop(columns=["Group"]).to_string(index=False))
print("\n=== 14-FOLD WALK-FORWARD NET5 STABILITY (HIGHLIGHTING STALL FOLDS F07-F09) ===")
print(df_r6_folds.to_string(index=False))

# %%%% [23] markdown (3 lines)
## Cell 12 — Regime Forensics, Causal Pareto Frontier, $20M Era PnL & 14-Fold Stability Charts

Visualizes the 2016–2020 lag-decay root cause, the Net2/Net5 causal Pareto frontier, `$20M` compounded Net5 PnL across the shaded `2016-06..2020-02` stall era, underwater drawdowns, 14-fold Net5 turnaround, and the incremental causal upgrade ladder.

# %%%% [24] code (107 lines)
# [Cell 12] Inline Visual Diagnostics: Forensics, Frontier, $20M Era PnL & 14-Fold Stability
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})
oos_dates = CTX.dates[sl_oos]

# Figure A (2x2): Forensics IC Collapse, Stall Lag-Decay, Net2 & Net5 Causal Pareto Frontier
fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
ax1, ax2, ax3, ax4 = axes.ravel()

eras_ord = ["Pre_11_16", "Stall_16_20", "Post_20_24"]
x = np.arange(len(eras_ord))
w = 0.24
for i, (mod, col) in enumerate([("raw_t1", "#1f77b4"), ("risk_t1", "#2ca02c"), ("risk_t5", "#ff7f0e")]):
    sub = df_forensics_ic[df_forensics_ic["Model"] == mod].set_index("Era")
    ax1.bar(x + (i - 1) * w, [sub.loc[e, "IC_1d"] for e in eras_ord], width=w, label=f"{mod} IC_1d", color=col)
ax1.set_xticks(x); ax1.set_xticklabels(["Pre (2011-16)", "Stall (2016-20)", "Post (2020-24)"])
ax1.set_ylabel("Mean Daily Spearman IC"); ax1.set_title("1A. Signal IC Compression Across All 3 Neural Models"); ax1.legend(fontsize=8)

for snm, col, ls in [("risk_t1", "#2ca02c", "-"), ("EW3", "#1f77b4", "-"), ("Kal3", "#9467bd", "--"), ("risk_t5", "#ff7f0e", ":")]:
    sub = df_forensics_lag[df_forensics_lag["Signal"] == snm]
    ax2.plot(sub["Delay_k"], sub["Stall_GrossSh"], marker="o", color=col, linestyle=ls, lw=1.8, label=f"{snm} (Stall 16-20)")
ax2.axhline(0.0, color="black", lw=0.8)
ax2.set_xlabel("Execution Delay (Trading Days k)"); ax2.set_ylabel("PCA-40 Aim Gross Sharpe")
ax2.set_title("1B. Stall Era Lag-Decay: 85-92% of Alpha Evaporates by t+1"); ax2.legend(fontsize=8)

grp_st = {
    "Reference_Baseline": ("#d62728", "X", 90), "L2_Comparison": ("#8c564b", "v", 70),
    "Ablation_Ladder": ("#1f77b4", "o", 60), "Single_Sleeve": ("#17becf", "s", 55),
    "Fast_Net2_Frontier": ("#ff7f0e", "D", 70), "Champion_Ensemble": ("#2ca02c", "*", 165),
}
for ax, ycol, ttl in [(ax3, "Net2_Sh", "1C. Causal Frontier: Net2 Sharpe vs Turnover"), (ax4, "Net5_Sh", "1D. Causal Frontier: Net5 Sharpe vs Turnover")]:
    ax.axvspan(0, 30.0, color="#2ca02c", alpha=0.05)
    ax.axvline(30.0, color="#d62728", ls="--", lw=1.1, label="30%/d Cap")
    ax.axhline(2.00, color="#2ca02c", ls="--", lw=1.1, label="Target 2.00")
    for grp, (col, mk, sz) in grp_st.items():
        sub = df_r6_lb[(df_r6_lb["Group"] == grp) & (df_r6_lb["1Way(%/d)"] <= 40.0)]
        if not sub.empty:
            ax.scatter(sub["1Way(%/d)"], sub[ycol], c=col, marker=mk, s=sz, label=grp, alpha=0.90, edgecolors="black", linewidths=0.4)
    for k, lbl, off2, off5 in [
        ("R6_ENS_Core4_InVT_ERC", "Core4 InVT ERC", (8, 10), (-14, 12)),
        ("R6_ENS_DualHorizon_Net2Champ_ERC", "DualH Net2Champ", (8, -12), (8, -8)),
        ("FAST_PCA40_r1r5+Sz_InVT4_L1_2bp", "PCA40 Fast L1=2bp", (-92, -16), (-92, -4)),
        ("REF_P3C_Flagship_HierDP", "Prior Flagship", (8, -10), (8, -10)),
        ("REF_v27_G_HierBest_G5", "v27 G5", (-65, 8), (-65, 10)),
    ]:
        r = df_r6_lb[df_r6_lb["Strategy"] == k].iloc[0]
        ax.annotate(lbl, (r["1Way(%/d)"], r[ycol]), xytext=off2 if ycol == "Net2_Sh" else off5, textcoords="offset points", fontsize=7.5, fontweight="bold" if k.startswith("R6_") else "normal")
    ax.set_xlabel("Daily 1-Way Turnover (% of Book)"); ax.set_ylabel(ycol); ax.set_title(ttl); ax.set_xlim(0, 38)
ax3.legend(loc="lower right", fontsize=7.0, ncol=2)
plt.tight_layout()
plt.savefig(R6_DIR / "figA_forensics_and_pareto_frontier.png", dpi=150)
plt.show()

# Figure B (2x2): $20M Net5 PnL with Stall Shading, Underwater DD, 14-Fold Net5 Bars & Ablation Ladder
fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
ax1, ax2, ax3, ax4 = axes.ravel()
book_m = BOOK_SIZE / 1e6
st_s, st_e = pd.Timestamp("2016-06-01"), pd.Timestamp("2020-02-28")
ax1.axvspan(st_s, st_e, color="#d62728", alpha=0.08, label="Stall Era (2016-06..2020-02)")
ax2.axvspan(st_s, st_e, color="#d62728", alpha=0.08)
lb_m = df_r6_lb.set_index("Strategy")
for k, lbl, col, ls, lw in [
    ("R6_ENS_Core4_InVT_ERC", f"Core4 InVT ERC (N5={lb_m.loc['R6_ENS_Core4_InVT_ERC','Net5_Sh']:.3f})", "#2ca02c", "-", 2.0),
    ("R6_ENS_Core4_Return150x", f"Core4 1.5x CAGR (N5={lb_m.loc['R6_ENS_Core4_Return150x','Net5_Sh']:.3f})", "#1f77b4", "-", 1.7),
    ("R6_ENS_DualHorizon_Net2Champ_ERC", f"DualH Net2Champ (N2={lb_m.loc['R6_ENS_DualHorizon_Net2Champ_ERC','Net2_Sh']:.2f})", "#9467bd", "--", 1.5),
    ("REF_P3C_Flagship_HierDP", f"Prior Flagship (N5={lb_m.loc['REF_P3C_Flagship_HierDP','Net5_Sh']:.2f})", "#ff7f0e", ":", 1.8),
    ("REF_v27_G_HierBest_G5", f"v27 G_HierBest_G5 (N5={lb_m.loc['REF_v27_G_HierBest_G5','Net5_Sh']:.2f})", "#d62728", ":", 1.5),
]:
    r5 = R6_BT5[k]["net"].iloc[sl_oos]
    nav5 = (1.0 + r5.clip(lower=-0.95)).cumprod()
    pnl5 = book_m * (nav5 - 1.0)
    dd5 = (nav5 / np.maximum.accumulate(np.maximum(nav5, 1.0)) - 1.0) * 100.0
    ax1.plot(oos_dates, pnl5, label=f"{lbl}: +USD {pnl5.iloc[-1]:.1f}M", color=col, ls=ls, lw=lw)
    ax2.plot(oos_dates, dd5, label=f"{lbl} (Max {dd5.min():.1f}%)", color=col, ls=ls, lw=lw)
ax1.set_title("2A. Compounded Net PnL @ 5 bps (USD M on 20M Book)"); ax1.set_ylabel("PnL (USD M)"); ax1.legend(loc="upper left", fontsize=7.3)
ax2.set_title("2B. Underwater Drawdown @ 5 bps (%)"); ax2.set_ylabel("Drawdown (%)"); ax2.legend(loc="lower left", fontsize=7.3)

f_cols = [c for c in df_r6_folds.columns if c.startswith("F")]
f_idx = df_r6_folds.set_index("Strategy")
xf = np.arange(len(f_cols)); wf = 0.26
ax3.axvspan(5.5, 8.5, color="#d62728", alpha=0.08, label="Stall Folds (F07-F09)")
for j, (k, lbl, col) in enumerate([("R6_ENS_Core4_InVT_ERC", "Core4 InVT ERC (13/14 Pos)", "#2ca02c"), ("REF_P3C_Flagship_HierDP", "Prior Flagship (10/14 Pos)", "#ff7f0e"), ("REF_v27_G_HierBest_G5", "v27 G_HierBest_G5", "#d62728")]):
    ax3.bar(xf + (j - 1) * wf, [float(f_idx.loc[k, c]) for c in f_cols], width=wf, label=lbl, color=col, alpha=0.90)
ax3.axhline(0.0, color="black", lw=0.8); ax3.set_xticks(xf); ax3.set_xticklabels(f_cols, fontsize=8)
ax3.set_ylabel("Fold Net5 Sharpe"); ax3.set_title("2C. 14-Fold Walk-Forward Net5 Stability (2011-2024)"); ax3.legend(fontsize=7.6)

ladder = [
    ("01_v27_G5_Base", "REF_v27_G_HierBest_G5"),
    ("02_Prior_Flagship", "REF_P3C_Flagship_HierDP"),
    ("03_+DZ0_L1_5bp", "R1_DZ0_Kal3_L1_5bp"),
    ("04_+InADMM_VolTgt4%", "R2_DZ0_Kal3_InVT4_L1_5bp"),
    ("05_+Size_Neutral", "R3_DZ0_Kal3+Sz_InVT4_L1_5bp"),
    ("06_+Soft_PCA30", "R4_SPCA30_Kal3+Sz_InVT4_L1_5bp"),
    ("07_+Full_PCA40", "R5_PCA40_Kal3+Sz_InVT4_L1_4.5bp"),
    ("08_+Core4_ERC", "R6_ENS_Core4_InVT_ERC"),
    ("09_+DualH_Net2Champ", "R6_ENS_DualHorizon_Net2Champ_ERC"),
]
yp = np.arange(len(ladder))
ax4.barh(yp - 0.18, [lb_m.loc[k, "Net2_Sh"] for _, k in ladder], height=0.35, label="Net @ 2 bps", color="#1f77b4")
ax4.barh(yp + 0.18, [lb_m.loc[k, "Net5_Sh"] for _, k in ladder], height=0.35, label="Net @ 5 bps", color="#2ca02c")
ax4.axvline(1.309, color="#ff7f0e", ls=":", lw=1.2, label="Prior Flagship Net5 (1.31)")
ax4.axvline(2.00, color="#2ca02c", ls="--", lw=1.0, alpha=0.7, label="Target 2.00")
ax4.set_yticks(yp); ax4.set_yticklabels([lbl for lbl, _ in ladder], fontsize=8); ax4.invert_yaxis()
ax4.set_xlim(0.0, 2.28); ax4.set_xlabel("OOS Sharpe Ratio"); ax4.set_title("2D. Incremental Causal Upgrade Ladder"); ax4.legend(loc="upper right", fontsize=7.5)
plt.tight_layout()
plt.savefig(R6_DIR / "figB_era_pnl_folds_and_ladder.png", dpi=150)
plt.show()
print(f"[Saved] {R6_DIR / 'figA_forensics_and_pareto_frontier.png'} & figB_era_pnl_folds_and_ladder.png")
