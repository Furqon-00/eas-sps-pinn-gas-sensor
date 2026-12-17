"""Pembaca lengkap, pemeriksaan kualitas, interpolasi grid seragam, dan cache 3 dataset UCI.

Menyediakan antarmuka standar kit starter untuk:
- UCI 322 (`load_uci322_raw`, `interpolate_uniform_100hz`, `cache_322`)
- UCI 308 (`load_uci308`, `export_uci308_processed`)
- UCI 270 (`load_uci270`, `export_uci270_processed`)
"""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CACHE_DIR,
    PROCESSED_DIR,
    UCI270_CLASS_MAP,
    UCI308_FS_PINN,
    UCI308_FS_RAW,
    UCI322_FS_FINAL,
    UCI322_FS_RAW,
    UCI322_NUM_SENSORS,
    UCI322_TRAIN_END_S,
    UCI322_VAL_START_S,
    UCI322_WARMUP_END_S,
    get_data_dir,
)
from src.dsp.filters import decimate_two_stage, fir_decimate_stage, median_filter


def _resolve_data_dir(data_dir: str | Path | None) -> Path:
    return get_data_dir() if data_dir is None else Path(data_dir)


def _normalize_mixture_name(mixture: str) -> tuple[str, str, str]:
    key = mixture.strip().lower()
    if key in ("co", "ethylene_co", "ethylene-co"):
        return "CO", "ethylene_CO.txt", "CO"
    if key in ("ch4", "methane", "ethylene_methane", "ethylene-methane"):
        return "methane", "ethylene_methane.txt", "CH4"
    raise ValueError(f"Nama campuran UCI 322 tidak dikenal: {mixture!r}")


def load_uci322_raw(mixture: str = "CO", data_dir: str | Path | None = None) -> dict[str, Any]:
    """Muat berkas mentah UCI 322 (100 Hz) dan hitung statistik kualitas data."""
    root = _resolve_data_dir(data_dir)
    mix_tag, filename, gas1_name = _normalize_mixture_name(mixture)
    path = root / "uci322" / filename
    if not path.exists():
        raise FileNotFoundError(f"Berkas UCI 322 tidak ditemukan: {path}")

    df = pd.read_csv(path, sep=r"\s+", skiprows=1, header=None, dtype=np.float64)
    arr = df.to_numpy()
    t = arr[:, 0]
    c_gas1 = arr[:, 1]
    c_c2h4 = arr[:, 2]
    S = arr[:, 3 : 3 + UCI322_NUM_SENSORS]

    dt = np.diff(t)
    dt_zero = int(np.sum(np.abs(dt) < 1e-9))
    dt_001 = int(np.sum(np.abs(dt - 0.01) < 1e-4))
    dt_002 = int(np.sum(np.abs(dt - 0.02) < 1e-4))
    dt_other = int(len(dt) - dt_zero - dt_001 - dt_002)

    mask_2000 = t[:-1] < 2000.0
    dt_2000 = dt[mask_2000]
    dt_2000_zero = int(np.sum(np.abs(dt_2000) < 1e-9))
    dt_2000_001 = int(np.sum(np.abs(dt_2000 - 0.01) < 1e-4))
    dt_2000_002 = int(np.sum(np.abs(dt_2000 - 0.02) < 1e-4))

    post_mask = t >= UCI322_WARMUP_END_S
    channel_quality: list[dict[str, Any]] = []
    bad_channels_1idx: list[int] = []
    for idx in range(UCI322_NUM_SENSORS):
        col = S[:, idx]
        col_post = S[post_mask, idx]
        frac_le0 = float(np.mean(col <= 0.0))
        frac_post_le0 = float(np.mean(col_post <= 0.0))
        cmin = float(np.min(col))
        cmax = float(np.max(col))
        pmin = float(np.min(col_post))
        pmax = float(np.max(col_post))
        is_faulty = frac_post_le0 > 0.0 or frac_le0 > 0.05
        if is_faulty:
            bad_channels_1idx.append(idx + 1)
        channel_quality.append(
            {
                "channel_1idx": idx + 1,
                "frac_le_zero": frac_le0,
                "frac_post_warmup_le_zero": frac_post_le0,
                "min": cmin,
                "max": cmax,
                "post_warmup_min": pmin,
                "post_warmup_max": pmax,
                "is_faulty": is_faulty,
            }
        )

    return {
        "mixture": mix_tag,
        "gas1_name": gas1_name,
        "path": str(path),
        "n_rows": int(arr.shape[0]),
        "duration_s": float(t[-1] - t[0]),
        "t": t,
        "c_gas1": c_gas1,
        "c_c2h4": c_c2h4,
        "S": S,
        "dt_stats": {
            "total_intervals": int(len(dt)),
            "dt_zero": dt_zero,
            "dt_001": dt_001,
            "dt_002": dt_002,
            "dt_other": dt_other,
            "first_2000s": {
                "total_intervals": int(len(dt_2000)),
                "dt_zero": dt_2000_zero,
                "dt_001": dt_2000_001,
                "dt_002": dt_2000_002,
            },
        },
        "channel_quality": channel_quality,
        "bad_channels_1idx": bad_channels_1idx,
    }


def interpolate_uniform_100hz(
    t_raw: np.ndarray,
    c1_raw: np.ndarray,
    c2_raw: np.ndarray,
    S_raw: np.ndarray,
    fs: float = UCI322_FS_RAW,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Interpolasikan rekaman UCI 322 ke grid seragam 100 Hz.

    Cap waktu duplikat dirata-ratakan pada pembacaan sensor; set point memakai
    zero-order hold agar tangga konsentrasi tetap tajam.
    """
    t_uniq, inv, counts = np.unique(t_raw, return_inverse=True, return_counts=True)
    n_uniq = len(t_uniq)
    S_uniq = np.empty((n_uniq, S_raw.shape[1]), dtype=np.float64)
    for c in range(S_raw.shape[1]):
        S_uniq[:, c] = np.bincount(inv, weights=S_raw[:, c], minlength=n_uniq) / counts

    c1_uniq = np.empty(n_uniq, dtype=np.float64)
    c2_uniq = np.empty(n_uniq, dtype=np.float64)
    c1_uniq[inv] = c1_raw
    c2_uniq[inv] = c2_raw

    n_grid = int(np.floor(t_uniq[-1] * fs)) + 1
    t_u = np.arange(n_grid, dtype=np.float64) / fs

    S_u = np.empty((n_grid, S_raw.shape[1]), dtype=np.float64)
    for c in range(S_raw.shape[1]):
        S_u[:, c] = np.interp(t_u, t_uniq, S_uniq[:, c])

    idx_zoh = np.clip(np.searchsorted(t_uniq, t_u, side="right") - 1, 0, n_uniq - 1)
    c1_u = c1_uniq[idx_zoh]
    c2_u = c2_uniq[idx_zoh]

    dt_raw = np.diff(t_raw)
    stats = {
        "n_raw": int(len(t_raw)),
        "n_unique_timestamps": int(n_uniq),
        "n_uniform_grid": int(n_grid),
        "n_duplicates": int(np.sum(np.abs(dt_raw) < 1e-9)),
        "n_skipped_002s": int(np.sum(np.abs(dt_raw - 0.02) < 1e-4)),
    }
    return t_u, c1_u, c2_u, S_u, stats


def _split_labels(t_s: np.ndarray) -> np.ndarray:
    labels = np.full(len(t_s), "test", dtype=object)
    labels[t_s < UCI322_WARMUP_END_S] = "warmup"
    labels[(t_s >= UCI322_WARMUP_END_S) & (t_s < UCI322_VAL_START_S)] = "train"
    labels[(t_s >= UCI322_VAL_START_S) & (t_s < UCI322_TRAIN_END_S)] = "val"
    return labels


def cache_322(
    mixture: str = "CO",
    data_dir: str | Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Bangun atau muat cache 1 Hz UCI 322 dengan desimasi FIR anti-aliasing 2 tahap."""
    root = _resolve_data_dir(data_dir)
    mix_tag, _, gas1_name = _normalize_mixture_name(mixture)
    cache_dir = root / "cache" if data_dir is not None else CACHE_DIR
    proc_dir = root / "processed" if data_dir is not None else PROCESSED_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    npz_path = cache_dir / f"uci322_ethylene_{mix_tag}_1hz.npz"
    csv_path = proc_dir / f"uci322_ethylene_{mix_tag}_1hz_clean.csv"

    if npz_path.exists() and not force:
        with np.load(npz_path, allow_pickle=False) as d:
            return {k: d[k] for k in d.files} | {"npz_path": str(npz_path), "csv_path": str(csv_path)}

    raw = load_uci322_raw(mixture=mixture, data_dir=root)
    t_u, c1_u, c2_u, S_u, grid_stats = interpolate_uniform_100hz(
        raw["t"], raw["c_gas1"], raw["c_c2h4"], raw["S"], fs=UCI322_FS_RAW
    )

    S_1hz = decimate_two_stage(S_u, fs_in=UCI322_FS_RAW)
    t_1hz = t_u[::100][: len(S_1hz)]
    c1_1hz = c1_u[::100][: len(S_1hz)]
    c2_1hz = c2_u[::100][: len(S_1hz)]
    R_kohm = np.where(S_1hz > 0.0, 40000.0 / np.where(S_1hz > 0.0, S_1hz, 1.0), np.nan)

    bad_1idx = np.asarray(raw["bad_channels_1idx"], dtype=np.int64)
    good_1idx = np.asarray(
        [i for i in range(1, UCI322_NUM_SENSORS + 1) if i not in raw["bad_channels_1idx"]],
        dtype=np.int64,
    )

    np.savez_compressed(
        npz_path,
        t=t_1hz,
        c_gas1=c1_1hz,
        c_c2h4=c2_1hz,
        S=S_1hz,
        R_kohm=R_kohm,
        bad_channels_1idx=bad_1idx,
        good_channels_1idx=good_1idx,
        fs=np.array([UCI322_FS_FINAL], dtype=np.float64),
        n_duplicates=np.array([grid_stats["n_duplicates"]], dtype=np.int64),
        n_skipped_002s=np.array([grid_stats["n_skipped_002s"]], dtype=np.int64),
    )

    # Simpan CSV rapi (baris pasca-warmup dengan kanal rusak ditandai NaN agar siap pakai)
    post = t_1hz >= UCI322_WARMUP_END_S
    df_out = pd.DataFrame(
        {
            "time_s": t_1hz[post],
            "split": _split_labels(t_1hz[post]),
            f"{gas1_name}_ppm": c1_1hz[post],
            "C2H4_ppm": c2_1hz[post],
        }
    )
    for idx in range(UCI322_NUM_SENSORS):
        col_vals = S_1hz[post, idx].copy()
        if (idx + 1) in raw["bad_channels_1idx"]:
            col_vals[:] = np.nan
        df_out[f"S{idx + 1}_cond"] = np.round(col_vals, 4)
    df_out.to_csv(csv_path, index=False)

    qual_df = pd.DataFrame(raw["channel_quality"])
    qual_df.to_csv(proc_dir / f"uci322_ethylene_{mix_tag}_channel_quality.csv", index=False)

    return {
        "t": t_1hz,
        "c_gas1": c1_1hz,
        "c_c2h4": c2_1hz,
        "S": S_1hz,
        "R_kohm": R_kohm,
        "bad_channels_1idx": bad_1idx,
        "good_channels_1idx": good_1idx,
        "fs": np.array([UCI322_FS_FINAL], dtype=np.float64),
        "n_duplicates": np.array([grid_stats["n_duplicates"]], dtype=np.int64),
        "n_skipped_002s": np.array([grid_stats["n_skipped_002s"]], dtype=np.int64),
        "npz_path": str(npz_path),
        "csv_path": str(csv_path),
    }


def load_uci308(data_dir: str | Path | None = None) -> dict[str, Any]:
    """Muat UCI 308 (`rawdata.csv.gz` dan `features.csv`) tersusun sebagai (58, 16, 7500)."""
    root = _resolve_data_dir(data_dir)
    base = root / "uci308"
    feat_path = base / "features.csv"
    raw_path = base / "rawdata.csv.gz"
    if not feat_path.exists() or not raw_path.exists():
        raise FileNotFoundError(f"Berkas UCI 308 tidak lengkap di {base}")

    features_df = pd.read_csv(feat_path)
    with gzip.open(raw_path, "rt", encoding="utf-8") as f:
        raw_df = pd.read_csv(f)

    # Susun persis mengikuti urutan `exp` pada features.csv (58 pengukuran x 16 sensor x 7500 titik)
    time_cols = [c for c in raw_df.columns if c.startswith("dR_t")]
    n_samples = len(features_df)
    n_time = len(time_cols)
    X = np.empty((n_samples, UCI322_NUM_SENSORS, n_time), dtype=np.float64)

    grouped = {int(exp_id): grp.sort_values("sensor") for exp_id, grp in raw_df.groupby("exp")}
    for i, exp_id in enumerate(features_df["exp"].astype(int)):
        grp = grouped[exp_id]
        if len(grp) != UCI322_NUM_SENSORS:
            raise ValueError(f"exp={exp_id} memiliki {len(grp)} sensor, diharapkan 16")
        X[i] = grp[time_cols].to_numpy(dtype=np.float64)

    meta_cols = ["exp", "batch", "ace_conc", "eth_conc", "gas", "lab", "col"]
    meta_df = features_df[meta_cols].copy()
    t_s = np.arange(n_time, dtype=np.float64) / UCI308_FS_RAW

    return {
        "X": X,
        "t": t_s,
        "fs": UCI308_FS_RAW,
        "meta": meta_df,
        "features": features_df,
    }


def export_uci308_processed(data_dir: str | Path | None = None, force: bool = False) -> Path:
    """Simpan versi bersih 5 Hz (median + FIR anti-aliasing) dari UCI 308 ke `data/processed/`."""
    root = _resolve_data_dir(data_dir)
    proc_dir = root / "processed" if data_dir is not None else PROCESSED_DIR
    proc_dir.mkdir(parents=True, exist_ok=True)
    out_npz = proc_dir / "uci308_clean_5hz.npz"
    out_meta = proc_dir / "uci308_metadata.csv"

    if out_npz.exists() and out_meta.exists() and not force:
        return out_npz

    d = load_uci308(root)
    X25 = d["X"]  # (58, 16, 7500)
    n_meas, n_sens, _ = X25.shape
    X5_list = []
    for i in range(n_meas):
        med = median_filter(X25[i].T, k=5)  # (7500, 16)
        dec, _ = fir_decimate_stage(
            med, factor=5, numtaps=101, cutoff_hz=1.5, fs=UCI308_FS_RAW, window_name="blackman"
        )
        X5_list.append(dec.T)
    X5 = np.stack(X5_list, axis=0)  # (58, 16, 1500)
    t5 = np.arange(X5.shape[2], dtype=np.float64) / UCI308_FS_PINN

    np.savez_compressed(
        out_npz,
        X_5hz=X5,
        t_5hz=t5,
        exp=d["meta"]["exp"].to_numpy(dtype=np.int64),
        ace_conc=d["meta"]["ace_conc"].to_numpy(dtype=np.float64),
        eth_conc=d["meta"]["eth_conc"].to_numpy(dtype=np.float64),
        lab=d["meta"]["lab"].to_numpy(dtype=str),
        gas=d["meta"]["gas"].to_numpy(dtype=str),
    )
    d["meta"].to_csv(out_meta, index=False)
    return out_npz


def load_uci270(data_dir: str | Path | None = None) -> dict[str, Any]:
    """Muat 10 berkas batchK.dat (format libsvm) dari UCI 270."""
    root = _resolve_data_dir(data_dir)
    base = root / "uci270"
    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    c_list: list[float] = []
    b_list: list[int] = []

    for b in range(1, 11):
        fpath = base / f"batch{b}.dat"
        if not fpath.exists():
            raise FileNotFoundError(f"Berkas UCI 270 tidak ditemukan: {fpath}")
        with fpath.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                parts = s.split()
                cls_str, conc_str = parts[0].split(";")
                vec = np.zeros(128, dtype=np.float64)
                for item in parts[1:]:
                    idx_s, val_s = item.split(":")
                    vec[int(idx_s) - 1] = float(val_s)
                X_list.append(vec)
                y_list.append(int(cls_str))
                c_list.append(float(conc_str))
                b_list.append(b)

    X = np.vstack(X_list)
    y_class = np.asarray(y_list, dtype=np.int64)
    conc = np.asarray(c_list, dtype=np.float64)
    batch = np.asarray(b_list, dtype=np.int64)
    gas_names = np.asarray([UCI270_CLASS_MAP[int(c)] for c in y_class], dtype=object)

    return {
        "X": X,
        "y_class": y_class,
        "conc": conc,
        "batch": batch,
        "gas_names": gas_names,
        "class_map": dict(UCI270_CLASS_MAP),
    }


def export_uci270_processed(data_dir: str | Path | None = None, force: bool = False) -> Path:
    """Simpan UCI 270 dalam format terstruktur bersih (`uci270_clean.npz` & `uci270_summary.csv`)."""
    root = _resolve_data_dir(data_dir)
    proc_dir = root / "processed" if data_dir is not None else PROCESSED_DIR
    proc_dir.mkdir(parents=True, exist_ok=True)
    out_npz = proc_dir / "uci270_clean.npz"
    out_csv = proc_dir / "uci270_summary.csv"

    if out_npz.exists() and out_csv.exists() and not force:
        return out_npz

    d = load_uci270(root)
    np.savez_compressed(
        out_npz,
        X=d["X"],
        y_class=d["y_class"],
        conc=d["conc"],
        batch=d["batch"],
        gas_names=d["gas_names"].astype(str),
    )

    df = pd.DataFrame(
        {
            "batch": d["batch"],
            "class_id": d["y_class"],
            "gas": d["gas_names"],
            "conc_ppmv": d["conc"],
            "dR_s1": d["X"][:, 0],
            "norm_dR_s1": d["X"][:, 1],
            "ema_up_001_s1": d["X"][:, 2],
            "ema_up_01_s1": d["X"][:, 3],
            "ema_up_1_s1": d["X"][:, 4],
        }
    )
    df.to_csv(out_csv, index=False)
    return out_npz


def main() -> None:
    print("=== Verifikasi Dataset UCI (Tabel 1 Outline EAS) ===")
    for mix in ("CO", "methane"):
        d322 = load_uci322_raw(mix)
        print(
            f"UCI 322 ({mix}): rows={d322['n_rows']:,}, dur={d322['duration_s']:.1f}s, "
            f"dt==0={d322['dt_stats']['dt_zero']:,}, dt==0.02={d322['dt_stats']['dt_002']:,}, "
            f"bad_ch={d322['bad_channels_1idx']}"
        )
        for ch in d322["channel_quality"]:
            if ch["is_faulty"]:
                print(
                    f"  -> Faulty ch{ch['channel_1idx']}: <=0 {100*ch['frac_le_zero']:.2f}%, "
                    f"min={ch['min']:.2f}, max={ch['max']:.2f}"
                )

    d308 = load_uci308()
    print(
        f"UCI 308: X={d308['X'].shape} @ {d308['fs']} Hz, "
        f"features={d308['features'].shape}, classes={d308['meta']['lab'].nunique()}"
    )

    d270 = load_uci270()
    counts = {UCI270_CLASS_MAP[k]: int(np.sum(d270["y_class"] == k)) for k in range(1, 7)}
    print(f"UCI 270: X={d270['X'].shape}, batches=10, class_counts={counts}")


if __name__ == "__main__":
    main()
