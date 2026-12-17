"""Bagian 3 — P2: Masalah Balik, Menaksir Konsentrasi (Bobot 30%).

Estimator kausal/jendela 2H+1 detik memetakan deret larik sensor ke konsentrasi
di chamber (CO, C2H4) >= 0, dengan residual fisika (Persamaan 5) sebagai regularisasi.
Grid eksperimen: fraksi label {1, 0.1, 0.03} x lambda {0, 1e-3, 1e-2, 1e-1, 1} x 3 seed
serta 2 baseline: (a) inversi fisika titik-demi-titik dan (b) data-saja (lambda=0).
"""

from __future__ import annotations

import copy
import json
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from eas_data import cache_322
from eas_physics import MOXArray, chamber_response
from src.config import (
    CHAMBER_TAU_C_S,
    FIGURES_DIR,
    GAS_SCALES,
    PART3_LABEL_BLOCK_S,
    PART3_LABEL_FRACTIONS,
    PART3_LAMBDAS,
    RESULTS_DIR,
    SEEDS_PART3,
    TABLES_DIR,
    UCI322_TRAIN_END_S,
    UCI322_VAL_START_S,
    UCI322_WARMUP_END_S,
    set_seed,
)
from src.dsp.convolution import estimate_lag, savgol_derivative
from src.viz.plots import save_figure, setup_style
import matplotlib.pyplot as plt


class InverseEstimatorCNN(nn.Module):
    """Estimator jendela geser 2H+1 detik dari 15 sensor ternormalisasi ke [CO, C2H4]."""

    def __init__(self, n_sensors: int = 15, half_win: int = 15, hidden: int = 64) -> None:
        super().__init__()
        k = 2 * half_win + 1  # 31 s
        self.net = nn.Sequential(
            nn.Conv1d(n_sensors, hidden, kernel_size=k, padding=half_win, padding_mode="replicate"),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Conv1d(hidden, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden, 2, kernel_size=1),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Masukan x_seq: (B, C, T) -> keluaran ternormalisasi (B, T, 2) >= 0."""
        raw = self.net(x_seq).transpose(1, 2)
        return F.softplus(raw, beta=5.0)


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def _sample_label_blocks(
    c_target_train: np.ndarray,
    frac: float,
    seed: int,
    block_s: int = PART3_LABEL_BLOCK_S,
) -> tuple[np.ndarray, list[int]]:
    """Ambil blok berurutan 200 s dari rentang latih murni [1200, 19440)."""
    n_train = len(c_target_train)
    n_blocks_total = n_train // block_s  # 18240 // 200 = 91 blok
    if frac >= 1.0 - 1e-9:
        mask = np.ones(n_train, dtype=bool)
        return mask, list(range(n_blocks_total))

    n_pick = max(2, int(round(frac * n_blocks_total)))
    rng = np.random.default_rng(seed)

    picked: list[int] = []
    for _ in range(100):
        cand = sorted(rng.choice(n_blocks_total, size=n_pick, replace=False).tolist())
        mask = np.zeros(n_train, dtype=bool)
        for b in cand:
            mask[b * block_s : (b + 1) * block_s] = True
        if np.std(c_target_train[mask, 0]) > 10.0 and np.std(c_target_train[mask, 1]) > 0.5:
            picked = cand
            return mask, picked

    mask = np.zeros(n_train, dtype=bool)
    for b in cand:
        mask[b * block_s : (b + 1) * block_s] = True
    return mask, cand


def _solve_physics_only_baseline(
    mox: MOXArray,
    y_test: torch.Tensor,
    ydot_test: torch.Tensor,
    sigma_y: torch.Tensor,
    scale_x: float,
    scale_e: float,
) -> np.ndarray:
    """Baseline (a): inversi fisika titik-demi-titik meminimalkan sum_i r_i^2 s.t. c >= 0."""
    n_test = y_test.shape[0]
    z = nn.Parameter(torch.full((n_test, 2), -1.0, dtype=torch.float32))
    opt = torch.optim.Adam([z], lr=0.1)
    for step in range(600):
        if step == 500:
            for g in opt.param_groups:
                g["lr"] = 0.01
        c_norm = F.softplus(z, beta=5.0)
        res = mox.residual(
            y_test,
            ydot_test,
            c_norm[:, 0] * scale_x,
            c_norm[:, 1] * scale_e,
            normalize_std=sigma_y,
        )
        loss = torch.mean(res ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        c_hat = torch.stack(
            [F.softplus(z[:, 0], beta=5.0) * scale_x, F.softplus(z[:, 1], beta=5.0) * scale_e],
            dim=-1,
        )
    return c_hat.cpu().numpy()


def run_part3() -> dict[str, Any]:
    """Jalankan grid Bagian 3 (3 fraksi x 5 lambda x 3 seed) + 2 baseline."""
    set_seed(SEEDS_PART3[0])
    setup_style()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    ckpt_path = RESULTS_DIR / "part2_mox_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError("part2_mox_model.pt belum ada; jalankan Bagian 2 terlebih dahulu.")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    good_1idx = [int(c) for c in ckpt["good_channels_1idx"]]
    good_idx0 = np.asarray([c - 1 for c in good_1idx], dtype=np.int64)
    t_d_s = float(ckpt["t_d_s"])
    tau_c_s = float(ckpt["tau_c_s"])
    y_mean_tr = np.asarray(ckpt["y_mean_train"], dtype=np.float64)
    y_std_tr = np.asarray(ckpt["y_std_train"], dtype=np.float64)

    mox = MOXArray(
        n_sensors=len(good_1idx),
        scale_x=GAS_SCALES["CO"],
        scale_e=GAS_SCALES["C2H4"],
        tau_min=1.0,
        symmetric_tau=False,
    )
    mox.load_state_dict(ckpt["state_dict"])
    mox.eval()
    for p in mox.parameters():
        p.requires_grad_(False)

    cache = cache_322("CO")
    t_s = cache["t"]
    S_good = cache["S"][:, good_idx0]
    y_all = np.log(np.maximum(S_good, 1e-6))

    c_co_ch = chamber_response(cache["c_gas1"], tau_c=tau_c_s, t_d=t_d_s, dt=1.0)
    c_e_ch = chamber_response(cache["c_c2h4"], tau_c=tau_c_s, t_d=t_d_s, dt=1.0)
    c_ch_all = np.column_stack([c_co_ch, c_e_ch])

    # Split terpisah agar Savitzky-Golay & padding CNN tidak pernah melintasi batas uji!
    sl_tr = slice(UCI322_WARMUP_END_S, UCI322_VAL_START_S)
    sl_val = slice(UCI322_VAL_START_S, UCI322_TRAIN_END_S)
    sl_te = slice(UCI322_TRAIN_END_S, len(t_s))

    y_tr, y_val, y_te = y_all[sl_tr], y_all[sl_val], y_all[sl_te]
    ydot_tr = savgol_derivative(y_tr, window_length=21, polyorder=2, dt=1.0, mode="interp")
    ydot_val = savgol_derivative(y_val, window_length=21, polyorder=2, dt=1.0, mode="interp")
    ydot_te = savgol_derivative(y_te, window_length=21, polyorder=2, dt=1.0, mode="interp")

    c_tr_ppm, c_val_ppm, c_te_ppm = c_ch_all[sl_tr], c_ch_all[sl_val], c_ch_all[sl_te]
    scales = np.array([GAS_SCALES["CO"], GAS_SCALES["C2H4"]], dtype=np.float64)

    x_tr_t = torch.tensor(((y_tr - y_mean_tr) / y_std_tr).T[None, :, :], dtype=torch.float32)
    x_val_t = torch.tensor(((y_val - y_mean_tr) / y_std_tr).T[None, :, :], dtype=torch.float32)
    x_te_t = torch.tensor(((y_te - y_mean_tr) / y_std_tr).T[None, :, :], dtype=torch.float32)

    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    ydot_tr_t = torch.tensor(ydot_tr, dtype=torch.float32)
    y_te_t = torch.tensor(y_te, dtype=torch.float32)
    ydot_te_t = torch.tensor(ydot_te, dtype=torch.float32)
    ydot_std_tr = np.maximum(np.std(ydot_tr, axis=0), 1e-6)
    sigma_ydot_t = torch.tensor(ydot_std_tr, dtype=torch.float32)

    c_tr_norm_t = torch.tensor(c_tr_ppm / scales, dtype=torch.float32)
    c_val_norm_t = torch.tensor(c_val_ppm / scales, dtype=torch.float32)

    # Baseline (a): inversi fisika titik-demi-titik (tanpa jaringan)
    print("[Part 3] Menjalankan baseline (a) inversi fisika titik-demi-titik pada data uji...", flush=True)
    pred_phys_only = _solve_physics_only_baseline(
        mox, y_te_t, ydot_te_t, sigma_ydot_t, GAS_SCALES["CO"], GAS_SCALES["C2H4"]
    )
    phys_only_metrics = {
        "rmse_ppm": [
            float(np.sqrt(np.mean((pred_phys_only[:, 0] - c_te_ppm[:, 0]) ** 2))),
            float(np.sqrt(np.mean((pred_phys_only[:, 1] - c_te_ppm[:, 1]) ** 2))),
        ],
        "r2": [
            _r2_score(c_te_ppm[:, 0], pred_phys_only[:, 0]),
            _r2_score(c_te_ppm[:, 1], pred_phys_only[:, 1]),
        ],
        "lag_s": [
            estimate_lag(c_te_ppm[:, 0], pred_phys_only[:, 0], fs=1.0, max_lag_s=150.0),
            estimate_lag(c_te_ppm[:, 1], pred_phys_only[:, 1], fs=1.0, max_lag_s=150.0),
        ],
    }
    print(
        f"[Part 3] physics_only RMSE={phys_only_metrics['rmse_ppm']}, R2={phys_only_metrics['r2']}",
        flush=True,
    )

    results: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = [
        {
            "label_fraction": "physics_only",
            "lambda": "N/A",
            "rmse_CO_mean": phys_only_metrics["rmse_ppm"][0],
            "rmse_CO_std": 0.0,
            "rmse_C2H4_mean": phys_only_metrics["rmse_ppm"][1],
            "rmse_C2H4_std": 0.0,
            "r2_CO_mean": phys_only_metrics["r2"][0],
            "r2_C2H4_mean": phys_only_metrics["r2"][1],
            "lag_CO_s_mean": phys_only_metrics["lag_s"][0],
            "lag_C2H4_s_mean": phys_only_metrics["lag_s"][1],
        }
    ]

    saved_preds_for_plot: dict[str, np.ndarray] = {"physics_only": pred_phys_only}
    n_epochs = 220
    first_diag_logged = False

    for frac in PART3_LABEL_FRACTIONS:
        for lam in PART3_LAMBDAS:
            key = f"{frac}_{lam}"
            rmse_runs: list[list[float]] = []
            r2_runs: list[list[float]] = []
            lag_runs: list[list[float]] = []
            block_log: dict[str, list[int]] = {}

            t0_grid = time.perf_counter()
            for seed in SEEDS_PART3:
                set_seed(seed)
                label_mask_np, blocks = _sample_label_blocks(c_tr_ppm, frac=frac, seed=seed)
                block_log[str(seed)] = blocks
                label_mask_t = torch.tensor(label_mask_np, dtype=torch.bool)

                model = InverseEstimatorCNN(n_sensors=len(good_1idx), half_win=15, hidden=32)
                opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=2e-4)

                best_val_mse = 1e12
                best_state = copy.deepcopy(model.state_dict())

                for ep in range(1, n_epochs + 1):
                    model.train()
                    c_hat_norm = model(x_tr_t)[0]  # (N_train, 2)
                    l_data = torch.mean((c_hat_norm[label_mask_t] - c_tr_norm_t[label_mask_t]) ** 2)

                    if lam > 0.0:
                        res = mox.residual(
                            y_tr_t,
                            ydot_tr_t,
                            c_hat_norm[:, 0] * GAS_SCALES["CO"],
                            c_hat_norm[:, 1] * GAS_SCALES["C2H4"],
                            normalize_std=sigma_ydot_t,
                        )
                        l_phys = torch.mean(res ** 2)
                        loss = l_data + lam * l_phys
                    else:
                        l_phys = torch.tensor(0.0)
                        loss = l_data

                    if not first_diag_logged and ep == 1 and lam > 0.0:
                        print(
                            f"[Part 3] Skala rugi awal (epoch 1, {key}): "
                            f"L_data={l_data.item():.4f}, L_phys_norm={l_phys.item():.4f}",
                            flush=True,
                        )
                        first_diag_logged = True

                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()
                    sched.step()

                    if ep % 20 == 0 or ep == n_epochs:
                        model.eval()
                        with torch.no_grad():
                            val_pred = model(x_val_t)[0]
                            val_mse = float(torch.mean((val_pred - c_val_norm_t) ** 2).item())
                        if val_mse < best_val_mse:
                            best_val_mse = val_mse
                            best_state = copy.deepcopy(model.state_dict())

                model.load_state_dict(best_state)
                model.eval()
                with torch.no_grad():
                    pred_te_ppm = model(x_te_t)[0].cpu().numpy() * scales

                rmse_co = float(np.sqrt(np.mean((pred_te_ppm[:, 0] - c_te_ppm[:, 0]) ** 2)))
                rmse_e = float(np.sqrt(np.mean((pred_te_ppm[:, 1] - c_te_ppm[:, 1]) ** 2)))
                r2_co = _r2_score(c_te_ppm[:, 0], pred_te_ppm[:, 0])
                r2_e = _r2_score(c_te_ppm[:, 1], pred_te_ppm[:, 1])
                lag_co = estimate_lag(c_te_ppm[:, 0], pred_te_ppm[:, 0], fs=1.0, max_lag_s=150.0)
                lag_e = estimate_lag(c_te_ppm[:, 1], pred_te_ppm[:, 1], fs=1.0, max_lag_s=150.0)

                rmse_runs.append([rmse_co, rmse_e])
                r2_runs.append([r2_co, r2_e])
                lag_runs.append([lag_co, lag_e])

                if seed == SEEDS_PART3[0] and frac in (1.0, 0.03):
                    saved_preds_for_plot[key] = pred_te_ppm

            rmse_arr = np.asarray(rmse_runs)
            r2_arr = np.asarray(r2_runs)
            lag_arr = np.asarray(lag_runs)
            dt_grid = time.perf_counter() - t0_grid

            rmse_mean = np.mean(rmse_arr, axis=0).tolist()
            rmse_std = np.std(rmse_arr, axis=0).tolist()
            r2_mean = np.mean(r2_arr, axis=0).tolist()
            r2_std = np.std(r2_arr, axis=0).tolist()
            lag_mean = np.mean(lag_arr, axis=0).tolist()
            lag_std = np.std(lag_arr, axis=0).tolist()

            results[key] = {
                "rmse_ppm": [float(x) for x in rmse_mean],
                "rmse_ppm_std": [float(x) for x in rmse_std],
                "r2": [float(x) for x in r2_mean],
                "r2_std": [float(x) for x in r2_std],
                "lag_s": [float(x) for x in lag_mean],
                "lag_s_std": [float(x) for x in lag_std],
                "seeds": list(SEEDS_PART3),
                "block_indices": block_log,
                "residual_evaluated_on_test": False,
                "residual_normalization": "r_i / std(y_dot_i_train)",
            }
            csv_rows.append(
                {
                    "label_fraction": frac,
                    "lambda": lam,
                    "rmse_CO_mean": rmse_mean[0],
                    "rmse_CO_std": rmse_std[0],
                    "rmse_C2H4_mean": rmse_mean[1],
                    "rmse_C2H4_std": rmse_std[1],
                    "r2_CO_mean": r2_mean[0],
                    "r2_C2H4_mean": r2_mean[1],
                    "lag_CO_s_mean": lag_mean[0],
                    "lag_C2H4_s_mean": lag_mean[1],
                }
            )
            print(
                f"[Part 3] {key:>10s} ({dt_grid:.1f}s) | "
                f"RMSE CO={rmse_mean[0]:.1f}+-{rmse_std[0]:.1f} (R2={r2_mean[0]:.3f}), "
                f"C2H4={rmse_mean[1]:.2f}+-{rmse_std[1]:.2f} (R2={r2_mean[1]:.3f})",
                flush=True,
            )

    results["physics_only"] = phys_only_metrics
    (RESULTS_DIR / "part3_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.DataFrame(csv_rows).to_csv(TABLES_DIR / "part3_grid_and_baselines.csv", index=False)

    # Heatmap RMSE terhadap (fraksi label, lambda)
    mat_co = np.zeros((len(PART3_LABEL_FRACTIONS), len(PART3_LAMBDAS)))
    mat_e = np.zeros_like(mat_co)
    mat_co_std = np.zeros_like(mat_co)
    mat_e_std = np.zeros_like(mat_co)
    for i, frac in enumerate(PART3_LABEL_FRACTIONS):
        for j, lam in enumerate(PART3_LAMBDAS):
            ent = results[f"{frac}_{lam}"]
            mat_co[i, j] = ent["rmse_ppm"][0]
            mat_e[i, j] = ent["rmse_ppm"][1]
            mat_co_std[i, j] = ent["rmse_ppm_std"][0]
            mat_e_std[i, j] = ent["rmse_ppm_std"][1]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    lam_labels = [str(l) for l in PART3_LAMBDAS]
    frac_labels = [f"{f:g}" for f in PART3_LABEL_FRACTIONS]

    for ax, mat, mat_s, title, unit, po_val in (
        (axes[0], mat_co, mat_co_std, f"RMSE CO (physics-only: {phys_only_metrics['rmse_ppm'][0]:.1f} ppm)", "ppm", phys_only_metrics["rmse_ppm"][0]),
        (axes[1], mat_e, mat_e_std, f"RMSE C2H4 (physics-only: {phys_only_metrics['rmse_ppm'][1]:.2f} ppm)", "ppm", phys_only_metrics["rmse_ppm"][1]),
    ):
        im = ax.imshow(mat, cmap="YlGnBu_r", aspect="auto")
        ax.set_xticks(range(len(PART3_LAMBDAS)), labels=lam_labels)
        ax.set_yticks(range(len(PART3_LABEL_FRACTIONS)), labels=frac_labels)
        ax.set_xlabel("lambda")
        ax.set_ylabel("Fraksi label")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label=f"RMSE ({unit})")
        for ii in range(mat.shape[0]):
            for jj in range(mat.shape[1]):
                txt_col = "white" if mat[ii, jj] > 0.55 * (mat.max() + mat.min()) else "black"
                ax.text(jj, ii, f"{mat[ii, jj]:.1f}\n+-{mat_s[ii, jj]:.1f}" if unit == "ppm" and mat.max() > 30 else f"{mat[ii, jj]:.2f}\n+-{mat_s[ii, jj]:.2f}",
                        ha="center", va="center", color=txt_col, fontsize=7.5)
    fig.suptitle("Bagian 3 (P2): Heatmap RMSE Uji terhadap (Fraksi Label, lambda)")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "part3_heatmap_rmse.png")

    # Plot potongan 1200 s konsentrasi sebenarnya vs estimasi pada data uji
    best_low_lam = min(PART3_LAMBDAS[1:], key=lambda l: results[f"0.03_{l}"]["rmse_ppm"][0])
    sl_1200 = slice(2000, 3200)
    t_1200 = t_s[UCI322_TRAIN_END_S:][sl_1200]

    fig, axes = plt.subplots(2, 1, figsize=(9.0, 5.6), sharex=True)
    for g_idx, g_name in ((0, "CO (ppm)"), (1, "C2H4 (ppm)")):
        axes[g_idx].plot(t_1200, c_te_ppm[sl_1200, g_idx], "k-", linewidth=1.5, label="Sebenarnya (chamber)")
        axes[g_idx].plot(t_1200, saved_preds_for_plot["1.0_0.0"][sl_1200, g_idx], color="tab:blue", linewidth=1.1, label="Data-saja (frac=1.0, lam=0)")
        axes[g_idx].plot(t_1200, saved_preds_for_plot["0.03_0.0"][sl_1200, g_idx], color="tab:orange", linestyle="--", linewidth=1.0, label="Data-saja (frac=0.03, lam=0)")
        axes[g_idx].plot(t_1200, saved_preds_for_plot[f"0.03_{best_low_lam}"][sl_1200, g_idx], color="crimson", linewidth=1.1, label=f"PINN (frac=0.03, lam={best_low_lam})")
        axes[g_idx].plot(t_1200, pred_phys_only[sl_1200, g_idx], color="tab:green", linestyle=":", alpha=0.65, linewidth=1.0, label="Physics-only")
        axes[g_idx].set_ylabel(g_name)
        axes[g_idx].legend(ncol=3, fontsize=7.5, loc="upper right")
    axes[1].set_xlabel("Waktu uji (s)")
    fig.suptitle("Bagian 3 (P2): Konsentrasi Sebenarnya vs Estimasi pada Potongan Uji 1200 s")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "part3_est_vs_true_1200s.png")

    print("[Part 3] Selesai! Tersimpan ke results/part3_results.json.", flush=True)
    return results
