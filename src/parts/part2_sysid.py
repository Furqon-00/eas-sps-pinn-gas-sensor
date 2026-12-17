"""Bagian 2 — P1: Identifikasi Sistem dengan Simulasi Terdiferensiasi (Bobot 25%).

Melatih parameter fisika {g0, k_X, k_E, beta, tau+, tau-} per sensor pada larik MOX
memakai multiple shooting dengan integrasi Euler eksplisit terdiferensiasi di PyTorch,
melakukan studi ablasi (tau simetris, tanpa chamber, dua nilai W), dan mengevaluasi
free-run 1000 s pada rentang uji [24000, akhir].
"""

from __future__ import annotations

import copy
import json
from typing import Any

import numpy as np
import pandas as pd
import torch

from eas_data import cache_322
from eas_physics import MOXArray, chamber_response
from src.config import (
    CHAMBER_TAU_C_S,
    FIGURES_DIR,
    GAS_SCALES,
    RESULTS_DIR,
    SEED,
    TABLES_DIR,
    UCI322_TRAIN_END_S,
    UCI322_VAL_START_S,
    UCI322_WARMUP_END_S,
    set_seed,
)
from src.viz.plots import save_figure, setup_style
import matplotlib.pyplot as plt


def _r2_per_sensor(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2, axis=0)
    return 1.0 - ss_res / np.maximum(ss_tot, 1e-12)


@torch.no_grad()
def evaluate_free_run(
    model: MOXArray,
    y_all: torch.Tensor,
    c_x: torch.Tensor,
    c_e: torch.Tensor,
    start_idx: int,
    end_idx: int,
    chunk_s: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulasi free-run yang diinisialisasi ulang tiap `chunk_s` detik."""
    model.eval()
    preds = []
    for t0 in range(start_idx, end_idx, chunk_s):
        t1 = min(t0 + chunk_s, end_idx)
        y_sim = model.simulate(c_x[t0:t1], c_e[t0:t1], y_all[t0], dt=1.0)
        preds.append(y_sim.cpu().numpy())
    y_pred = np.vstack(preds)
    y_true = y_all[start_idx:end_idx].cpu().numpy()
    return _r2_per_sensor(y_true, y_pred), y_pred


def _train_single_model(
    y_all: torch.Tensor,
    c_x: torch.Tensor,
    c_e: torch.Tensor,
    sigma_y: torch.Tensor,
    init_g0: np.ndarray,
    window_w: int = 300,
    symmetric_tau: bool = False,
    n_steps: int = 1200,
    batch_size: int = 64,
    seed: int = SEED,
) -> tuple[MOXArray, list[float]]:
    set_seed(seed)
    rng = np.random.default_rng(seed)
    n_sensors = y_all.shape[1]

    model = MOXArray(
        n_sensors=n_sensors,
        scale_x=GAS_SCALES["CO"],
        scale_e=GAS_SCALES["C2H4"],
        tau_min=1.0,
        symmetric_tau=symmetric_tau,
        init_g0=init_g0,
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-3)

    max_start = UCI322_VAL_START_S - window_w
    best_val_r2 = -1e9
    best_state = copy.deepcopy(model.state_dict())
    losses: list[float] = []
    offsets = torch.arange(window_w, dtype=torch.long)

    for step in range(1, n_steps + 1):
        model.train()
        starts = rng.integers(UCI322_WARMUP_END_S, max_start + 1, size=batch_size)
        idx_mat = torch.from_numpy(starts)[:, None] + offsets[None, :]
        cx_b = c_x[idx_mat]
        ce_b = c_e[idx_mat]
        y_b = y_all[idx_mat]

        y_sim = model.simulate(cx_b, ce_b, y_b[:, 0, :], dt=1.0)
        loss = torch.mean(((y_sim - y_b) / sigma_y) ** 2)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))

        if step % 150 == 0 or step == n_steps:
            val_r2, _ = evaluate_free_run(
                model, y_all, c_x, c_e, UCI322_VAL_START_S, UCI322_TRAIN_END_S, chunk_s=1000
            )
            mean_val = float(np.mean(val_r2))
            if mean_val > best_val_r2:
                best_val_r2 = mean_val
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, losses


def run_part2() -> dict[str, Any]:
    """Jalankan identifikasi sistem Bagian 2 (utama + 3 ablasi) dan simpan luaran."""
    set_seed(SEED)
    setup_style()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    cache = cache_322("CO")
    t_s = cache["t"]
    good_1idx = [int(x) for x in cache["good_channels_1idx"]]
    good_idx0 = np.asarray([c - 1 for c in good_1idx], dtype=np.int64)
    channels = [f"ch{c}" for c in good_1idx]

    S_good = cache["S"][:, good_idx0]
    assert np.min(S_good[UCI322_WARMUP_END_S:]) > 0.0, "Konduktansi kanal valid pasca-warmup harus > 0"
    y_np = np.log(np.maximum(S_good, 1e-6))

    # Statistik normalisasi & inisialisasi g0 HANYA dari latih murni [1200, 19440)
    tr_sl = slice(UCI322_WARMUP_END_S, UCI322_VAL_START_S)
    y_train_pure = y_np[tr_sl]
    y_mean_train = np.mean(y_train_pure, axis=0)
    y_std_train = np.std(y_train_pure, axis=0)

    c_co_raw = cache["c_gas1"]
    c_e_raw = cache["c_c2h4"]
    zero_mask = (c_co_raw[tr_sl] == 0.0) & (c_e_raw[tr_sl] == 0.0)
    init_g0 = np.mean(y_train_pure[zero_mask], axis=0) if np.any(zero_mask) else y_mean_train

    y_t = torch.tensor(y_np, dtype=torch.float32)
    sigma_t = torch.tensor(y_std_train, dtype=torch.float32)
    c_co_raw_t = torch.tensor(c_co_raw, dtype=torch.float32)
    c_e_raw_t = torch.tensor(c_e_raw, dtype=torch.float32)

    # Pilih tunda transport t_d pada rentang validasi [19440, 24000) (bebas uji!)
    print("[Part 2] Memilih tunda transport t_d pada rentang validasi [19440, 24000) s...", flush=True)
    td_candidates = [0.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    td_scores: dict[str, float] = {}
    best_td = 6.0
    best_td_val_r2 = -1e9
    for td_cand in td_candidates:
        cx_ch = torch.tensor(chamber_response(c_co_raw, tau_c=CHAMBER_TAU_C_S, t_d=td_cand, dt=1.0), dtype=torch.float32)
        ce_ch = torch.tensor(chamber_response(c_e_raw, tau_c=CHAMBER_TAU_C_S, t_d=td_cand, dt=1.0), dtype=torch.float32)
        m_tmp, _ = _train_single_model(
            y_t, cx_ch, ce_ch, sigma_t, init_g0, window_w=150, symmetric_tau=False, n_steps=200, batch_size=64, seed=SEED
        )
        r2_v, _ = evaluate_free_run(m_tmp, y_t, cx_ch, ce_ch, UCI322_VAL_START_S, UCI322_TRAIN_END_S, chunk_s=1000)
        mean_v = float(np.mean(r2_v))
        td_scores[str(td_cand)] = mean_v
        if mean_v > best_td_val_r2:
            best_td_val_r2 = mean_v
            best_td = td_cand
    print(f"[Part 2] t_d terpilih = {best_td:.1f} s (mean R2_val = {best_td_val_r2:.4f})", flush=True)

    c_co_ch_t = torch.tensor(chamber_response(c_co_raw, tau_c=CHAMBER_TAU_C_S, t_d=best_td, dt=1.0), dtype=torch.float32)
    c_e_ch_t = torch.tensor(chamber_response(c_e_raw, tau_c=CHAMBER_TAU_C_S, t_d=best_td, dt=1.0), dtype=torch.float32)

    # Model utama: asimetris, dengan chamber, W=300 s
    print("[Part 2] Melatih model utama (asimetris, chamber, W=300 s)...")
    main_model, _ = _train_single_model(
        y_t, c_co_ch_t, c_e_ch_t, sigma_t, init_g0, window_w=300, symmetric_tau=False, n_steps=1200, batch_size=64, seed=SEED
    )
    n_total = len(t_s)
    r2_train_full, _ = evaluate_free_run(main_model, y_t, c_co_ch_t, c_e_ch_t, UCI322_WARMUP_END_S, UCI322_TRAIN_END_S)
    r2_train_pure, _ = evaluate_free_run(main_model, y_t, c_co_ch_t, c_e_ch_t, UCI322_WARMUP_END_S, UCI322_VAL_START_S)
    r2_val, _ = evaluate_free_run(main_model, y_t, c_co_ch_t, c_e_ch_t, UCI322_VAL_START_S, UCI322_TRAIN_END_S)
    r2_test, y_pred_test = evaluate_free_run(main_model, y_t, c_co_ch_t, c_e_ch_t, UCI322_TRAIN_END_S, n_total)

    # Ablasi (a): tau simetris
    print("[Part 2] Ablasi (a): tau simetris...")
    sym_model, _ = _train_single_model(
        y_t, c_co_ch_t, c_e_ch_t, sigma_t, init_g0, window_w=300, symmetric_tau=True, n_steps=900, batch_size=64, seed=SEED
    )
    r2_tr_sym, _ = evaluate_free_run(sym_model, y_t, c_co_ch_t, c_e_ch_t, UCI322_WARMUP_END_S, UCI322_TRAIN_END_S)
    r2_te_sym, _ = evaluate_free_run(sym_model, y_t, c_co_ch_t, c_e_ch_t, UCI322_TRAIN_END_S, n_total)

    # Ablasi (b): tanpa chamber
    print("[Part 2] Ablasi (b): tanpa chamber...")
    noch_model, _ = _train_single_model(
        y_t, c_co_raw_t, c_e_raw_t, sigma_t, init_g0, window_w=300, symmetric_tau=False, n_steps=900, batch_size=64, seed=SEED
    )
    r2_tr_noch, _ = evaluate_free_run(noch_model, y_t, c_co_raw_t, c_e_raw_t, UCI322_WARMUP_END_S, UCI322_TRAIN_END_S)
    r2_te_noch, _ = evaluate_free_run(noch_model, y_t, c_co_raw_t, c_e_raw_t, UCI322_TRAIN_END_S, n_total)

    # Ablasi (c): W=100 s vs W=300 s
    print("[Part 2] Ablasi (c): W=100 s vs W=300 s...")
    w100_model, _ = _train_single_model(
        y_t, c_co_ch_t, c_e_ch_t, sigma_t, init_g0, window_w=100, symmetric_tau=False, n_steps=900, batch_size=64, seed=SEED
    )
    r2_tr_w100, _ = evaluate_free_run(w100_model, y_t, c_co_ch_t, c_e_ch_t, UCI322_WARMUP_END_S, UCI322_TRAIN_END_S)
    r2_te_w100, _ = evaluate_free_run(w100_model, y_t, c_co_ch_t, c_e_ch_t, UCI322_TRAIN_END_S, n_total)

    # Simpan model beku untuk Bagian 3
    torch.save(
        {
            "state_dict": main_model.state_dict(),
            "good_channels_1idx": good_1idx,
            "t_d_s": best_td,
            "tau_c_s": CHAMBER_TAU_C_S,
            "y_mean_train": y_mean_train,
            "y_std_train": y_std_train,
        },
        RESULTS_DIR / "part2_mox_model.pt",
    )

    # Diagnostik drift baseline nol-gas (train vs test) untuk menjelaskan R^2 rendah
    te_sl = slice(UCI322_TRAIN_END_S, n_total)
    zero_tr = (c_co_raw[tr_sl] == 0.0) & (c_e_raw[tr_sl] == 0.0)
    zero_te = (c_co_raw[te_sl] == 0.0) & (c_e_raw[te_sl] == 0.0)
    baseline_shift = np.mean(y_np[te_sl][zero_te], axis=0) - np.mean(y_np[tr_sl][zero_tr], axis=0)

    with torch.no_grad():
        g0_list = main_model.g0.cpu().numpy().tolist()
        beta_list = main_model.beta.cpu().numpy().tolist()
        kx_list = main_model.k_X.cpu().numpy().tolist()
        ke_list = main_model.k_E.cpu().numpy().tolist()
        tau_u_list = main_model.tau_up.cpu().numpy().tolist()
        tau_d_list = main_model.tau_down.cpu().numpy().tolist()

    # Bandingkan dengan tau dari Bagian 1.5 jika tersedia
    part1_path = RESULTS_DIR / "part1_metrics.json"
    part1_tau_cmp = {}
    if part1_path.exists():
        p1 = json.loads(part1_path.read_text(encoding="utf-8"))
        p1_rows = {r["channel"]: r for r in p1["part1_5_step_response"]["per_sensor"]}
        p1_tu = [p1_rows[ch]["tau_up_median_s"] for ch in channels]
        p1_td = [p1_rows[ch]["tau_down_median_s"] for ch in channels]
        part1_tau_cmp = {
            "corr_tau_up_vs_part1": float(np.corrcoef(tau_u_list, p1_tu)[0, 1]),
            "corr_tau_down_vs_part1": float(np.corrcoef(tau_d_list, p1_td)[0, 1]),
            "part1_tau_up": p1_tu,
            "part1_tau_down": p1_td,
        }

    # Tabel CSV R^2 dan ablasi
    df_tbl = pd.DataFrame(
        {
            "channel": channels,
            "r2_train": r2_train_full,
            "r2_test": r2_test,
            "g0": g0_list,
            "k_CO": kx_list,
            "k_C2H4": ke_list,
            "beta": beta_list,
            "tau_up_s": tau_u_list,
            "tau_down_s": tau_d_list,
            "zero_gas_drift_lnG": baseline_shift,
            "r2_test_symmetric": r2_te_sym,
            "r2_test_no_chamber": r2_te_noch,
            "r2_test_W100": r2_te_w100,
        }
    )
    df_tbl.to_csv(TABLES_DIR / "part2_r2_and_ablation.csv", index=False)

    # Plot potongan uji 1000 s (t = 25000..26000 s) untuk 2 sensor terbaik + 2 terlemah
    order = np.argsort(r2_test)
    pick_idx = [int(order[-1]), int(order[-2]), int(order[1]), int(order[0])]
    t_off0 = 25000 - UCI322_TRAIN_END_S
    t_off1 = 26000 - UCI322_TRAIN_END_S
    t_plot = t_s[25000:26000]
    y_true_test = y_np[UCI322_TRAIN_END_S:]

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.4), sharex=True)
    for ax, idx_s in zip(axes.ravel(), pick_idx):
        ax.plot(t_plot, y_true_test[t_off0:t_off1, idx_s], "k-", linewidth=1.1, label="Terukur ln(G)")
        ax.plot(t_plot, y_pred_test[t_off0:t_off1, idx_s], "r--", linewidth=1.2, label="Simulasi P1")
        ax.set_title(f"{channels[idx_s]} (R2_uji={r2_test[idx_s]:.3f}, drift={baseline_shift[idx_s]:+.2f})")
        ax.set_ylabel("ln(G)")
        ax.legend(fontsize=8)
    axes[1, 0].set_xlabel("Waktu (s)")
    axes[1, 1].set_xlabel("Waktu (s)")
    fig.suptitle("Bagian 2 (P1): Simulasi Free-Run vs Terukur pada Potongan Uji 1000 s")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "part2_sim_vs_measured_1000s.png")

    metrics: dict[str, Any] = {
        "channels": channels,
        "r2_train": [float(x) for x in r2_train_full],
        "r2_pure_train": [float(x) for x in r2_train_pure],
        "r2_val": [float(x) for x in r2_val],
        "r2_test": [float(x) for x in r2_test],
        "mean_r2_train": float(np.mean(r2_train_full)),
        "mean_r2_test": float(np.mean(r2_test)),
        "g0": [float(x) for x in g0_list],
        "k_X": [float(x) for x in kx_list],
        "k_E": [float(x) for x in ke_list],
        "beta": [float(x) for x in beta_list],
        "tau_up": [float(x) for x in tau_u_list],
        "tau_down": [float(x) for x in tau_d_list],
        "t_d_selected_s": float(best_td),
        "t_d_val_scores": td_scores,
        "zero_gas_drift_lnG": [float(x) for x in baseline_shift],
        "tau_comparison_with_part1": part1_tau_cmp,
        "ablation": {
            "symmetric": {
                "mean_r2_train": float(np.mean(r2_tr_sym)),
                "mean_r2_test": float(np.mean(r2_te_sym)),
                "r2_test": [float(x) for x in r2_te_sym],
            },
            "no_chamber": {
                "mean_r2_train": float(np.mean(r2_tr_noch)),
                "mean_r2_test": float(np.mean(r2_te_noch)),
                "r2_test": [float(x) for x in r2_te_noch],
            },
            "W": {
                "W100": {
                    "mean_r2_train": float(np.mean(r2_tr_w100)),
                    "mean_r2_test": float(np.mean(r2_te_w100)),
                    "r2_test": [float(x) for x in r2_te_w100],
                },
                "W300": {
                    "mean_r2_train": float(np.mean(r2_train_full)),
                    "mean_r2_test": float(np.mean(r2_test)),
                    "r2_test": [float(x) for x in r2_test],
                },
            },
        },
    }

    (RESULTS_DIR / "part2_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"[Part 2] Selesai! Mean R2_train={metrics['mean_r2_train']:.4f}, "
        f"Mean R2_test={metrics['mean_r2_test']:.4f} | "
        f"Sym={metrics['ablation']['symmetric']['mean_r2_test']:.4f}, "
        f"NoChamber={metrics['ablation']['no_chamber']['mean_r2_test']:.4f}, "
        f"W100={metrics['ablation']['W']['W100']['mean_r2_test']:.4f}"
    )
    return metrics
