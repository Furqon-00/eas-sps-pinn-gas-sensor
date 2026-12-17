"""Bagian 4 — P3: PINN Waktu-Kontinu dengan Autograd pada UCI 308 (Bobot 25%).

Memodelkan ke-16 sensor sebagai ODE orde-1 dengan masukan laten bersama u(t) >= 0:
    tau_i * dy_i/dt + y_i = K_i * u(t)
Turunan waktu dihitung secara eksak memakai `torch.autograd.grad` pada titik kolokasi
acak baru setiap iterasi, lalu divalidasi di domain frekuensi pada f_b ~ 0,075 Hz.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from eas_data import load_uci308
from src.config import (
    FIGURES_DIR,
    RESULTS_DIR,
    SEED,
    TABLES_DIR,
    UCI308_BUTTER_ORDER,
    UCI308_DURATION_S,
    UCI308_FB_APPROX_HZ,
    UCI308_FS_PINN,
    UCI308_FS_RAW,
    UCI308_HP_CUTOFF_HZ,
    set_seed,
)
from src.dsp.filters import design_butterworth, fir_decimate_stage, median_filter, zero_phase_filtfilt
from src.dsp.spectral import dft_spectrum
from src.viz.plots import save_figure, setup_style
import matplotlib.pyplot as plt


class FourierNet(nn.Module):
    """Jaringan t -> [y_hat_1..16, u] dengan embedding Fourier multi-skala."""

    def __init__(
        self,
        n_sensors: int = 16,
        duration_s: float = UCI308_DURATION_S,
        fb_hz: float = UCI308_FB_APPROX_HZ,
        tau_min: float = 2.0,
        hidden: int = 128,
        n_rand_freqs: int = 32,
    ) -> None:
        super().__init__()
        self.n_sensors = int(n_sensors)
        self.duration_s = float(duration_s)
        self.tau_min = float(tau_min)

        slow_cycles = torch.tensor([1, 2, 3, 4, 6, 8, 12, 16], dtype=torch.float32) / self.duration_s
        breath_freqs = torch.tensor([0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0], dtype=torch.float32) * float(fb_hz)
        rand_freqs = torch.abs(torch.randn(n_rand_freqs, dtype=torch.float32)) * (3.0 * float(fb_hz))
        all_freqs = torch.cat([slow_cycles, breath_freqs, rand_freqs], dim=0)
        self.register_buffer("freqs_hz", all_freqs)

        in_dim = 1 + 2 * len(all_freqs)
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.head_y = nn.Linear(hidden, self.n_sensors)
        self.head_u = nn.Linear(hidden, 1)

        # Parameter fisika: K_1 = 1 (atasi ambiguitas skala), tau_i >= tau_min (atasi sensor tercepat)
        self.raw_K_rest = nn.Parameter(torch.zeros(self.n_sensors - 1, dtype=torch.float32))
        self.log_tau_delta = nn.Parameter(torch.full((self.n_sensors,), math.log(20.0), dtype=torch.float32))

    @property
    def tau(self) -> torch.Tensor:
        return self.tau_min + torch.exp(self.log_tau_delta.clamp(-4.0, 5.5))

    @property
    def K(self) -> torch.Tensor:
        k1 = torch.ones(1, dtype=torch.float32, device=self.raw_K_rest.device)
        k_rest = F.softplus(self.raw_K_rest) + 1e-3
        return torch.cat([k1, k_rest], dim=0)

    def forward(self, t_sec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """t_sec: (N, 1) -> (y_hat (N, 16), u (N,)) dengan u >= 0."""
        s = t_sec / self.duration_s
        phase = 2.0 * math.pi * t_sec * self.freqs_hz.unsqueeze(0)
        feats = torch.cat([s, torch.sin(phase), torch.cos(phase)], dim=-1)
        h = self.backbone(feats)
        y_hat = self.head_y(h)
        u = F.softplus(self.head_u(h).squeeze(-1), beta=3.0)
        return y_hat, u


def _preprocess_uci308_sample(X_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median k=5 -> FIR anti-aliasing -> desimasi 25->5 Hz -> normalisasi tiap sensor."""
    med = median_filter(X_raw.T, k=5)  # (7500, 16)
    dec, _ = fir_decimate_stage(
        med, factor=5, numtaps=101, cutoff_hz=1.5, fs=UCI308_FS_RAW, window_name="blackman"
    )  # (1500, 16)
    scales = np.maximum(np.max(np.abs(dec), axis=0), 1e-6)
    y_norm = dec / scales[None, :]
    t_5hz = np.arange(len(y_norm), dtype=np.float64) / UCI308_FS_PINN
    return t_5hz, y_norm


def _train_pinn_sample(
    t_5hz: np.ndarray,
    y_norm: np.ndarray,
    tau_min: float = 2.0,
    stage1_steps: int = 1500,
    stage2_steps: int = 2000,
    n_colloc: int = 512,
    seed: int = SEED,
) -> dict[str, Any]:
    set_seed(seed)
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

    model = FourierNet(
        n_sensors=y_norm.shape[1],
        duration_s=UCI308_DURATION_S,
        fb_hz=UCI308_FB_APPROX_HZ,
        tau_min=tau_min,
        hidden=128,
        n_rand_freqs=32,
    )
    t_data_t = torch.tensor(t_5hz[:, None], dtype=torch.float32)
    y_data_t = torch.tensor(y_norm, dtype=torch.float32)

    # Tahap 1: pemanasan data agar y_hat menangkap riak napas 0,075 Hz secara presisi
    opt1 = torch.optim.Adam(model.parameters(), lr=5e-3)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=stage1_steps, eta_min=5e-4)
    for _ in range(stage1_steps):
        y_hat, _ = model(t_data_t)
        loss = torch.mean((y_hat - y_data_t) ** 2)
        opt1.zero_grad()
        loss.backward()
        opt1.step()
        sched1.step()

    # Tahap 2: pelatihan gabungan PINN dengan torch.autograd.grad pada titik kolokasi acak
    opt2 = torch.optim.Adam(model.parameters(), lr=1.5e-3)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=stage2_steps, eta_min=2e-4)

    for _ in range(stage2_steps):
        y_hat, _ = model(t_data_t)
        l_data = torch.mean((y_hat - y_data_t) ** 2)

        # Titik kolokasi acak BARU setiap iterasi (bukan grid tetap!)
        t_col = (torch.rand(n_colloc, 1, dtype=torch.float32) * float(t_5hz[-1])).requires_grad_(True)
        y_col, u_col = model(t_col)

        dy_dt_list = []
        for i in range(model.n_sensors):
            g_i = torch.autograd.grad(y_col[:, i].sum(), t_col, create_graph=True)[0][:, 0]
            dy_dt_list.append(g_i)
        dy_dt = torch.stack(dy_dt_list, dim=1)  # (N_col, 16)

        tau_v = model.tau.unsqueeze(0)
        k_v = model.K.unsqueeze(0)
        res = dy_dt - (k_v * u_col.unsqueeze(1) - y_col) / tau_v
        l_phys = torch.mean(res ** 2)

        loss = l_data + 5.0 * l_phys
        opt2.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt2.step()
        sched2.step()

    model.eval()
    with torch.no_grad():
        y_pred_t, u_pred_t = model(t_data_t)
        y_pred = y_pred_t.cpu().numpy()
        u_raw = u_pred_t.cpu().numpy()
        tau_np = model.tau.cpu().numpy()
        k_raw_np = model.K.cpu().numpy()

    # Normalisasi skala kanonik: max u(t) = 1.0, K_i <- K_i * max(u)
    u_max = float(np.max(u_raw))
    if u_max > 1e-8:
        u_norm = u_raw / u_max
        k_np = k_raw_np * u_max
    else:
        u_norm = u_raw
        k_np = k_raw_np

    # R^2 kecocokan y_hat terhadap data terukur
    ss_res = np.sum((y_norm - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_norm - np.mean(y_norm, axis=0, keepdims=True)) ** 2, axis=0)
    r2_sensors = 1.0 - ss_res / np.maximum(ss_tot, 1e-12)

    # Validasi frekuensi pada jendela paparan [40, 170] s memakai Butterworth HP 0.07 Hz fasa-nol
    b_hp, a_hp = design_butterworth(UCI308_BUTTER_ORDER, UCI308_HP_CUTOFF_HZ, UCI308_FS_PINN, "high")
    y_hf = zero_phase_filtfilt(b_hp, a_hp, y_norm)  # (1500, 16)
    u_hf = zero_phase_filtfilt(b_hp, a_hp, u_norm)  # (1500,)

    win_mask = (t_5hz >= 40.0) & (t_5hz <= 170.0)
    f_u, mag_u, _ = dft_spectrum(u_hf[win_mask], fs=UCI308_FS_PINN, window_name="hann", nfft=4096, detrend="linear")
    band = (f_u >= 0.06) & (f_u <= 0.09)
    idx_fb = int(np.argmax(mag_u[band]))
    fb_meas = float(f_u[band][idx_fb])
    u_amp_fb = float(mag_u[band][idx_fb])

    y_amp_fb = np.zeros(y_norm.shape[1], dtype=np.float64)
    for i in range(y_norm.shape[1]):
        f_i, mag_i, _ = dft_spectrum(
            y_hf[win_mask, i], fs=UCI308_FS_PINN, window_name="hann", nfft=4096, detrend="linear"
        )
        j = int(np.argmin(np.abs(f_i - fb_meas)))
        y_amp_fb[i] = float(mag_i[j])

    ratio_measured = (y_amp_fb / np.maximum(k_np * u_amp_fb, 1e-12)).tolist()
    ratio_theory = (1.0 / np.sqrt(1.0 + (2.0 * math.pi * fb_meas * tau_np) ** 2)).tolist()

    return {
        "t_5hz": t_5hz,
        "y_norm": y_norm,
        "y_pred": y_pred,
        "u": u_norm,
        "tau": tau_np.tolist(),
        "K": k_np.tolist(),
        "fb": fb_meas,
        "ratio_measured": ratio_measured,
        "ratio_theory": ratio_theory,
        "r2_sensors": r2_sensors.tolist(),
        "mean_r2": float(np.mean(r2_sensors)),
    }


def run_part4() -> dict[str, Any]:
    """Jalankan Bagian 4 (P3: PINN waktu-kontinu) untuk >=3 sampel berbeda kelas."""
    set_seed(SEED)
    setup_style()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    d308 = load_uci308()
    meta = d308["meta"]
    samples_to_run = [
        ("eth-1", 102),
        ("ace-1", 106),
        ("ace-0.3-eth-0.1", 104),
    ]

    results_json: dict[str, Any] = {}
    full_outputs: dict[str, dict[str, Any]] = {}

    for label, exp_id in samples_to_run:
        t0 = time.perf_counter()
        idx_row = int(np.where(meta["exp"].to_numpy(dtype=int) == exp_id)[0][0])
        t_5hz, y_norm = _preprocess_uci308_sample(d308["X"][idx_row])
        out = _train_pinn_sample(t_5hz, y_norm, tau_min=2.0, stage1_steps=1500, stage2_steps=2000, seed=SEED)
        dt_s = time.perf_counter() - t0
        full_outputs[label] = out
        results_json[label] = {
            "tau": [float(x) for x in out["tau"]],
            "K": [float(x) for x in out["K"]],
            "fb": float(out["fb"]),
            "ratio_measured": [float(x) for x in out["ratio_measured"]],
            "ratio_theory": [float(x) for x in out["ratio_theory"]],
        }
        r_corr = float(np.corrcoef(out["ratio_measured"], out["ratio_theory"])[0, 1])
        print(
            f"[Part 4] {label} (exp={exp_id}, {dt_s:.1f}s): mean_R2={out['mean_r2']:.4f}, "
            f"fb={out['fb']:.4f} Hz, freq_ratio_corr={r_corr:.3f}",
            flush=True,
        )

    # Studi sensitivitas tau_min pada eth-1 (simpan ke berkas terpisah agar skema JSON utama bersih)
    idx_102 = int(np.where(meta["exp"].to_numpy(dtype=int) == 102)[0][0])
    t_5_eth, y_5_eth = _preprocess_uci308_sample(d308["X"][idx_102])
    tau_min_ablation: dict[str, Any] = {}
    for tm in (0.5, 2.0, 5.0):
        out_tm = _train_pinn_sample(t_5_eth, y_5_eth, tau_min=tm, stage1_steps=1000, stage2_steps=1200, seed=SEED)
        tau_min_ablation[str(tm)] = {
            "tau": out_tm["tau"],
            "mean_r2": out_tm["mean_r2"],
            "fb": out_tm["fb"],
            "ratio_corr": float(np.corrcoef(out_tm["ratio_measured"], out_tm["ratio_theory"])[0, 1]),
        }
    (RESULTS_DIR / "part4_tau_min_ablation.json").write_text(json.dumps(tau_min_ablation, indent=2), encoding="utf-8")

    # Tabel stabilitas tau_i antar-sampel (koefisien variasi)
    tau_mat = np.array([results_json[lbl]["tau"] for lbl, _ in samples_to_run])  # (3, 16)
    tau_mean = np.mean(tau_mat, axis=0)
    tau_std = np.std(tau_mat, axis=0)
    tau_cv = tau_std / np.maximum(tau_mean, 1e-9)

    tbl_rows = []
    for s in range(16):
        row = {"sensor": f"S{s + 1}"}
        for idx_l, (lbl, _) in enumerate(samples_to_run):
            row[f"tau_{lbl}_s"] = float(tau_mat[idx_l, s])
        row["tau_mean_s"] = float(tau_mean[s])
        row["tau_std_s"] = float(tau_std[s])
        row["cv"] = float(tau_cv[s])
        tbl_rows.append(row)
    pd.DataFrame(tbl_rows).to_csv(TABLES_DIR / "part4_tau_stability.csv", index=False)

    # Figur 1: u(t) dan kecocokan y_hat terhadap data pada eth-1
    o_eth = full_outputs["eth-1"]
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.4), sharex=True)
    axes[0].plot(o_eth["t_5hz"], o_eth["u"], color="crimson", linewidth=1.3, label="Masukan laten u(t) >= 0 (max=1)")
    axes[0].axvspan(40.0, 170.0, color="wheat", alpha=0.35, label="Jendela analisis frekuensi")
    axes[0].set_ylabel("u(t) ternormalisasi")
    axes[0].set_title("Bagian 4 (P3): Masukan Laten Bersama u(t) dan Kecocokan Sensor (eth-1)")
    axes[0].legend(loc="upper right", fontsize=8.5)

    for s_idx, clr in ((0, "tab:blue"), (2, "tab:green"), (7, "tab:purple"), (12, "tab:orange")):
        axes[1].plot(o_eth["t_5hz"], o_eth["y_norm"][:, s_idx], color=clr, alpha=0.45, linewidth=1.0, label=f"S{s_idx + 1} data")
        axes[1].plot(o_eth["t_5hz"], o_eth["y_pred"][:, s_idx], color=clr, linestyle="--", linewidth=1.2, label=f"S{s_idx + 1} PINN")
    axes[1].set_xlabel("Waktu (s)")
    axes[1].set_ylabel("dR/R0 ternormalisasi")
    axes[1].legend(ncol=4, fontsize=7.5)
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "part4_u_and_sensors.png")

    # Figur 2: validasi domain frekuensi |Y_i(fb)| / (K_i |U(fb)|) vs kurva teori
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    tau_grid = np.linspace(1.5, max(50.0, float(np.max(tau_mat)) * 1.1), 300)
    fb_ref = float(np.mean([results_json[lbl]["fb"] for lbl, _ in samples_to_run]))
    ax.plot(tau_grid, 1.0 / np.sqrt(1.0 + (2.0 * math.pi * fb_ref * tau_grid) ** 2), "k-", linewidth=1.5, label=r"Teori: $1/\sqrt{1+(2\pi f_b \tau)^2}$")
    markers = ["o", "s", "^"]
    colors = ["tab:blue", "crimson", "tab:green"]
    for (lbl, _), mk, col in zip(samples_to_run, markers, colors):
        ent = results_json[lbl]
        ax.scatter(ent["tau"], ent["ratio_measured"], marker=mk, color=col, alpha=0.85, s=36, label=f"Terukur ({lbl}, fb={ent['fb']:.4f} Hz)")
    ax.set_xlabel("Konstanta waktu tau_i (s)")
    ax.set_ylabel("|Y_i(fb)| / (K_i |U(fb)|)")
    ax.set_title("Bagian 4.5: Validasi Domain Frekuensi pada Frekuensi Napas fb")
    ax.legend(fontsize=8)
    save_figure(fig, FIGURES_DIR / "part4_freq_validation.png")

    (RESULTS_DIR / "part4_results.json").write_text(json.dumps(results_json, indent=2), encoding="utf-8")
    print(f"[Part 4] Selesai! Median CV tau_i antar-sampel = {float(np.median(tau_cv)):.3f}.", flush=True)
    return results_json
