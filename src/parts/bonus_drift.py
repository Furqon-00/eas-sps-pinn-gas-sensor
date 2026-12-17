"""Bagian Bonus — Drift 36 Bulan UCI 270 (Maksimum +10).

Mencakup:
- Verifikasi metadata UCI 270 & reproduksi Gambar 5 (akurasi SVM, hukum pangkat, PCA).
- B.1: Konstanta waktu EMA tau(alpha) untuk alpha in {0.001, 0.01, 0.1} & korelasi empiris vs tunak.
- B.2-B.3: Regresi ln(c) per gas dengan decoder fisika ln(Delta R_s) = alpha_s + delta_s(b) + beta_s ln(c_hat),
  dilatih hanya dengan label batch 1-2 dan fitur tak berlabel batch 3-10, vs regresi data-saja,
  beserta analisis ambiguitas drift-konsentrasi per batch.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from eas_data import export_uci270_processed, load_uci270
from eas_physics import DriftDecoder, ema_time_constant
from src.config import (
    FIGURES_DIR,
    RESULTS_DIR,
    SEED,
    TABLES_DIR,
    UCI270_CLASS_MAP,
    UCI270_EMA_ALPHAS,
    UCI270_FS_HZ,
    set_seed,
)
from src.viz.plots import save_figure, setup_style
import matplotlib.pyplot as plt


class _LogConcEncoder(nn.Module):
    def __init__(self, n_sensors: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_sensors, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, z_norm: torch.Tensor) -> torch.Tensor:
        return self.net(z_norm).squeeze(-1)


def _train_data_only_gas(
    z_norm_tr: torch.Tensor,
    ln_c_tr: torch.Tensor,
    z_norm_all: torch.Tensor,
    seed: int = SEED,
) -> np.ndarray:
    set_seed(seed)
    enc = _LogConcEncoder(n_sensors=z_norm_tr.shape[1], hidden=32)
    opt = torch.optim.AdamW(enc.parameters(), lr=1e-2, weight_decay=1e-2)
    for _ in range(500):
        pred = enc(z_norm_tr)
        loss = torch.mean((pred - ln_c_tr) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
    enc.eval()
    with torch.no_grad():
        return enc(z_norm_all).cpu().numpy()


def _train_physics_drift_gas(
    z_all_np: np.ndarray,
    mask_pos_np: np.ndarray,
    z_norm_all_np: np.ndarray,
    ln_c_np: np.ndarray,
    batch_np: np.ndarray,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Latih encoder + DriftDecoder memakai label batch 1-2 dan fitur tak berlabel batch 3-10."""
    set_seed(seed)
    tr_mask = batch_np <= 2
    n_sensors = z_all_np.shape[1]

    # Inisialisasi OLS alpha_s, beta_s dari batch 1-2 saja
    alpha_init = np.zeros(n_sensors, dtype=np.float32)
    beta_init = np.ones(n_sensors, dtype=np.float32)
    for s in range(n_sensors):
        ok = tr_mask & mask_pos_np[:, s]
        if np.sum(ok) >= 5 and np.std(ln_c_np[ok]) > 1e-6:
            slope, intercept = np.polyfit(ln_c_np[ok], z_all_np[ok, s], 1)
            beta_init[s] = float(np.clip(slope, 0.05, 3.0))
            alpha_init[s] = float(intercept)

    enc = _LogConcEncoder(n_sensors=n_sensors, hidden=32)
    dec = DriftDecoder(n_sensors=n_sensors, n_batches=10)
    with torch.no_grad():
        dec.alpha.copy_(torch.from_numpy(alpha_init))
        # inverse softplus untuk beta_init
        b_safe = np.maximum(beta_init - 1e-3, 1e-3)
        dec.raw_beta.copy_(torch.from_numpy(np.log(np.expm1(b_safe)).astype(np.float32)))

    z_t = torch.tensor(z_all_np, dtype=torch.float32)
    m_t = torch.tensor(mask_pos_np, dtype=torch.float32)
    zn_t = torch.tensor(z_norm_all_np, dtype=torch.float32)
    lnc_t = torch.tensor(ln_c_np, dtype=torch.float32)
    tr_t = torch.tensor(tr_mask, dtype=torch.bool)
    b0_t = torch.tensor(batch_np - 1, dtype=torch.long)

    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()), lr=1e-2, weight_decay=5e-3)
    for _ in range(700):
        ln_c_hat = enc(zn_t)
        l_sup = torch.mean((ln_c_hat[tr_t] - lnc_t[tr_t]) ** 2)

        z_hat = dec(ln_c_hat, b0_t)
        sq_err = ((z_hat - z_t) ** 2) * m_t
        l_rec = torch.sum(sq_err) / torch.clamp(torch.sum(m_t), min=1.0)

        delta_mat = dec.delta  # (10, 16)
        l_smooth = torch.mean((delta_mat[1:] - delta_mat[:-1]) ** 2)

        loss = l_sup + 0.5 * l_rec + 0.1 * l_smooth
        opt.zero_grad()
        loss.backward()
        opt.step()

    enc.eval()
    dec.eval()
    with torch.no_grad():
        ln_c_hat_np = enc(zn_t).cpu().numpy()
        delta_np = dec.delta.cpu().numpy()
        beta_np = dec.beta.cpu().numpy()
    return ln_c_hat_np, delta_np, beta_np


def run_bonus() -> dict[str, Any]:
    """Jalankan Bagian Bonus (UCI 270) dan simpan JSON, figur, serta tabel."""
    set_seed(SEED)
    setup_style()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    export_uci270_processed()
    d = load_uci270()
    X = d["X"]  # (13910, 128)
    y_cls = d["y_class"]
    conc = d["conc"]
    batch = d["batch"]

    # Verifikasi metadata & jumlah sampel negatif Delta R
    dR = X[:, 0::8]  # (13910, 16)
    norm_dR = X[:, 1::8]
    ema_up_001 = X[:, 2::8]
    ema_up_01 = X[:, 3::8]
    ema_up_1 = X[:, 4::8]

    class_counts = {UCI270_CLASS_MAP[k]: int(np.sum(y_cls == k)) for k in range(1, 7)}
    conc_ranges = {
        UCI270_CLASS_MAP[k]: [float(np.min(conc[y_cls == k])), float(np.max(conc[y_cls == k]))]
        for k in range(1, 7)
    }
    neg_dr_per_batch = {int(b): int(np.sum(dR[batch == b] <= 0.0)) for b in range(1, 11)}

    # B.1 Analisis konstanta waktu EMA
    ema_tau = [ema_time_constant(a, fs=UCI270_FS_HZ) for a in UCI270_EMA_ALPHAS]
    ema_corrs = {}
    for label, feat in (("alpha_0.001", ema_up_001), ("alpha_0.01", ema_up_01), ("alpha_0.1", ema_up_1)):
        ema_corrs[label] = {
            "corr_with_dR": float(np.corrcoef(feat.ravel(), dR.ravel())[0, 1]),
            "corr_with_norm_dR": float(np.corrcoef(feat.ravel(), norm_dR.ravel())[0, 1]),
            "mean_ratio_to_norm_dR": float(np.mean(np.abs(feat)) / np.mean(np.abs(norm_dR))),
        }

    # Reproduksi Gambar 5: akurasi SVM 6-gas, hukum pangkat, PCA log(Delta R)
    acc_b1, acc_b12 = [], []
    b_tests = list(range(2, 11))
    scaler1 = StandardScaler().fit(X[batch == 1])
    clf1 = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=SEED).fit(scaler1.transform(X[batch == 1]), y_cls[batch == 1])
    for b in b_tests:
        acc_b1.append(100.0 * float(np.mean(clf1.predict(scaler1.transform(X[batch == b])) == y_cls[batch == b])))

    scaler12 = StandardScaler().fit(X[batch <= 2])
    clf12 = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=SEED).fit(scaler12.transform(X[batch <= 2]), y_cls[batch <= 2])
    for b in b_tests:
        acc_b12.append(100.0 * float(np.mean(clf12.predict(scaler12.transform(X[batch == b])) == y_cls[batch == b])))

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
    axes[0].plot(b_tests, acc_b1, "o-", label="Latih batch 1")
    axes[0].plot(b_tests[1:], acc_b12[1:], "s-", label="Latih batch 1-2")
    axes[0].set_xlabel("Batch uji")
    axes[0].set_ylabel("Akurasi (%)")
    axes[0].set_title("Peluruhan Akurasi SVM 6 Gas Akibat Drift")
    axes[0].set_ylim(0, 105)
    axes[0].legend(fontsize=8)

    eth_mask = y_cls == 1
    for b in (1, 3, 6, 10):
        m = eth_mask & (batch == b) & (dR[:, 0] > 0)
        axes[1].loglog(conc[m], dR[m, 0], ".", alpha=0.55, markersize=3.5, label=f"batch {b}")
    axes[1].set_xlabel("Konsentrasi etanol (ppmv)")
    axes[1].set_ylabel("Delta R sensor 1")
    axes[1].set_title("Pergeseran Hukum Pangkat Antar-Batch")
    axes[1].legend(fontsize=7.5)

    log_dr_eth = np.log(np.maximum(dR[eth_mask], 1.0))
    pca = PCA(n_components=2, random_state=SEED).fit_transform(log_dr_eth)
    b_eth = batch[eth_mask]
    for b in (1, 3, 6, 10):
        mb = b_eth == b
        axes[2].scatter(pca[mb, 0], pca[mb, 1], s=8, alpha=0.6, label=f"batch {b}")
    axes[2].set_xlabel("PC1")
    axes[2].set_ylabel("PC2")
    axes[2].set_title("Etanol di Ruang PCA log(Delta R)")
    axes[2].legend(fontsize=7.5)
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "bonus_uci270_diagnostics.png")

    # B.2-B.3: Regresi ln c per gas (latih hanya batch 1-2)
    per_batch_rows: list[dict[str, Any]] = []
    gas_summaries: dict[str, Any] = {}

    for cls_id, gas_name in UCI270_CLASS_MAP.items():
        g_mask = y_cls == cls_id
        dR_g = dR[g_mask]
        c_g = conc[g_mask]
        b_g = batch[g_mask]
        pos_mask = dR_g > 0.0
        z_g = np.log(np.maximum(dR_g, 1.0))
        ln_c_g = np.log(c_g)

        tr_g = b_g <= 2
        mu_z = np.mean(z_g[tr_g], axis=0)
        sd_z = np.maximum(np.std(z_g[tr_g], axis=0), 1e-4)
        zn_g = (z_g - mu_z) / sd_z

        lnc_pred_data = _train_data_only_gas(
            torch.tensor(zn_g[tr_g], dtype=torch.float32),
            torch.tensor(ln_c_g[tr_g], dtype=torch.float32),
            torch.tensor(zn_g, dtype=torch.float32),
            seed=SEED + cls_id,
        )
        lnc_pred_phys, delta_mat, beta_vec = _train_physics_drift_gas(
            z_g, pos_mask, zn_g, ln_c_g, b_g, seed=SEED + cls_id
        )

        c_hat_data = np.exp(np.clip(lnc_pred_data, -2.0, 9.0))
        c_hat_phys = np.exp(np.clip(lnc_pred_phys, -2.0, 9.0))
        mean_lnc_tr = float(np.mean(ln_c_g[tr_g]))

        worsened_batches = []
        for b in range(1, 11):
            mb = b_g == b
            if not np.any(mb):
                continue
            rel_rmse_data = float(np.sqrt(np.mean(((c_hat_data[mb] - c_g[mb]) / c_g[mb]) ** 2)))
            rel_rmse_phys = float(np.sqrt(np.mean(((c_hat_phys[mb] - c_g[mb]) / c_g[mb]) ** 2)))
            ln_rmse_data = float(np.sqrt(np.mean((lnc_pred_data[mb] - ln_c_g[mb]) ** 2)))
            ln_rmse_phys = float(np.sqrt(np.mean((lnc_pred_phys[mb] - ln_c_g[mb]) ** 2)))

            d_vec = delta_mat[b - 1]
            cos_ambig = float(
                np.dot(d_vec, beta_vec) / max(np.linalg.norm(d_vec) * np.linalg.norm(beta_vec), 1e-12)
            )
            conc_shift = float(np.mean(ln_c_g[mb]) - mean_lnc_tr)

            if b >= 3 and rel_rmse_phys > rel_rmse_data:
                worsened_batches.append(b)

            per_batch_rows.append(
                {
                    "gas": gas_name,
                    "batch": b,
                    "split": "train" if b <= 2 else "test_unlabeled_features",
                    "n_samples": int(np.sum(mb)),
                    "rel_rmse_data_only": rel_rmse_data,
                    "rel_rmse_physics": rel_rmse_phys,
                    "ln_rmse_data_only": ln_rmse_data,
                    "ln_rmse_physics": ln_rmse_phys,
                    "cos_delta_beta_ambiguity": cos_ambig,
                    "delta_l2_norm": float(np.linalg.norm(d_vec)),
                    "batch_mean_lnc_shift": conc_shift,
                }
            )

        te_g = b_g >= 3
        gas_summaries[gas_name] = {
            "test_rel_rmse_data_only": float(np.sqrt(np.mean(((c_hat_data[te_g] - c_g[te_g]) / c_g[te_g]) ** 2))),
            "test_rel_rmse_physics": float(np.sqrt(np.mean(((c_hat_phys[te_g] - c_g[te_g]) / c_g[te_g]) ** 2))),
            "test_ln_rmse_data_only": float(np.sqrt(np.mean((lnc_pred_data[te_g] - ln_c_g[te_g]) ** 2))),
            "test_ln_rmse_physics": float(np.sqrt(np.mean((lnc_pred_phys[te_g] - ln_c_g[te_g]) ** 2))),
            "worsened_batches": worsened_batches,
        }

    df_res = pd.DataFrame(per_batch_rows)
    df_res.to_csv(TABLES_DIR / "bonus_drift_per_batch.csv", index=False)

    # Figur perbandingan RMSE relatif per batch
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 5.8), sharex=True)
    for ax, (_, gas_name) in zip(axes.ravel(), UCI270_CLASS_MAP.items()):
        sub = df_res[df_res["gas"] == gas_name]
        ax.plot(sub["batch"], sub["rel_rmse_data_only"], "o--", label="Data-saja (batch 1-2)")
        ax.plot(sub["batch"], sub["rel_rmse_physics"], "s-", color="crimson", label="Decoder fisika + drift")
        ax.axvline(2.5, color="k", linestyle=":", linewidth=0.9)
        ax.set_title(gas_name)
        ax.set_ylabel("RMSE relatif")
        ax.set_ylim(0, min(2.5, max(1.0, float(max(sub["rel_rmse_data_only"].max(), sub["rel_rmse_physics"].max())) * 1.1)))
        ax.legend(fontsize=7.5)
    for ax in axes[1]:
        ax.set_xlabel("Batch (1-2 latih, 3-10 uji)")
    fig.suptitle("Bagian Bonus (UCI 270): Regresi Konsentrasi Data-Saja vs Decoder Fisika Drift")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "bonus_drift_comparison.png")

    metrics: dict[str, Any] = {
        "metadata_verification": {
            "total_samples": int(len(y_cls)),
            "n_features": int(X.shape[1]),
            "class_map_vergara": UCI270_CLASS_MAP,
            "class_counts": class_counts,
            "conc_ranges_ppmv": conc_ranges,
            "nonpositive_dR_entries_per_batch": neg_dr_per_batch,
        },
        "svm_6gas_accuracy_pct": {
            "test_batches": b_tests,
            "train_batch1": acc_b1,
            "train_batches1_2": acc_b12,
        },
        "bonus_b1_ema": {
            "time_constants": ema_tau,
            "empirical_vs_steady_state": ema_corrs,
        },
        "bonus_b2_b3_gas_summary": gas_summaries,
    }
    (RESULTS_DIR / "bonus_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[Bonus] Selesai! Tersimpan ke results/bonus_metrics.json.", flush=True)
    return metrics
