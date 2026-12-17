"""Model fisika sensor gas MOX, chamber pencampur, filter EMA, dan decoder drift."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def chamber_response(
    c_in: np.ndarray | torch.Tensor,
    tau_c: float = 12.0,
    t_d: float = 0.0,
    dt: float = 1.0,
) -> np.ndarray | torch.Tensor:
    """Diskretisasi ZOH eksak chamber pencampur orde-1 (Persamaan 2):

        c[n] = a * c[n-1] + (1 - a) * c_in[n - n_d],   a = exp(-dt / tau_c)

    Mendukung NumPy array dan PyTorch tensor 1D (T,) atau 2D (T, G).
    """
    n_d = max(0, int(round(t_d / dt)))
    a = math.exp(-dt / float(tau_c))

    if isinstance(c_in, torch.Tensor):
        is_1d = c_in.ndim == 1
        arr = c_in[:, None] if is_1d else c_in
        t_len, n_ch = arr.shape
        if n_d > 0:
            pad = arr[:1].expand(min(n_d, t_len), n_ch)
            delayed = torch.cat([pad, arr[: max(0, t_len - n_d)]], dim=0)[:t_len]
        else:
            delayed = arr
        out = [delayed[0]]
        one_minus_a = 1.0 - a
        prev = delayed[0]
        for k in range(1, t_len):
            prev = a * prev + one_minus_a * delayed[k]
            out.append(prev)
        res = torch.stack(out, dim=0)
        return res[:, 0] if is_1d else res

    arr_np = np.asarray(c_in, dtype=np.float64)
    is_1d = arr_np.ndim == 1
    if is_1d:
        arr_np = arr_np[:, None]
    t_len, n_ch = arr_np.shape
    if n_d > 0:
        pad = np.repeat(arr_np[:1], min(n_d, t_len), axis=0)
        delayed = np.concatenate([pad, arr_np[: max(0, t_len - n_d)]], axis=0)[:t_len]
    else:
        delayed = arr_np
    out_np = np.empty_like(delayed, dtype=np.float64)
    out_np[0] = delayed[0]
    one_minus_a = 1.0 - a
    for k in range(1, t_len):
        out_np[k] = a * out_np[k - 1] + one_minus_a * delayed[k]
    return out_np[:, 0] if is_1d else out_np


class MOXArray(nn.Module):
    """Model dinamika orde-1 larik sensor MOX dengan kesetimbangan hukum pangkat (Pers. 3)."""

    def __init__(
        self,
        n_sensors: int = 15,
        scale_x: float = 600.0,
        scale_e: float = 20.0,
        tau_min: float = 1.0,
        symmetric_tau: bool = False,
        init_g0: np.ndarray | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.n_sensors = int(n_sensors)
        self.scale_x = float(scale_x)
        self.scale_e = float(scale_e)
        self.tau_min = float(tau_min)
        self.symmetric_tau = bool(symmetric_tau)

        if init_g0 is None:
            g0_tensor = torch.zeros(self.n_sensors, dtype=torch.float32)
        else:
            g0_tensor = torch.as_tensor(init_g0, dtype=torch.float32).clone()

        self.g0 = nn.Parameter(g0_tensor)
        self.raw_beta = nn.Parameter(torch.full((self.n_sensors,), 0.5, dtype=torch.float32))
        self.log_kX_scaled = nn.Parameter(torch.zeros(self.n_sensors, dtype=torch.float32))
        self.log_kE_scaled = nn.Parameter(torch.zeros(self.n_sensors, dtype=torch.float32))
        # Parameterisasi logaritmik agar tau >= tau_min dan stabil saat optimisasi
        self.log_tau_up = nn.Parameter(torch.full((self.n_sensors,), math.log(24.0), dtype=torch.float32))
        self.log_tau_down = nn.Parameter(torch.full((self.n_sensors,), math.log(44.0), dtype=torch.float32))

    @property
    def beta(self) -> torch.Tensor:
        return F.softplus(self.raw_beta) + 1e-4

    @property
    def k_X(self) -> torch.Tensor:
        return torch.exp(self.log_kX_scaled.clamp(-8.0, 8.0)) / self.scale_x

    @property
    def k_E(self) -> torch.Tensor:
        return torch.exp(self.log_kE_scaled.clamp(-8.0, 8.0)) / self.scale_e

    @property
    def tau_up(self) -> torch.Tensor:
        return self.tau_min + torch.exp(self.log_tau_up.clamp(-4.0, 6.5))

    @property
    def tau_down(self) -> torch.Tensor:
        if self.symmetric_tau:
            return self.tau_up
        return self.tau_min + torch.exp(self.log_tau_down.clamp(-4.0, 6.5))

    def equilibrium(self, c_X: torch.Tensor, c_E: torch.Tensor) -> torch.Tensor:
        """Hitung keadaan kesetimbangan y_eq = g0 + beta * ln(1 + k_X*c_X + k_E*c_E)."""
        cx = torch.clamp(c_X, min=0.0).unsqueeze(-1)
        ce = torch.clamp(c_E, min=0.0).unsqueeze(-1)
        arg = 1.0 + self.k_X * cx + self.k_E * ce
        return self.g0 + self.beta * torch.log(arg)

    def simulate(
        self,
        c_X: torch.Tensor,
        c_E: torch.Tensor,
        y0: torch.Tensor,
        dt: float = 1.0,
    ) -> torch.Tensor:
        """Integrasi Euler eksplisit ODE orde-1 terdiferensiasi untuk seluruh lintasan."""
        unbatched = c_X.ndim == 1
        if unbatched:
            c_X = c_X.unsqueeze(0)
            c_E = c_E.unsqueeze(0)
            y0 = y0.unsqueeze(0)

        t_len = c_X.shape[1]
        y_eq = self.equilibrium(c_X, c_E)  # (B, T, C)
        tau_u = self.tau_up
        tau_d = self.tau_down

        states = [y0]
        y_curr = y0
        for t in range(t_len - 1):
            diff = y_eq[:, t, :] - y_curr
            tau = torch.where(diff >= 0.0, tau_u, tau_d)
            step = torch.clamp(dt / tau, max=0.95)
            y_curr = y_curr + step * diff
            states.append(y_curr)

        y_sim = torch.stack(states, dim=1)
        return y_sim.squeeze(0) if unbatched else y_sim

    def residual(
        self,
        y: torch.Tensor,
        y_dot: torch.Tensor,
        c_X: torch.Tensor,
        c_E: torch.Tensor,
        normalize_std: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Residual fisika Persamaan (5):

            r_i[n] = y_dot_i[n] - (y_eq_i(c[n]) - y_i[n]) / tau_i(+-)

        Jika `normalize_std` (sigma_ydot per sensor pada rentang latih) diberikan,
        mengembalikan residual tak-berdimensi r_i / normalize_std sehingga skala rugi
        fisika seorde O(1) dan sensor lambat/drift tidak mendominasi rugi kuadrat.
        """
        y_eq = self.equilibrium(c_X, c_E)
        diff = y_eq - y
        tau = torch.where(diff >= 0.0, self.tau_up, self.tau_down)
        r = y_dot - diff / tau
        if normalize_std is not None:
            return r / normalize_std
        return r


def ema_time_constant(alpha: float, fs: float = 100.0) -> dict[str, float]:
    """Konstanta waktu ekuivalen filter EMA orde-1: tau = -T_s / ln(1 - alpha)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha harus di dalam (0, 1)")
    ts = 1.0 / float(fs)
    tau_samples = -1.0 / math.log(1.0 - alpha)
    tau_seconds = -ts / math.log(1.0 - alpha)
    return {
        "alpha": float(alpha),
        "fs_hz": float(fs),
        "ts_s": ts,
        "tau_samples": tau_samples,
        "tau_s": tau_seconds,
    }


class DriftDecoder(nn.Module):
    """Decoder fisika UCI 270 (Bagian Bonus B.2):

        ln(Delta R_s) = alpha_s + delta_s(b) + beta_s * ln(c_hat)

    dengan delta_s(batch=1) = 0 sebagai acuan.
    """

    def __init__(self, n_sensors: int = 16, n_batches: int = 10) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(n_sensors, dtype=torch.float32))
        self.raw_beta = nn.Parameter(torch.ones(n_sensors, dtype=torch.float32))
        # Batch 1 (indeks 0) dibekukan pada nol sebagai acuan; batch 2..10 dapat bergeser
        self.delta_free = nn.Parameter(torch.zeros(n_batches - 1, n_sensors, dtype=torch.float32))

    @property
    def beta(self) -> torch.Tensor:
        return F.softplus(self.raw_beta) + 1e-3

    @property
    def delta(self) -> torch.Tensor:
        zero_ref = torch.zeros(1, self.alpha.shape[0], dtype=self.alpha.dtype, device=self.alpha.device)
        return torch.cat([zero_ref, self.delta_free], dim=0)

    def forward(self, ln_c_hat: torch.Tensor, batch_idx0: torch.Tensor) -> torch.Tensor:
        """Prediksi ln(Delta R_s) untuk batch_idx0 (0..9) dan ln(c_hat) (N,)."""
        d = self.delta[batch_idx0]  # (N, 16)
        return self.alpha.unsqueeze(0) + d + ln_c_hat.unsqueeze(-1) * self.beta.unsqueeze(0)
