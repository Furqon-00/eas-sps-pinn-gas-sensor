"""Bagian 4 — P3: PINN Waktu-Kontinu dengan Autograd (Bobot 25%).

Penanggung jawab: Orang C (Ahli PINN & Frekuensi)

Sub-bagian wajib:
- 4.1 Untuk satu pengukuran UCI 308: anti-aliasing & desimasi ke 5 Hz, lalu normalisasi tiap sensor.
- 4.2 Bangun jaringan t -> [y_hat_1, ..., y_hat_16, u] (mis. FourierNet).
      Residual Pers. (4) WAJIB dihitung dengan `torch.autograd.grad` pada titik kolokasi acak baru tiap iterasi
      (JANGAN pakai turunan numerik!).
- 4.3 Tangani ambiguitas: u = softplus(.) >= 0, skala max u = 1 (atau K_1 = 1), batas fisis tau_i >= tau_min.
      Jelaskan pengaruh pilihan tau_min.
- 4.4 Laporkan tau_i, kurva u(t), dan kecocokan y_hat_i terhadap data.
- 4.5 Validasi frekuensi: dari DFT komponen lolos-tinggi pada jendela paparan, hitung rasio
      |Y_i(f_b)| / (K_i |U(f_b)|) dan bandingkan dengan 1 / sqrt(1 + (2*pi*f_b*tau_i)^2).
      Jelaskan mengapa uji fasa kurang peka bila 2*pi*f_b*tau >> 1.
- 4.6 Ulangi untuk minimal tiga sampel berbeda kelas; hitung stabilitas tau_i (koefisien variasi).

Luaran (Lampiran A):
- results/part4_results.json
  Schema: {"<sample_label>": {"tau": [...16], "K": [...16], "fb": 0.075,
           "ratio_measured": [...], "ratio_theory": [...]}}
- results/figures/: part4_u_and_sensors, part4_freq_validation
- results/tables/: part4_tau_stability.csv
"""

from __future__ import annotations

from src.config import RESULTS_DIR, set_seed


def run_part4() -> None:
    """Jalankan pelatihan PINN waktu-kontinu untuk >=3 sampel UCI 308 dan validasi frekuensi."""
    set_seed()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raise NotImplementedError(
        "TODO (Orang C): implementasikan PINN autograd UCI 308 & validasi domain frekuensi."
    )
