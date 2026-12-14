"""Bagian 3 — P2: Masalah Balik, Menaksir Konsentrasi (Bobot 30%).

Penanggung jawab:
- Orang B: `MOXArray.residual`, pelatihan `part3`, grid 3 fraksi x 5 lambda x 3 seed + baseline (b)
- Orang A: baseline (a) inversi fisika titik demi titik, metrik RMSE/R^2, tunda efektif (xcorr), heatmap

Sub-bagian wajib:
- 3.1 Implementasikan `MOXArray.residual` (Pers. 5) & `part3`. Ambil label sebagai blok berurutan 200 s
      dari rentang latih (BUKAN titik acak).
- 3.2 Jalankan grid: fraksi label {1, 0.1, 0.03} x lambda {0, 1e-3, 1e-2, 1e-1, 1} x 3 seed [2026, 2027, 2028].
      Jelaskan normalisasi residual agar lambda dapat ditafsirkan.
      INGAT: jangan bocorkan label uji untuk pemilihan lambda maupun early stopping!
- 3.3 Bandingkan dengan 2 baseline:
      (a) inversi fisika titik demi titik: min sum(r_i^2) s.t. c >= 0 tanpa jaringan,
      (b) jaringan data-saja (lambda = 0).
- 3.4 Metrik pada data uji: RMSE (ppm), R^2 untuk tiap gas (CO, C2H4), & tunda efektif dari puncak xcorr.
- 3.5 Sajikan heatmap/tabel RMSE terhadap (fraksi label, lambda) + plot 1200 s aktual vs estimasi.
- 3.6 Diskusi kompromi lambda, kaitan dengan kualitas model Bagian 2, & nyatakan apakah residual dievaluasi
      pada masukan uji (tanpa label).

Luaran (Lampiran A):
- results/part3_results.json
  Schema: {"<frac>_<lambda>": {"rmse_ppm": [CO, C2H4], "r2": [CO, C2H4],
           "lag_s": [CO, C2H4], "seeds": [2026, 2027, 2028]}, "physics_only": {...}}
- results/figures/: part3_heatmap_rmse, part3_est_vs_true_1200s
- results/tables/: part3_grid_and_baselines.csv
"""

from __future__ import annotations

from src.config import RESULTS_DIR, set_seed


def run_part3() -> None:
    """Jalankan grid Bagian 3, 2 baseline, perhitungan metrik & tunda efektif, serta simpan luaran."""
    set_seed()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raise NotImplementedError(
        "TODO (Orang B & A): implementasikan grid 45-run, baseline fisika, dan evaluasi Bagian 3."
    )
