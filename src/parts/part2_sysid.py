"""Bagian 2 — P1: Identifikasi Sistem dengan Simulasi Terdiferensiasi (Bobot 25%).

Penanggung jawab: Orang B (Ahli Model Fisika)

Sub-bagian wajib:
- 2.1 Implementasikan `chamber_response` (Pers. 2) dan `MOXArray.simulate` (Pers. 3) di `eas_physics.py`.
- 2.2 Latih {g0, kX, kE, beta, tau+, tau-} per sensor dengan multiple shooting (jendela W detik)
      di rentang latih [1200, 24000) s (validasi 20% terakhir: [19440, 24000) s).
      Rentang [24000, akhir] s HANYA untuk uji.
- 2.3 Laporkan R^2 per sensor (latih & uji free-run re-init tiap 1000 s) + bandingkan tau vs Bagian 1.5.
- 2.4 Ablasi: (a) tau simetris vs asimetris, (b) dengan vs tanpa chamber, (c) dua nilai W.
- 2.5 Plot 1 potongan uji 1000 s (terukur vs simulasi) & analisis fisis sensor dengan R^2 uji rendah.

Luaran (Lampiran A):
- results/part2_metrics.json
  Schema: {"channels", "r2_train", "r2_test", "tau_up", "tau_down", "beta",
           "ablation": {"symmetric": ..., "no_chamber": ..., "W": ...}}
- results/figures/: part2_sim_vs_measured_1000s
- results/tables/: part2_r2_and_ablation.csv
"""

from __future__ import annotations

from src.config import RESULTS_DIR, set_seed


def run_part2() -> None:
    """Jalankan identifikasi sistem P1, studi ablasi, dan simpan luaran Bagian 2."""
    set_seed()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raise NotImplementedError(
        "TODO (Orang B): sambungkan ke eas_physics.py & eas_pinn.py (--part 2) setelah kit starter tersedia."
    )
