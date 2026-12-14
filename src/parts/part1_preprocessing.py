"""Bagian 1 — Prapemrosesan dan Analisis Sinyal (Bobot 20%).

Penanggung jawab:
- Orang A: Sub-bagian 1.1–1.5 (UCI 322 & cache 1 Hz)
- Orang C: Sub-bagian 1.6 (UCI 308 spektrum, Butterworth fasa nol, fitur Alf/Ahf)

Sub-bagian wajib:
- 1.1 Grid seragam (UCI 322): interpolasi ke 100 Hz, laporkan cap waktu duplikat & terlewat.
- 1.2 Spektrum: PSD Welch sinyal 100 Hz (min. 3 kanal), frekuensi 99% daya, garis interferensi ~40 Hz.
- 1.3 Desimasi anti-aliasing: FIR metode jendela 100->10->1 Hz, bandingkan galat maks vs scipy.signal.decimate,
      bangun cache 1 Hz via `eas_data.cache_322`.
- 1.4 Turunan: Savitzky-Golay [7] vs beda hingga untuk dua ukuran jendela.
- 1.5 Respons tangga: deteksi perubahan set point (transisi terisolasi >=75 s), fit orde satu + tunda
      (median tau+, tau-, delay per sensor), korelasi silang, bandingkan dengan tau_c = V/Q = 12 s.
- 1.6 UCI 308: DFT untuk f_b & harmonik, Butterworth orde 3 (0.01 Hz LP; 0.07 Hz HP) fasa nol [8],
      rekonstruksi fitur Alf/Ahf 13 siklus & bandingkan dengan features.csv.

Luaran:
- results/part1_metrics.json
- results/figures/: psd_100hz, fir_antialiasing, step_response, uci308_spectrum
- results/tables/: tau_delay_per_sensor.csv
"""

from __future__ import annotations

from src.config import RESULTS_DIR, set_seed


def run_part1() -> None:
    """Jalankan seluruh pipeline Bagian 1 dan simpan luaran JSON, figur, serta tabel."""
    set_seed()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raise NotImplementedError(
        "TODO (Orang A & C): implementasikan Bagian 1.1–1.6 setelah kit starter (eas_data.py) tersedia."
    )
