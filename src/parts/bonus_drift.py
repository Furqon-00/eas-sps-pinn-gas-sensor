"""Bagian Bonus — Drift 36 Bulan UCI 270 (Maksimum +10).

Penanggung jawab: Orang C (setelah Bagian 4 selesai)

Sub-bagian wajib:
- B.1 Turunkan tau(alpha) = -T_s / ln(1 - alpha) untuk alpha in {0.001, 0.01, 0.1}.
      Jelaskan fitur EMA mana yang paling dekat dengan nilai tunak dan alasannya.
- B.2 Bangun regresi ln c per gas dengan decoder fisika:
      ln(Delta R_s) = alpha_s + delta_s(b) + beta_s * ln(c_hat),
      dengan offset drift delta_s(b) halus antar-batch dan batch 1 sebagai acuan.
      Latih HANYA dengan label batch 1–2; batch 3–10 hanya memberi fitur.
- B.3 Bandingkan RMSE relatif per batch terhadap regresi data-saja.
      Analisis batch yang memburuk & sumber ambiguitas antara drift dan konsentrasi.

Catatan metadata UCI 270:
Verifikasi pemetaan kode kelas 1–6 (etanol, etilena, amonia, asetaldehida, aseton, toluena)
terhadap jumlah sampel di artikel Vergara dkk. [5] dan laporkan buktinya.
"""

from __future__ import annotations

from src.config import RESULTS_DIR, set_seed


def run_bonus() -> None:
    """Jalankan eksperimen drift UCI 270 (B.1–B.3) dan simpan hasil evaluasi."""
    set_seed()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    raise NotImplementedError("TODO (Orang C): implementasikan Bagian Bonus UCI 270.")
