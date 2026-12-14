## Ringkasan Perubahan
- Bagian terkait: [ ] Bagian 1 / [ ] Bagian 2 (P1) / [ ] Bagian 3 (P2) / [ ] Bagian 4 (P3) / [ ] Bonus / [ ] Laporan
- Deskripsi singkat:

## Checklist Wajib EAS SPS
- [ ] Nama fungsi dan tanda tangan (signature) di kit starter (`eas_data.py`, `eas_physics.py`, `eas_pinn.py`) **tidak diubah**.
- [ ] Tidak ada file dataset mentah / cache besar yang ikut ter-commit.
- [ ] Algoritma Materi 1–3 memakai implementasi mandiri (atau `enose_sps`), SciPy hanya untuk verifikasi.
- [ ] Tidak ada kebocoran label data uji (`t >= 24000 s` hanya untuk evaluasi akhir; validasi pakai 20% akhir latih `[19440, 24000)`).
- [ ] Seed konsisten (`SEED = 2026`; Bagian 3 memakai `[2026, 2027, 2028]`).
- [ ] Sudah dites ulang secara lokal dan output JSON sesuai Lampiran A (`pytest tests/`).
