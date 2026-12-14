# EAS Sistem Pengolahan Sinyal — PINN untuk Sinyal Larik Sensor Gas

Proyek kelompok (3 orang) Evaluasi Akhir Semester (EAS) mata kuliah **Sistem Pengolahan Sinyal (SPS)**, Departemen Teknik Instrumentasi, Fakultas Vokasi, Institut Teknologi Sepuluh Nopember (Semester Ganjil 2026/2027).

> **Catatan Kit Starter:** Salin berkas kit starter dari dosen (`eas_data.py`, `eas_physics.py`, `eas_pinn.py`) langsung ke **folder root** repositori ini. **Jangan mengubah nama fungsi maupun tanda tangan (signature) di kit starter** karena penilai akan mengimpornya secara langsung.

---

## 1. Struktur Repositori & Pembagian Tugas

```text
.
├── .github/
│   └── PULL_REQUEST_TEMPLATE.md   # Checklist PR (anti-leakage, SEED=2026, reproduksibilitas)
├── eas_data.py                    # [Kit Starter] taruh di root — JANGAN ubah signature
├── eas_physics.py                 # [Kit Starter] taruh di root — isi bagian TODO
├── eas_pinn.py                    # [Kit Starter] taruh di root — kerangka Bagian 2–4
├── requirements.txt               # Dependensi Python (>=3.10, PyTorch >=2.2)
│
├── data/                          # Dataset lokal UCI (di-ignore Git; lihat data/README.md)
│   └── README.md
│
├── src/                           # Kode modular kelompok
│   ├── config.py                  # Konstanta bersama (SEED=2026, split latih/val/uji, parameter fisika)
│   ├── dsp/                       # [Orang A & C] Algoritma mandiri Materi 1–3 (atau pakai enose_sps)
│   │   ├── convolution.py         #   Savitzky-Golay (smoothing & turunan), korelasi silang
│   │   ├── spectral.py            #   DFT, PSD Welch, estimasi f_b & harmonik UCI 308
│   │   └── filters.py             #   FIR metode jendela, desimasi 100->10->1 Hz, Butterworth, filtfilt
│   ├── parts/                     # Logika inti per bagian tugas
│   │   ├── part1_preprocessing.py #   [Orang A & C] Bagian 1.1–1.6 + verifikasi SciPy + cache 1 Hz
│   │   ├── part2_sysid.py         #   [Orang B]     Bagian 2 (P1): multiple shooting, R^2, ablasi
│   │   ├── part3_inverse.py       #   [Orang B & A] Bagian 3 (P2): grid 3x5x3 seed, baseline, tunda efektif
│   │   ├── part4_continuous_pinn.py # [Orang C]     Bagian 4 (P3): PINN autograd UCI 308, validasi frekuensi
│   │   └── bonus_drift.py         #   [Orang C]     Bonus: UCI 270 drift 36 bulan
│   └── viz/
│       └── plots.py               # Helper plotting konsisten untuk format IEEE 2-kolom
│
├── scripts/                       # Satu perintah per bagian (menghasilkan ulang JSON, figur, tabel)
│   ├── run_part1.py
│   ├── run_part2.py
│   ├── run_part3.py
│   ├── run_part4.py
│   ├── run_bonus.py
│   └── reproduce_all.py
│
├── tests/                         # Pengujian otomatis
│   ├── test_dsp_vs_scipy.py       # Verifikasi implementasi DSP mandiri vs scipy.signal
│   └── test_json_schemas.py       # Validasi skema berkas JSON sesuai Lampiran A
│
├── notebooks/                     # Eksplorasi awal / EDA (bukan jalur reproduksi utama)
├── results/                       # Luaran JSON (Lampiran A), figur (.png/.pdf), tabel (.csv/.tex)
│   ├── figures/
│   └── tables/
├── report/                        # Sumber & PDF laporan (maks. 12 halaman IEEE 2-kolom)
└── slides/                        # Materi presentasi (10 menit + 5 menit tanya jawab)
```

### Pembagian Peran Tim (3 Orang)

| Anggota | Fokus Utama | Folder / Berkas Tanggung Jawab | Luaran JSON |
|---|---|---|---|
| **Orang A** (*Ahli Sinyal*) | Bagian 1.1–1.5 (UCI 322), library DSP bersama, cache 1 Hz, baseline fisika & metrik Bagian 3 | `src/dsp/convolution.py`, `src/dsp/filters.py`, `src/parts/part1_preprocessing.py`, helper metrik Bagian 3 | `results/part1_metrics.json` |
| **Orang B** (*Ahli Model Fisika*) | Bagian 2 (P1 identifikasi sistem + ablasi) & Bagian 3 (P2 grid 45 run + baseline data-saja) | `eas_physics.py`, `eas_pinn.py` (Part 2–3), `src/parts/part2_sysid.py`, `src/parts/part3_inverse.py` | `results/part2_metrics.json`, `results/part3_results.json` |
| **Orang C** (*Ahli PINN & Integrator*) | Bagian 1.6 (UCI 308), Bagian 4 (P3 autograd + validasi frekuensi), Bonus (UCI 270), integrasi repo & laporan IEEE | `src/dsp/spectral.py`, `eas_pinn.py` (Part 4), `src/parts/part4_continuous_pinn.py`, `src/parts/bonus_drift.py`, `report/` | `results/part4_results.json` |

> **Penting (Penilaian Individu ±15):** Setiap anggota wajib memahami dan mampu menjelaskan **bagian mana pun** saat sesi presentasi & tanya jawab.

---

## 2. Instalasi & Setup Awal

1. **Buat virtual environment** (Python ≥ 3.10):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```
2. **Pasang dependensi** (pastikan sinkron dengan `requirements.txt` dari kit starter):
   ```bash
   pip install -r requirements.txt
   ```
3. **Siapkan dataset UCI** (lihat panduan lengkap di [`data/README.md`](data/README.md)) dan atur variabel lingkungan `EAS_DATA`:
   ```powershell
   # Windows PowerShell
   $env:EAS_DATA = "D:\path\ke\data"
   ```
   ```bash
   # Linux / macOS
   export EAS_DATA=/path/ke/data
   ```
4. **Verifikasi pembacaan dataset** (setelah `eas_data.py` dari kit starter ditaruh di root):
   ```bash
   python eas_data.py
   ```

---

## 3. Reproduksi Hasil (Satu Perintah per Bagian)

Sesuai Bab 7 outline EAS, setiap bagian dapat dijalankan ulang dengan satu perintah untuk menghasilkan seluruh berkas JSON, figur, dan tabel:

```bash
# Bagian 1: Prapemrosesan, analisis sinyal, verifikasi SciPy, & cache 1 Hz
python scripts/run_part1.py

# Bagian 2 (P1): Identifikasi sistem dengan simulasi terdiferensiasi & ablasi
python scripts/run_part2.py

# Bagian 3 (P2): Masalah balik, grid (3 fraksi x 5 lambda x 3 seed), & 2 baseline
python scripts/run_part3.py

# Bagian 4 (P3): PINN waktu-kontinu UCI 308 (autograd) & validasi frekuensi (>=3 sampel)
python scripts/run_part4.py

# Bagian Bonus: Drift 36 bulan UCI 270
python scripts/run_bonus.py

# Verifikasi menyeluruh (jalankan seluruh pipeline & uji skema JSON + DSP)
python scripts/reproduce_all.py
pytest tests/
```

---

## 4. Alur Kerja Git (Kolaborasi 3 Orang)

Agar tidak terjadi konflik merge maupun perubahan tak sengaja pada `main`:

1. **Branch utama:**
   - `main`: selalu dalam keadaan *clean* dan bisa dijalankan ulang (reproducible).
   - `dev`: cabang integrasi sementara sebelum digabung ke `main`.
2. **Branch fitur per orang:**
   - Orang A: `feat/part1-dsp-uci322`, `feat/part3-baselines`
   - Orang B: `feat/part2-p1-sysid`, `feat/part3-p2-grid`
   - Orang C: `feat/part1-uci308`, `feat/part4-p3-pinn`, `feat/bonus-uci270`, `docs/report-ieee`
3. **Aturan wajib sebelum Pull Request:**
   - Tarik perubahan terbaru: `git pull origin dev`
   - Jangan pernah commit dataset mentah (`data/uci*`) atau cache besar.
   - Jangan mengubah nama/signature fungsi di kit starter (`eas_data.py`, `eas_physics.py`, `eas_pinn.py`).
   - Pastikan tidak ada kebocoran data uji (`t >= 24000 s` hanya untuk evaluasi akhir).
   - Gunakan `SEED = 2026` (dan `[2026, 2027, 2028]` pada Bagian 3).

---

## 5. Checklist Anti-Penalti (Rubrik Bab 8 & 10)

- [ ] Semua algoritma Materi 1–3 ditulis sendiri (atau `enose_sps`) dan dibandingkan dengan SciPy (galat maksimum dilaporkan).
- [ ] Label data uji (`[24000, akhir]`) **tidak pernah** dipakai untuk training, pemilihan $\lambda$, maupun *early stopping* (gunakan 20% terakhir rentang latih `[19440, 24000)` sebagai validasi).
- [ ] Semua JSON (`part1_metrics.json` .. `part4_results.json`) lolos `pytest tests/test_json_schemas.py`.
- [ ] `python scripts/reproduce_all.py` berjalan mulus tanpa error (hindari penalti **−20**).
- [ ] Laporan PDF format IEEE 2 kolom **≤ 12 halaman** di luar lampiran (hindari penalti **−5/halaman**).
- [ ] Sitasi wajib ketiga dataset UCI + artikel aslinya tercantum di Daftar Pustaka.
- [ ] Paragraf **deklarasi penggunaan alat bantu AI** tercantum di laporan (alat apa dan untuk apa).
