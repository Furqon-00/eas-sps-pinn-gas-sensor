# Pengolahan Dataset & Pipeline PINN — EAS Sistem Pengolahan Sinyal (SPS)

Proyek lengkap pengolahan 3 dataset larik sensor gas publik UCI (UCI 322, UCI 308, UCI 270) beserta implementasi *Physics-Informed Neural Network* (PINN) menggunakan PyTorch dan algoritma DSP mandiri (`src/dsp/`).

---

## Unduh Aplikasi Desktop Standalone (`.exe` Windows)

Aplikasi GUI **EAS SPS — PINN Signal Lab** versi standalone Windows (`EASPinnLab-Windows-x64.zip`) tersedia di halaman **GitHub Releases** tanpa perlu menginstal Python atau `.venv`:

- **Unduh Release `v1.0.0`:** https://github.com/Furqon-00/eas-sps-pinn-gas-sensor/releases/tag/v1.0.0
- Ekstrak `EASPinnLab-Windows-x64.zip` lalu klik ganda `EASPinnLab\EASPinnLab.exe`.
- Di dalam bundel sudah tertanam antarmuka `qml/`, seluruh hasil `results/`, `data/cache/`, dan `data/processed/uci308_clean_5hz.npz`.
- *Catatan distribusi:* Bundel `.exe` dipublikasikan melalui **GitHub Releases** (bukan commit Git biasa) karena pustaka runtime `torch_cpu.dll` (~295 MB) dan `Qt6WebEngineCore.dll` (~195 MB) melebihi batas keras 100 MB per berkas pada GitHub Git.

---

## 1. Struktur Proyek & Dataset Terolah

```text
eas-sps-pinn-gas-sensor/
├── eas_data.py                  # Loader, verifikasi kualitas, interpolasi 100 Hz, & cache 1 Hz/5 Hz/clean
├── eas_physics.py               # Model chamber (Pers. 2), MOXArray (Pers. 3 & 5), EMA, DriftDecoder
├── eas_pinn.py                  # CLI runner (--part 2 | 3 | 4 | bonus)
├── gui/app.py                   # Backend PySide6 + QML (`PinnBackend`) untuk dashboard 5-tab
├── qml/                         # Main.qml, Plot.qml (antarmuka Qt Quick 5-tab)
├── run_dashboard.bat            # Peluncur cepat GUI Windows (tanpa perlu aktifkan .venv manual)
├── run_dashboard.ps1            # Peluncur PowerShell GUI
├── EASPinnLab.spec              # Spesifikasi PyInstaller untuk build standalone .exe
├── build_dashboard.ps1          # Skrip build PyInstaller -> dist/EASPinnLab/EASPinnLab.exe
├── requirements.txt             # Dependensi Python (>=3.10, PyTorch >=2.2, PySide6)
├── pyproject.toml               # Konfigurasi pytest
│
├── data/
│   ├── uci322/                  # [Dikecualikan di Git: >600 MB/berkas, >100 MB limit GitHub; unduh UCI doi:10.24432/C5WP4C untuk reproduksi Part 1 mentah]
│   ├── uci308/                  # [Termasuk di Git] Raw 25 Hz: rawdata.csv.gz, features.csv
│   ├── uci270/                  # [Termasuk di Git] Raw libsvm: batch1.dat .. batch10.dat
│   ├── cache/                   # [Termasuk di Git] Cache biner 1 Hz terdesimasi anti-aliasing (.npz)
│   │   ├── uci322_ethylene_CO_1hz.npz
│   │   └── uci322_ethylene_methane_1hz.npz
│   └── processed/               # [Termasuk di Git] Dataset bersih & rapi siap pakai (.csv & .npz)
│       ├── uci322_ethylene_CO_1hz_clean.csv
│       ├── uci322_ethylene_CO_channel_quality.csv
│       ├── uci322_ethylene_methane_1hz_clean.csv
│       ├── uci322_ethylene_methane_channel_quality.csv
│       ├── uci308_clean_5hz.npz
│       ├── uci308_metadata.csv
│       ├── uci270_clean.npz
│       └── uci270_summary.csv
│
├── src/
│   ├── config.py                # Konstanta bersama, SEED=2026, & batas split anti-leakage
│   ├── dsp/                     # Algoritma DSP mandiri (Materi 1–3)
│   │   ├── convolution.py       #   Savitzky-Golay, beda hingga, korelasi silang, estimasi tunda
│   │   ├── spectral.py          #   Jendela, DFT/FFT radix-2, PSD Welch, harmonik f_b
│   │   └── filters.py           #   FIR Blackman, desimasi 2 tahap, Butterworth, filtfilt, median
│   ├── parts/                   # Logika Bagian 1–4 & Bonus
│   └── viz/plots.py             # Helper visualisasi 300 DPI
│
├── scripts/                     # Satu perintah per bagian + reproduce_all.py
├── results/
│   ├── part1_metrics.json
│   ├── part2_metrics.json
│   ├── part2_mox_model.pt
│   ├── part3_results.json
│   ├── part4_results.json
│   ├── part4_tau_min_ablation.json
│   ├── bonus_metrics.json
│   ├── figures/                 # 13 figur PNG beresolusi tinggi (300 DPI)
│   └── tables/                  # 5 tabel CSV siap pakai untuk laporan
└── tests/                       # Pengujian otomatis (DSP vs SciPy, GUI backend, skema JSON, anti-leakage)
```

---

## 2. Menjalankan Dashboard Desktop GUI (PySide6 + QML)

Tersedia antarmuka desktop interaktif 5-tab (pola yang sama dengan `sps-enose`):

```powershell
# Opsi A: Jalankan aplikasi desktop standalone .exe (tanpa perlu Python/.venv)
.\dist\EASPinnLab\EASPinnLab.exe

# Opsi B: Klik ganda atau jalankan peluncur cepat Windows
.\run_dashboard.bat

# Opsi C: Jalankan langsung dari .venv (opsional --tab 0..4)
.venv\Scripts\python.exe gui\app.py --tab 0

# Opsi D: Rebuild executable standalone kapan saja
.venv\Scripts\pyinstaller.exe --noconfirm --clean EASPinnLab.spec
```

---

## 3. Perintah Reproduksi Pipeline (CLI Headless)

Aktifkan atau panggil langsung Python dari `.venv`:

```powershell
# Verifikasi pembacaan & kualitas ketiga dataset (Tabel 1)
.venv\Scripts\python.exe eas_data.py

# Bagian 1: Prapemrosesan, PSD Welch, desimasi 100->10->1 Hz, SavGol, respons tangga, UCI 308
.venv\Scripts\python.exe scripts\run_part1.py

# Bagian 2 (P1): Identifikasi sistem (multiple shooting) & 3 studi ablasi
.venv\Scripts\python.exe -u scripts\run_part2.py

# Bagian 3 (P2): Masalah balik (grid 3 fraksi x 5 lambda x 3 seed + baseline physics_only)
.venv\Scripts\python.exe -u scripts\run_part3.py

# Bagian 4 (P3): PINN waktu-kontinu dengan torch.autograd.grad (3 kelas UCI 308 + validasi frekuensi)
.venv\Scripts\python.exe -u scripts\run_part4.py

# Bagian Bonus: Drift 36 bulan UCI 270
.venv\Scripts\python.exe -u scripts\run_bonus.py

# Menjalankan seluruh rangkaian secara berurutan (+ --include-bonus)
.venv\Scripts\python.exe scripts\reproduce_all.py --include-bonus

# Verifikasi otomatis (DSP vs SciPy, skema JSON Lampiran A, & anti-kebocoran uji)
.venv\Scripts\python.exe -m pytest tests\ -v
```

---

## 4. Ringkasan Hasil Terverifikasi

- **Verifikasi Dataset & Kualitas (`eas_data.py` & Bagian 1)**:
  - **UCI 322 (`ethylene_CO`)**: `4.208.261` baris (`42.087,55 s`), `122.672` duplikat (`dt = 0`), `122.684` interval terlewat (`dt = 0,02 s`), kanal 2 rusak (`19,83 % <= 0`, maks `28.116,51`), interferensi ~`40 Hz` (`SNR = 3,0–12,5 dB`), diredam `-174,1 dB` oleh FIR tahap 1 (`<= -74,9 dB` di atas Nyquist baru).
  - **UCI 322 (`ethylene_methane`)**: `4.178.504` baris (`41.790,19 s`), `104.950` duplikat, `104.928` terlewat, tidak ada kanal rusak pasca-pemanasan.
  - **UCI 308**: `58 x 16 x 7500` @ `25 Hz`, `f_b = 0,0748 Hz` (+ harmonik `0,1480 Hz`, `0,2228 Hz`), rekonstruksi 13 siklus `Alf` (`r = 0,9835`) & `Ahf` (`r = 0,9372`).
  - **UCI 270**: `13.910 x 128` (10 batch), pemetaan kelas Vergara dkk. [5] terverifikasi.
- **Verifikasi DSP Mandiri vs `scipy.signal`**:
  - PSD Welch galat relatif maks `1,48e-12`; koefisien FIR `6,94e-18`; Savitzky-Golay `W=21` `1,78e-15` (menurunkan daya derau `> 0,1 Hz` hingga `1113x`); Butterworth + `filtfilt` `1,79e-8`.
- **Bagian 2 (P1 Identifikasi Sistem)**:
  - Model penuh: `mean R^2_train = 0,8650`, `mean R^2_test = 0,6019` (11 dari 15 sensor valid mencapai `R^2_test = 0,75–0,94`; penurunan di `ch9, ch10, ch13, ch14` disebabkan oleh drift baseline nol-gas `+0,46` s/d `-0,15` $\ln G$).
  - Ablasi `R^2_test`: simetris `0,5759`, tanpa chamber `0,5722`, `W=100 s` `0,5418`.
- **Bagian 3 (P2 Masalah Balik)**:
  - Label penuh (`1.0_0.0`): `RMSE CO = 46,3 +- 2,3 ppm (R^2 = 0,904)`, `C2H4 = 1,07 +- 0,02 ppm (R^2 = 0,962)`.
  - Label sedikit (`0.03`): data-saja (`lam=0`) turun ke `CO = 146,8 +- 24,0 ppm (R^2 = 0,012)`, sedangkan PINN (`lam=0,001`) memperbaiki ke `120,2 +- 26,5 ppm (R^2 = 0,323)` dan `C2H4 = 3,21 ppm (R^2 = 0,654)`.
- **Bagian 4 (P3 PINN Autograd UCI 308)**:
  - Ketiga kelas (`eth-1`, `ace-1`, `ace-0.3-eth-0.1`) mencapai `mean R^2 >= 0,9992`, `f_b = 0,0769–0,0781 Hz`, korelasi validasi domain frekuensi `r = 0,612–0,714`, dan median koefisien variasi $\tau_i$ antar-sampel `CV = 0,049` (`4,9%`).
- **Bagian Bonus (UCI 270)**:
  - $\alpha = 0,001$ ($\tau = 9,995\text{ s}$) paling mendekati $\Delta R$ tunak ($r = 0,969$); decoder fisika drift menurunkan galat uji relatif pada 5 dari 6 gas (mis. aseton `0,875 -> 0,496`, toluena `0,874 -> 0,582`).
