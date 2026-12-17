# Panduan Dataset UCI

Dataset hasil olahan dan dataset berukuran di bawah batas 100 MB GitHub **disertakan langsung di repositori ini** sehingga Bagian 2–4, Bonus, dashboard GUI PySide6/QML, dan `pytest` dapat langsung dijalankan setelah `git clone`:

```text
data/
├── cache/       # (~19 MB) Cache biner 1 Hz terdesimasi anti-aliasing (uci322_ethylene_{CO,methane}_1hz.npz) — ADA di repo
├── processed/   # (~36 MB) Dataset bersih siap pakai (.csv & .npz) — ADA di repo
├── uci308/      # (~4.7 MB) Raw 25 Hz (rawdata.csv.gz, features.csv) — ADA di repo
├── uci270/      # (~22.6 MB) Raw libsvm (batch1.dat .. batch10.dat) — ADA di repo
└── uci322/      # (~1.22 GB) Raw 100 Hz (ethylene_CO.txt 613 MB, ethylene_methane.txt 609 MB) — TIDAK di-push ke Git
```

> **Catatan Batas Ukuran GitHub (100 MB/berkas):**
> `data/uci322/ethylene_CO.txt` (~613 MB) dan `data/uci322/ethylene_methane.txt` (~609 MB) dikecualikan dari Git karena melebihi batas keras 100 MB per berkas di GitHub. Jika ingin mereproduksi Bagian 1 dari teks mentah 100 Hz, unduh arsip UCI 322 (`doi:10.24432/C5WP4C`) dan letakkan kedua file `.txt` tersebut di `$EAS_DATA/uci322/`.

## Pengaturan Variabel Lingkungan (Opsional)

Secara default, skrip dan GUI membaca langsung dari folder `data/` di root repositori ini. Jika ingin mengarahkannya ke folder data eksternal:

**Windows PowerShell:**
```powershell
$env:EAS_DATA = "D:\coolyeah\sem 3\sps\EAS SPS\data"
```

**Linux / macOS:**
```bash
export EAS_DATA="/path/ke/data"
```

## Verifikasi Awal (Wajib Dilaporkan di Bagian 1)

Jalankan `python eas_data.py` (membutuhkan `uci322/*.txt` jika ingin memindai mentah 100 Hz) dan cocokkan angka ukuran berkas dengan **Tabel 1**:
- **UCI 322:** 4.208.261 baris (etilena–CO) & 4.178.504 baris (etilena–CH4), 100 Hz. Catatan: cek kanal 2 rusak, pemanasan awal `t < 1200 s`, dan jitter timestamp (`dt = 0` & `0.02 s`).
- **UCI 308:** `rawdata.csv.gz` (58 pengukuran × 16 sensor × 7500 titik, 25 Hz) & `features.csv`.
- **UCI 270:** 10 berkas `batchK.dat` (format libsvm), 13.910 sampel × 128 fitur. Cek pemetaan kode kelas 1–6 (etanol, etilena, amonia, asetaldehida, aseton, toluena) terhadap artikel Vergara dkk. [5].
