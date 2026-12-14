# Panduan Dataset UCI

Dataset mentah **TIDAK BOLEH di-commit ke GitHub** (total ukuran > 600 MB). Setiap anggota mengunduh secara lokal dan menempatkannya dengan struktur berikut:

```text
$EAS_DATA/
├── uci322/   # Gas Sensor Array Under Dynamic Gas Mixtures (doi:10.24432/C5WP4C)
├── uci308/   # Gas Sensor Array Exposed to Turbulent Gas Mixtures / Flow Modulation (doi:10.24432/C5BG7G)
├── uci270/   # Gas Sensor Array Drift at Different Concentrations (doi:10.24432/C5MK6M)
└── cache/    # Dibuat otomatis oleh Bagian 1.3 (cache 1 Hz via eas_data.cache_322)
```

## Pengaturan Variabel Lingkungan

Bisa diarahkan langsung ke folder `data/` di dalam repo ini (sudah di-ignore di `.gitignore`) atau ke folder lain di disk Anda:

**Windows PowerShell:**
```powershell
$env:EAS_DATA = "D:\coolyeah\sem 3\sps\EAS SPS\data"
```

**Linux / macOS:**
```bash
export EAS_DATA="/path/ke/data"
```

## Verifikasi Awal (Wajib Dilaporkan di Bagian 1)

Jalankan `python eas_data.py` dan cocokkan angka ukuran berkas dengan **Tabel 1** pada outline:
- **UCI 322:** 4.208.261 baris (etilena–CO) & 4.178.504 baris (etilena–CH4), 100 Hz. Catatan: cek kanal 2 rusak, pemanasan awal `t < 1200 s`, dan jitter timestamp (`dt = 0` & `0.02 s`).
- **UCI 308:** `rawdata.csv.gz` (58 pengukuran × 16 sensor × 7500 titik, 25 Hz) & `features.csv`.
- **UCI 270:** 10 berkas `batchK.dat` (format libsvm), 13.910 sampel × 128 fitur. Cek pemetaan kode kelas 1–6 (etanol, etilena, amonia, asetaldehida, aseton, toluena) terhadap artikel Vergara dkk. [5].
