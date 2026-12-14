# Laporan EAS (Format IEEE Dua Kolom)

- **Batas halaman:** Maksimal **12 halaman** (di luar lampiran). Kelebihan halaman dikenai penalti **−5/halaman**.
- **Struktur wajib (Bab 7):**
  1. Pendahuluan
  2. Data dan Prapemrosesan
  3. Model Fisika
  4. Metode PINN
  5. Hasil
  6. Diskusi (termasuk keterbatasan)
  7. Kesimpulan
  8. Daftar Pustaka (wajib mencantumkan sitasi ketiga dataset UCI + referensi [1]–[8])
  - *Tambahan wajib (Bab 10):* Satu paragraf **deklarasi pemakaian alat bantu AI** (alat apa dan untuk apa).

## Checklist Figur Wajib (Bab 7)
- [ ] PSD 100 Hz (minimal 3 kanal UCI 322, garis interferensi ~40 Hz, batas Nyquist 1 Hz)
- [ ] Respons magnitudo filter anti-aliasing (tahap 100→10 Hz & 10→1 Hz)
- [ ] Contoh respons tangga dan kecocokan model orde satu dengan tunda (Bagian 1.5)
- [ ] Spektrum UCI 308 ($f_b \approx 0.075$ Hz & harmoniknya)
- [ ] Simulasi vs terukur potongan uji 1000 s (Bagian 2)
- [ ] Heatmap RMSE terhadap (fraksi label, $\lambda$) (Bagian 3)
- [ ] Estimasi vs konsentrasi sebenarnya potongan 1200 s (Bagian 3)
- [ ] Kurva $u(t)$ dan kecocokan sensor $\hat{y}_i$ (Bagian 4)
- [ ] Validasi frekuensi: $|Y_i(f_b)| / (K_i |U(f_b)|)$ vs $1/\sqrt{1+(2\pi f_b \tau_i)^2}$ (Bagian 4)

## Checklist Tabel Wajib (Bab 7)
- [ ] Median $\tau^+$, $\tau^-$, dan tunda per sensor (Bagian 1.5)
- [ ] $R^2$ latih/uji per sensor dan hasil ablasi: simetris vs asimetris, dengan vs tanpa chamber, 2 nilai $W$ (Bagian 2)
- [ ] Grid fraksi label $\times \lambda$ (rerata ± std 3 seed) dan 2 baseline (Bagian 3)
- [ ] Stabilitas $\tau_i$ antar-sampel & koefisien variasi (Bagian 4)
