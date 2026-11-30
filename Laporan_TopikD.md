# Laporan Tugas Akhir — Topik D: Penjadwalan Baterai Microgrid dengan RNN

**Mata kuliah:** Kecerdasan Buatan · **Program Studi Teknik Elektro**
**Kelompok:** [Nama 1 / NIM 1] · [Nama 2 / NIM 2]

## 1. Pendahuluan

Microgrid pada tugas ini terdiri atas PV, beban, dan baterai, serta terhubung ke jaringan
dengan tarif *time-of-use* (TOU): 0,08 $/kWh pada malam hari, 0,15 $/kWh siang, dan
0,32 $/kWh pada jendela puncak sore yang bergeser antara jam 16-19. Operator harus
menentukan daya baterai untuk 24 jam ke depan agar biaya harian minimum tanpa melanggar
batas daya 3 kW dan batas keadaan muatan (SoC) 0,1-0,9 dengan SoC akhir minimal 0,5.

Masalah ini adalah program linier (LP) 24 langkah dengan empat variabel per jam, sehingga
solusi optimumnya dapat dihitung dan diverifikasi. Karena itu pendekatan yang dipakai
adalah *learning-to-optimize*: LP dipakai sebagai *oracle* pembuat label, lalu RNN dua
arah dilatih memetakan (tarif, beban, PV) ke jadwal baterai. Pertanyaannya bukan sekadar
"bisakah RNN memprediksi", melainkan seberapa dekat hasilnya ke optimum dan bagaimana
menjamin keluarannya **layak** dijalankan. Model neural dipilih karena solusi LP harus
dihitung ulang untuk setiap skenario; bila pola pemetaan dapat dipelajari, inferensi
menjadi satu *forward pass* yang jauh lebih murah.

Pembagian peran: **[Nama 1 / NIM 1]** sebagai *executor/coder* (implementasi isian,
eksekusi notebook, penyusunan tabel eksperimen); **[Nama 2 / NIM 2]** sebagai
*analyst/writer* (tafsir EDA, analisis ablasi dan error, penulisan laporan dan slide).

## 2. Metodologi Eksekusi

Alur kerja mengikuti empat tahap: (1) membangkitkan skenario sintetis dari model fisika,
(2) menyelesaikan LP per skenario sebagai label, (3) melatih BiGRU *sequence-to-sequence*
dengan loss imitasi + penalti kendala, (4) menambahkan lapisan perbaikan kelayakan dan
membandingkan biaya terhadap LP dan heuristik.

**Data.** Beban dibangkitkan sebagai profil dua puncak (jam 8 dan 19) dikali skala acak
dan derau lognormal; PV sebagai kurva langit cerah `max(0, sin(pi(jam-6)/12))^1,3` dikali
puncak 1,5-3,5 kW dan faktor awan 0,4-1,0; tarif TOU dengan jendela puncak bergeser
selebar 3-5 jam. Himpunan: 3.500 latih (seed 11), 400 validasi (seed 12), dan 500 uji
(seed 13). Seed berbeda menjamin tidak ada skenario yang muncul di dua split, sehingga
tidak ada kebocoran label; pemilihan model memakai validasi, bukan data uji.

| Parameter | Nilai |
|---|---|
| Kapasitas energi $E$ / daya maks | 10 kWh / 3 kW |
| Efisiensi charge & discharge | 0,95 |
| Batas SoC / SoC awal / SoC akhir | 0,1-0,9 / 0,5 / ≥ 0,5 |
| Biaya degradasi / rasio harga ekspor | 0,01 $/kWh / 0,4 |

**Model.** Masukan tiap jam: tarif, beban, PV, beban-neto, sin dan cos jam (6 fitur).
Keluaran: daya baterai ternormalisasi dalam [-1,1] dikali 3 kW, positif berarti
*discharge*. Jaringan: 2 lapisan GRU dua arah, 64 unit tersembunyi, kepala linear + tanh.
Loss = MSE terhadap jadwal LP + λ × penalti pelanggaran SoC yang dihitung diferensiabel
dengan *cumsum*; λ bawaan 1. Pelatihan: Adam (lr 3·10⁻³), *cosine annealing*, 20 epoch,
batch 64, model terbaik menurut validasi.

**Lapisan perbaikan kelayakan.** Jadwal apa pun diproses jam demi jam. SoC minimum yang
diperlukan dihitung mundur dari jam terakhir (`req[t] = max(0,1; req[t+1] - 0,285)`),
lalu daya tiap jam dipotong agar SoC tidak melewati batas dan target akhir 0,5 tetap
tercapai. Lapisan ini menjamin kelayakan tanpa melihat biaya.

**Ablasi.** Enam varian × 2 seed: BiGRU utama, GRU searah, BiLSTM, λ=0, λ=5, dan data
latih 500 (jumlah langkah gradien dijaga setara). Ditambah variasi pilihan kelompok:
`epochs=40` dan `epochs=40, bs=32` (1 seed).

| Parameter | Nilai awal | Nilai uji | Efek (savings capture) |
|---|---|---|---|
| Arah RNN | dua arah 84,93 ± 0,57% | searah | turun ke 67,80 ± 0,57% |
| Jenis sel | GRU 84,93 ± 0,57% | LSTM | 86,54 ± 0,68% (di dalam derau) |
| Bobot penalti λ | 1 → 84,93% | 0 | 91,01 ± 0,12%, tetapi 94,0% melanggar |
| Bobot penalti λ | 1 → 84,93% | 5 | 73,25 ± 0,92%, melanggar turun ke 2,5% |
| Data latih | 3.500 → 84,93% | 500 | 85,31 ± 0,61% (setara) |
| Epoch | 20 → 84,93% | 40 | 89,13 ± 0,04% |
| Batch | 64 | 32 (dengan 40 epoch) | 86,12 ± 0,36% |

## 3. Hasil dan Interpretasi

**Biaya.** Tanpa baterai 4,496 $/hari; LP optimum 2,934 $/hari, sehingga penghematan
maksimum yang dapat direbut adalah 1,561 $/hari (34,7%). Semua metode dinilai dengan
fungsi biaya yang sama, bukan dengan MSE.

| Metode | Biaya ($/hari) | Gap vs LP | Savings capture | Melanggar |
|---|---|---|---|---|
| Tanpa baterai | 4,50 | 53,21% | 0,00% | 0% |
| Heuristik mentah | 3,28 | 11,84% | 77,75% | **100,0%** |
| Heuristik + perbaikan | 3,60 | 22,63% | 57,47% | 0% |
| LP (optimum) | 2,93 | 0,00% | 100,00% | 0% |
| BiGRU mentah | 3,18 | 8,30% | 84,41% | **29,8%** |
| BiGRU + perbaikan | 3,18 | 8,32% | 84,36% | 0% |

Dua hal penting. Pertama, heuristik mentah tampak paling murah di antara aturan sederhana
(3,28 $/hari) tetapi **seluruh** skenarionya melanggar kendala karena mengosongkan baterai
tanpa peduli SoC; setelah diperbaiki biayanya naik ke 3,60 $/hari. Jadi kelayakan
berharga 0,32 $/hari (9,8%), dan angka inilah pembanding yang adil untuk model. Kedua,
BiGRU + perbaikan (3,18 $/hari) mengalahkan heuristik + perbaikan sebesar 0,42 $/hari dan
menangkap 84,36% dari penghematan yang tersedia, menyisakan gap 8,32% terhadap optimum.

**EDA dan pertanyaan D.1.** LP mengisi baterai pada jam 23, 22 (blok tarif malam
0,08 $/kWh) dan jam 12-13 (puncak PV), lalu mengosongkannya pada jam 19, 20, 18, dan 7,
yaitu jendela puncak 0,32 $/kWh yang bergeser 16-19; jam 7 muncul karena puncak beban
pagi sekitar jam 8 dan baterai masih menyimpan sisa energi malam. Keputusan pada satu jam
bergantung pada jam setelahnya karena (i) harga masa depan menentukan nilai energi yang
disimpan dan (ii) kendala SoC akhir ≥ 0,5 melarang pengosongan total. Pada grafik
skenario indeks 3, baterai menahan pengosongan sampai jendela mahal muncul meskipun
secara lokal mengosongkan lebih awal tampak menguntungkan. Implikasinya, RNN searah tidak
cukup; RNN dua arah sudah memuat informasi jendela puncak di depan. Ablasi membuktikannya:
84,93% versus 67,80%.

**Ablasi dan pertanyaan D.2.** Arah RNN adalah faktor terbesar: selisih 17,1 poin persen,
sekitar 30 kali simpangan baku antar-seed (0,57), jadi bukan derau. Penalti kendala dan
lapisan perbaikan bekerja di tingkat berbeda dan tidak saling menggantikan. Penalti
bersifat lunak: dengan λ=5 pelanggaran mentah turun ke 2,5% tetapi tidak nol dan capture
turun ke 73,25%; dengan λ=0 capture tertinggi 91,01% tetapi 94,0% jadwal melanggar.
Perbaikan bersifat keras: menjamin 100% layak, termasuk untuk masukan acak ekstrem, tetapi
buta biaya karena hanya memotong daya. Kombinasi keduanya yang dipakai. Jumlah data tidak
sensitif (500 skenario 85,31% versus 3.500 skenario 84,93%); karena satu label LP hanya
2,2 ms sedangkan satu pelatihan 49 detik, menambah data hanya berguna bila keragamannya
bertambah.

**Analisis error dan pertanyaan D.3.** Selisih biaya hampir datar: 0,241/0,247/0,257/0,231
$/hari pada kuartil spread tarif dan 0,248/0,265/0,251/0,214 $/hari pada kuartil rasio PV.
Rentang 0,026 $/hari hanya 0,9% dari biaya LP dan lebih kecil daripada simpangan antar-seed,
jadi tidak ada rezim yang sistematis lebih sulit. Yang menonjol adalah sumbu waktu:
simpangan 0,79-0,80 kW pada jam 22-23 dan 0,60-0,70 kW pada jam 0-6, tetapi hanya
0,14-0,21 kW pada jam 9-15. Sebabnya fisika tarif: jam malam bertarif seragam 0,08 $/kWh
membuat banyak jadwal bernilai hampir sama sehingga solusi LP sendiri tidak unik; model
memilih pembagian lain yang equally murah. Sebaliknya siang hari, ketika PV dan tarif
menengah bersama menentukan apakah baterai mengisi atau menahan, keputusan hampir tunggal.
Perbaikan mengubah jadwal pada 14,2% skenario tetapi biaya praktis tidak berubah (8,30%
menjadi 8,32%, sekitar 0,0006 $/hari), sehingga keluaran mentah RNN sudah dekat secara
ekonomi namun tetap tidak layak dieksekusi karena 29,8% melanggar SoC.

Klaim "RNN lebih cepat dari solver" hanya terbukti secara sempit: LP 3,03 ms per skenario
satu per satu versus RNN + perbaikan 0,175 ms per skenario pada batch 500 (17,3×). Namun
LP dipanggil 200 kali terpisah sedangkan RNN sekali dalam batch, sehingga sebagian
keunggulan berasal dari vektorisasi. Dengan biaya awal 49 detik pelatihan + 10 detik
pembuatan label, titik impas sekitar 2·10⁴ skenario. Untuk 500 skenario per hari, solver
masih pilihan rasional; learning-to-optimize baru layak ketika keputusan diulang puluhan
ribu kali (Monte Carlo, horizon panjang, banyak unit) dan waktu LP tumbuh lebih cepat
daripada satu forward pass.

**Analisis kritis dan batasan.** Pertama, prakiraan masukan dianggap sempurna; pada sistem
nyata PV dan beban hanya tersedia sebagai prakiraan bergalat, dan galat PV justru menjadi
sumber kesalahan utama. Kedua, penuaan baterai dimodelkan linear 0,01 $/kWh *throughput*,
padahal degradasi bergantung pada kedalaman siklus, suhu, dan arus serta memiliki efek
lutut. Akibatnya hasil cenderung terlalu optimis: jadwal agresif tidak dihukum
sebagaimana mestinya. Ketiga, dari sisi latensi, lapisan perbaikan berjalan jam demi jam
dalam Python dan pada 500 skenario membutuhkan 0,175 ms per skenario, tetapi pada
pengendali tertanam perlu dijamin bebas loop tak berujung. Keempat, dari sisi keamanan,
keluaran mentah RNN tidak boleh langsung dieksekusi karena 29,8% melanggar batas SoC;
lapisan perbaikan wajib berada di jalur eksekusi, bukan di luar. Kelima, dari sisi etika
dan keandalan, ketergantungan pada satu model black-box untuk keputusan operasional perlu
disertai batas kewenangan operator, pencatatan keputusan, dan mekanisme *fallback* ke
solver LP bila masukan berada di luar distribusi latih (misalnya tarif atau PV ekstrem).

## 4. Kesimpulan

RNN dua arah dapat memetakan (tarif, beban, PV) ke jadwal baterai yang mendekati optimum
LP: BiGRU + perbaikan menghasilkan 3,18 $/hari versus 2,934 $/hari, yaitu gap 8,32% dan
savings capture 84,36%, jauh di atas heuristik + perbaikan (57,47%). Kelayakan tidak
pernah diperoleh dari keluaran mentah (29,8% melanggar); ia dijamin oleh lapisan perbaikan
yang menambah biaya hampir nol (0,02 poin persen gap). Arah dua arah adalah keputusan
arsitektur yang paling berpengaruh, sedangkan penalti kendala lebih berfungsi sebagai
pengatur trade-off antara akurasi dan pelanggaran daripada sebagai penjamin.

Rekomendasi implementasi nyata: (1) pakai RNN + lapisan perbaikan sebagai *warm start*
atau penyaring, dengan solver LP sebagai verifikator pada kasus berisiko; (2) latih ulang
dengan prakiraan bergalat dan model degradasi non-linear sebelum klaim penghematan
dipakai dalam perencanaan; (3) batasi penerapan pada horizon dan skala masalah yang
memang menguntungkan, karena pada 24 jam dan 500 skenario per hari solver masih lebih
sederhana dan lebih akurat.

## 5. Lampiran

- Notebook terjalankan: `TopikD_Penjadwalan_Baterai_RNN.ipynb` (seluruh `periksa` Bagian D
  LULUS, rekap 16/16 poin, skor 10,0/10, waktu 22,3 menit).
- Walkthrough sel demi sel: `DOCX_Notebook_Terjalankan_TopikD.docx`.
- Berkas keluaran: `outputs/metrik.json`, `outputs/fig_01.png` (EDA), `outputs/fig_02.png`
  (analisis error), `outputs/tabel_ablasi.csv`, `outputs/requirements-lock.txt`,
  `logs/run.log`.
- Bagian A, B, dan C tidak dieksekusi karena kelompok memilih Topik D; selnya tetap ada di
  notebook dengan tag `skip`. Karena itu `rekap_skor()` menampilkan satu baris (D) dengan
  total 10,0/10, bukan 40/40.
- Sel Persiapan ditranskripsi ulang dari `Tugas_EE_AI_Mahasiswa.pdf` (baris 26-50) karena
  berkas `.ipynb` asli tidak disertakan; tanda tangan fungsi, isi `SKOR`, normalisasi 10
  poin, dan format cetak `[LULUS]/[GAGAL]` dipertahankan.
