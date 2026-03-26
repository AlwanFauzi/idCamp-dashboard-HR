# Proyek Akhir: Menyelesaikan Permasalahan Attrition Karyawan Jaya Jaya Maju

## Struktur Proyek

```text
idCamp-dashboard-HR/
├── dashboard/
│   ├── alwanfauzi-dashboard1.png
│   └── alwanfauzi-dashboard2.png
├── data/
│   ├── raw/
│   │   └── employee_data.csv
│   └── processed/
│       ├── current_employee_risk.csv
│       ├── employee_attrition_dashboard.csv
│       ├── employee_attrition_labeled.csv
│       ├── feature_importance_permutation.csv
│       └── model_metrics.csv
├── metabase-data/
│   └── metabase.db/
│       ├── metabase.db.mv.db
│       └── metabase.db.trace.db
├── model/
│   └── attrition_model.joblib
├── src/
│   └── rebuild_outputs.py
├── metabase.db.mv.db
├── notebook.ipynb
├── prediction.py
├── README.md
└── requirements.txt
```

Keterangan:
- `metabase.db.mv.db` di root proyek adalah file instance Metabase yang digunakan untuk submission.
- Folder `metabase-data/` merupakan folder kerja saat proses pembuatan dashboard dengan Docker. Untuk keperluan verifikasi dashboard, reviewer cukup menggunakan file `metabase.db.mv.db` di root proyek.

## Business Understanding

### Latar Belakang Bisnis

Jaya Jaya Maju merupakan perusahaan besar dengan jumlah karyawan yang banyak dan dinamika organisasi yang kompleks. Dalam kondisi seperti ini, attrition karyawan bukan sekadar persoalan keluar-masuk pegawai, tetapi dapat berdampak langsung pada biaya rekrutmen, waktu onboarding, kesinambungan pengetahuan kerja, kestabilan tim, serta performa operasional.

Jika perusahaan tidak memahami pola attrition secara lebih detail, tim HR akan cenderung bekerja secara reaktif. Intervensi dilakukan setelah karyawan keluar, bukan sebelum risiko itu muncul. Karena itu, perusahaan membutuhkan analisis berbasis data untuk mengenali faktor yang berkaitan dengan attrition, menemukan kelompok karyawan yang lebih rentan, dan menyiapkan dasar pengambilan keputusan yang lebih terarah.

### Permasalahan Bisnis

Permasalahan bisnis yang ingin dijawab dalam proyek ini adalah:

1. Faktor apa saja yang paling berkaitan dengan attrition karyawan di perusahaan.
2. Kelompok karyawan seperti apa yang menunjukkan kecenderungan attrition lebih tinggi.
3. Bagaimana perusahaan dapat memanfaatkan data historis karyawan untuk membantu prioritas intervensi retensi.
4. Bagaimana model prediksi sederhana dapat dipakai sebagai sistem peringatan dini untuk membantu HR mengenali karyawan aktif yang berisiko lebih tinggi.

### Cakupan Proyek

Cakupan proyek ini meliputi:

1. Memahami struktur, kualitas, dan karakteristik data karyawan.
2. Melakukan exploratory data analysis (EDA) univariat dan multivariat pada fitur numerik maupun kategorikal.
3. Menyiapkan data untuk pemodelan klasifikasi attrition.
4. Melatih model baseline untuk memprediksi risiko attrition.
5. Mengevaluasi performa model dan mengidentifikasi fitur yang paling berpengaruh.
6. Menyusun dataset olahan yang dapat dipakai untuk analisis lanjutan dan pembangunan dashboard.
7. Membangun dashboard Metabase untuk analisis historis attrition dan monitoring risiko karyawan aktif.

## Sumber Data

Dataset yang digunakan pada proyek ini berasal dari repositori Dicoding berikut:

- https://github.com/dicodingacademy/dicoding_dataset/tree/main/employee

File yang digunakan dalam proyek ini tersimpan pada:

- `data/raw/employee_data.csv`

## Persiapan Proyek

### 1. Ekstrak proyek

Jika proyek masih berbentuk file ZIP, ekstrak terlebih dahulu lalu masuk ke folder proyek:

```bash
cd idCamp-dashboard-HR
```

### 2. Buat virtual environment

**Windows**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Instal dependensi

```bash
pip install -r requirements.txt
```

### 4. Jalankan notebook analisis

```bash
jupyter notebook
```

Lalu buka file `notebook.ipynb` dan jalankan seluruh sel dari atas ke bawah.

### 5. Bangun ulang output proyek

Perintah berikut akan menjalankan ulang pipeline preprocessing, pelatihan model baseline, evaluasi, dan pembentukan file output pada folder `data/processed/` serta model pada folder `model/`.

```bash
python src/rebuild_outputs.py
```

### 6. Menjalankan prediksi untuk data baru

Contoh penggunaan script prediksi:

```bash
python prediction.py --input data/raw/employee_data.csv --output data/processed/prediction_output.csv
```

## Ringkasan Analisis

Analisis menunjukkan bahwa attrition tidak muncul secara acak. Beberapa pola yang konsisten terlihat pada karyawan dengan lembur lebih sering, masa kerja yang lebih pendek, pendapatan yang relatif lebih rendah, serta kelompok peran atau departemen tertentu.

EDA juga memperlihatkan bahwa faktor-faktor seperti `OverTime`, `MonthlyIncome`, `YearsAtCompany`, `JobRole`, dan `Age` memiliki hubungan yang cukup kuat terhadap kemungkinan attrition. Temuan ini lalu dipakai sebagai dasar untuk membangun model baseline dan menyiapkan dataset olahan untuk kebutuhan monitoring.

## Output Proyek

Proyek ini menghasilkan beberapa artefak utama:

1. `data/processed/employee_attrition_labeled.csv`  
   Dataset hasil pembersihan dan pelabelan untuk analisis attrition.

2. `data/processed/employee_attrition_dashboard.csv`  
   Dataset olahan untuk visualisasi historis attrition.

3. `data/processed/current_employee_risk.csv`  
   Dataset scoring karyawan aktif untuk membantu identifikasi risiko attrition.

4. `data/processed/feature_importance_permutation.csv`  
   Ringkasan tingkat pengaruh fitur terhadap performa model.

5. `data/processed/model_metrics.csv`  
   Ringkasan metrik evaluasi model baseline.

6. `model/attrition_model.joblib`  
   Model baseline yang sudah dilatih dan disimpan.

7. `metabase.db.mv.db`  
   File instance Metabase yang berisi dashboard, question, collection, dan konfigurasi visualisasi untuk submission.

8. `dashboard/alwanfauzi-dashboard1.png` dan `dashboard/alwanfauzi-dashboard2.png`  
   Screenshot dashboard sebagai dokumentasi tampilan akhir.

## Model yang Digunakan

Model baseline yang digunakan pada proyek ini adalah **Logistic Regression**. Model dipilih karena cukup ringan, mudah dijelaskan, dan cocok untuk kebutuhan baseline pada klasifikasi attrition.

Tujuan utama model ini bukan untuk menggantikan keputusan HR, tetapi untuk memberikan sinyal awal mengenai karyawan aktif yang berpotensi memiliki risiko attrition lebih tinggi.

## Dashboard Metabase

Dashboard pada proyek ini dibangun menggunakan **Metabase v0.59.3** dan terdiri dari dua tampilan utama:

1. **Dashboard Attrition Overview**  
   Menyajikan gambaran historis attrition, termasuk total karyawan, total attrition, attrition rate, serta distribusi attrition berdasarkan department, job role, overtime, gender, marital status, business travel, age group, income quartile, dan tenure group.

2. **Dashboard Risk Monitoring**  
   Menyajikan hasil scoring karyawan aktif, termasuk jumlah karyawan aktif, jumlah karyawan dengan prediksi attrition, distribusi risk band, rata-rata risk score per department dan job role, serta tabel karyawan dengan risiko tertinggi.

### Cara menjalankan dashboard

1. Pastikan Docker sudah terpasang dan berjalan.
2. Dari folder proyek, jalankan perintah berikut:

```bash
docker run -d -p 3000:3000 --name metabase-review -e MB_DB_FILE=/metabase-data/metabase.db -v "${PWD}:/metabase-data" metabase/metabase:v0.59.3
```

Jika menggunakan PowerShell di Windows dan `${PWD}` tidak terbaca sesuai harapan, gunakan path absolut folder proyek. Contoh:

```powershell
docker run -d -p 3000:3000 --name metabase-review -e MB_DB_FILE=/metabase-data/metabase.db -v "C:\path\ke\idCamp-dashboard-HR:/metabase-data" metabase/metabase:v0.59.3
```

3. Buka browser lalu akses:

```text
http://localhost:3000
```

4. Jika instance Metabase berhasil membaca file `metabase.db.mv.db`, dashboard akan langsung tersedia pada collection yang sudah tersimpan.

### Cara menggunakan file database Metabase

- File yang digunakan adalah `metabase.db.mv.db` yang berada di root proyek.
- File tersebut dapat dipakai untuk memulihkan instance dashboard Metabase dengan versi yang sama, yaitu **v0.59.3**.
- Folder `metabase-data/` merupakan hasil direktori kerja saat dashboard dibuat.

## Conclusion

Hasil analisis menunjukkan bahwa attrition di Jaya Jaya Maju lebih tepat dipahami sebagai persoalan retensi yang dipengaruhi kombinasi kondisi kerja, fase masa kerja, kompensasi, dan karakteristik pekerjaan tertentu. Karena itu, pendekatan yang efektif bukan hanya melihat attrition sebagai angka agregat, tetapi memecahnya ke dalam kelompok risiko yang lebih spesifik.

Model baseline yang dibangun sudah cukup membantu untuk kebutuhan prioritisasi awal. Dengan memadukan analisis historis dan scoring risiko karyawan aktif, perusahaan memiliki dasar yang lebih baik untuk menentukan intervensi retensi secara lebih fokus.

## Rekomendasi Action Items

1. Kurangi beban lembur berulang pada unit kerja dengan indikasi attrition lebih tinggi.
2. Perkuat onboarding dan pendampingan pada karyawan dengan masa kerja awal.
3. Evaluasi kelompok jabatan dan departemen dengan pola attrition yang paling menonjol.
4. Tinjau kembali struktur kompensasi pada kelompok pendapatan yang lebih rendah.
5. Gunakan file `current_employee_risk.csv` sebagai daftar prioritas awal untuk investigasi dan tindak lanjut HR.
