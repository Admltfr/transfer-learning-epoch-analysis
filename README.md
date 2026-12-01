# Eksperimen Transfer Learning: Perbandingan VGG16, ResNet50, dan Optimasi Hyperparameter pada Dataset CIFAR-10

Proyek ini mengeksplorasi penerapan teknik **Transfer Learning** (*feature extraction*) menggunakan dua arsitektur Convolutional Neural Network (CNN) populer yaitu **VGG16** dan **ResNet50**, dengan bobot *pre-trained* dari **ImageNet** untuk mengklasifikasikan citra beresolusi kecil (32x32 piksel) pada dataset **CIFAR-10**. Eksperimen dirancang dalam dua tahap berurutan untuk menemukan kombinasi arsitektur, durasi pelatihan (*epoch*), dan tingkat pembelajaran (*learning rate*) yang paling optimal.

---

## Deskripsi Eksperimen

Eksperimen dilakukan secara terkontrol dengan membekukan seluruh lapisan konvolusi dasar (*frozen base layers*) sehingga bobot bawaannya tidak berubah selama pelatihan, serta menambahkan bagian klasifikasi (*classifier head*) yang identik pada kedua model:
- Lapisan perata (*flattening*) untuk mengubah peta fitur multidimensi menjadi vektor satu dimensi.
- Lapisan tersembunyi (*fully connected layer*) dengan 128 unit neuron menggunakan fungsi aktivasi ReLU.
- Lapisan keluaran (*output layer*) dengan 10 unit neuron menggunakan fungsi aktivasi Softmax untuk menghasilkan probabilitas masing-masing kelas.

Pengujian dibagi menjadi dua tahapan eksperimen dengan variabel kontrol yang dipertahankan tetap sama:
- **Tahap 1 (Perbandingan Arsitektur dan Durasi Pelatihan):** Menguji performa **VGG16** dan **ResNet50** pada variasi **5 Epoch** dan **10 Epoch** menggunakan *learning rate* standar sebesar **0,001**.
- **Tahap 2 (Optimasi Tingkat Pembelajaran):** Mengambil konfigurasi arsitektur dan durasi terbaik dari Tahap 1 (**ResNet50 - 5 Epoch**) untuk diuji lebih lanjut dengan membandingkan *learning rate* **0,001** dan **0,002**.

Variabel kontrol yang digunakan pada seluruh rangkaian pengujian:
- **Dataset:** CIFAR-10 (50.000 data latih, 10.000 data uji, 10 kelas objek) (Sumber: https://www.cs.toronto.edu/~kriz/cifar.html)
- **Dimensi Masukan:** Citra berwarna berukuran 32x32 piksel dengan 3 kanal warna (RGB)
- **Algoritma Optimasi:** Adam
- **Fungsi Kerugian:** *Sparse Categorical Crossentropy*
- **Ukuran Batch:** 32 sampel per iterasi pembaruan bobot

---

## Hasil Visualisasi dan Perbandingan Performa

### 1. Tahap 1: Perbandingan Arsitektur dan Durasi Pelatihan (5 Epoch vs. 10 Epoch)
![Perbandingan Validation Accuracy dan Loss Epoch 5 vs 10](epoch.png)

| Konfigurasi Model | Arsitektur | Epoch | Learning Rate | Test Accuracy | Test Loss |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `VGG16_ep5` | VGG16 | 5 | 0,001 | 60,09% (0,6009) | 1,2101 |
| `VGG16_ep10` | VGG16 | 10 | 0,001 | 59,94% (0,5994) | 1,3080 |
| **`ResNet50_ep5`** | **ResNet50** | **5** | **0,001** | **61,39% (0,6139)** | **1,1348** |
| `ResNet50_ep10` | ResNet50 | 10 | 0,001 | 60,19% (0,6019) | 1,3496 |

| Aspek Pengamatan | Skenario 5 Epoch | Skenario 10 Epoch |
| :--- | :--- | :--- |
| **Kesiapan Fitur Awal (Epoch 1)** | ResNet50 unggul sejak awal dibandingkan VGG16 dalam mengenali pola dasar citra. | Pola konsisten: ResNet50 langsung memulai dengan akurasi validasi yang lebih tinggi dari VGG16. |
| **Titik Optimal (*Sweet Spot*)** | ResNet50 mencapai keseimbangan terbaik di rentang Epoch 3–5 dengan *test accuracy* **61,39%** dan *test loss* **1,1348**. | Terkonfirmasi bahwa titik kesalahan terendah kedua model berhenti di kisaran **Epoch 4–5**, sebelum performa menurun. |
| **Pergerakan Validation Loss** | Baru menunjukkan indikasi awal kenaikan ringan pada Epoch 5. | Setelah Epoch 4–5, *loss* **melonjak tajam** hingga akhir pelatihan (menembus >1,30 pada kedua model). |
| **Pergerakan Validation Accuracy** | Kurva naik cukup stabil hingga akhir sesi pelatihan ke-5. | Puncak akurasi tertahan di pertengahan pelatihan, lalu stagnan dan turun bertahap hingga Epoch 10. |

### 2. Tahap 2: Pengujian Learning Rate pada Model Terbaik (ResNet50 - 5 Epoch)
![Perbandingan Learning Rate 0.001 vs 0.002 pada ResNet50](learningrate.png)

| Konfigurasi Model | Arsitektur | Epoch | Learning Rate | Test Accuracy | Test Loss |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`ResNet50_lr0.001`** | **ResNet50** | **5** | **0,001** | **61,39% (0,6139)** | **1,1348** |
| `ResNet50_lr0.002` | ResNet50 | 5 | 0,002 | 61,14% (0,6114) | 1,1514 |

| Aspek Pengamatan | Learning Rate 0,001 | Learning Rate 0,002 |
| :--- | :--- | :--- |
| **Stabilitas Konvergensi** | Pembaruan bobot berjalan lebih halus dan terkendali sepanjang 5 *epoch*. | Langkah pembaruan bobot yang dua kali lebih besar membuat kurva validasi lebih cepat berfluktuasi. |
| **Titik Balik Validation Loss** | *Validation loss* tetap terjaga rendah hingga mendekati akhir pelatihan (*test loss* **1,1348**). | *Validation loss* mulai merangkak naik lebih dini setelah melewati Epoch 3 (*test loss* **1,1514**). |

---

## Analisis dan Pembahasan

1. **Keunggulan Arsitektur Residual (ResNet50 vs. VGG16):**
   **ResNet50** secara konsisten mengungguli **VGG16** pada seluruh skenario pengujian. Pada citra berukuran kecil (32x32 piksel), tumpukan lapisan konvolusi berurutan dan penyusutan dimensi pada VGG16 mereduksi peta fitur akhir menjadi terlalu sempit, sehingga banyak detail spasial penting hilang. Sebaliknya, mekanisme jalur pintas (*skip connection*) pada ResNet50 mampu mempertahankan informasi fitur tingkat rendah hingga menengah dengan lebih baik.

2. **Analogi Proses Belajar dan Terjadinya *Overfitting*:**
   Proses pelatihan pada Tahap 1 dapat diibaratkan seperti dua murid (**VGG16** dan **ResNet50**) yang mempelajari satu buku latihan soal yang sama untuk menghadapi ujian (data uji/validasi):
   - **Epoch 1–5 (Memahami Konsep):** Mengulang materi sebanyak 4–5 kali membuat model memahami pola umum objek, ditandai dengan naiknya akurasi validasi dan terjaganya tingkat kesalahan validasi (*validation loss*) di titik terendah.
   - **Epoch 6–10 (Menghafal / *Overfitting*):** Memaksa model mengulang data latih yang sama hingga 10 kali membuat lapisan klasifikasi mulai menghafal pola spesifik data latih (*overfitting*), sehingga tingkat kesalahan saat menghadapi data baru kembali melonjak tajam.

3. **Pengaruh Ukuran Langkah Pembaruan Bobot (*Learning Rate*):**
   Pada Tahap 2, menaikkan *learning rate* dari **0,001** menjadi **0,002** mempercepat laju penyesuaian bobot pada lapisan klasifikasi. Namun, karena lapisan dasar dibekukan dan ruang fitur sudah tetap, langkah optimasi yang terlalu besar membuat model lebih cepat melewati titik minimum lokal dan mulai mengalami gejala *overfitting* lebih awal (setelah Epoch 3), sehingga *learning rate* bawaan **0,001** terbukti lebih stabil.

4. **Fenomena *Overconfident* dan Batasan Skala Masukan:**
   - Kenaikan tajam pada nilai kerugian validasi di akhir pelatihan 10 *epoch* meskipun akurasi hanya turun tipis menunjukkan bahwa model menjadi terlalu percaya diri (*overconfident*) terhadap prediksi yang keliru pada data baru.
   - Penggunaan citra beresolusi rendah (32x32 piksel) tanpa tahapan prapemrosesan khusus maupun *fine-tuning* pada lapisan konvolusi atas turut membatasi konvergensi akurasi di kisaran ~60–62% pada skenario ekstraksi fitur murni.

---

## Kesimpulan

Berdasarkan rangkaian pengujian dua tahap pada dataset CIFAR-10 dengan metode ekstraksi fitur (*feature extraction*), dapat disimpulkan tiga hal utama:

1. **Efektivitas Arsitektur:** **ResNet50** memberikan performa klasifikasi dan kualitas ekstraksi fitur yang lebih baik dibandingkan **VGG16** pada citra beresolusi kecil (32x32 piksel), karena struktur *skip connection* mampu menjaga informasi fitur tetap utuh dibandingkan reduksi dimensi sekuensial milik VGG16.
2. **Batas Optimal Durasi dan Laju Belajar:** Penambahan durasi pelatihan hingga 10 *epoch* maupun peningkatan *learning rate* ke 0,002 tidak meningkatkan kemampuan generalisasi model, melainkan mempercepat terjadinya *overfitting* karena lapisan klasifikasi mulai menghafal data latih.
3. **Konfigurasi Terbaik:** Kombinasi **ResNet50 dengan durasi 5 Epoch dan Learning Rate 0,001** merupakan konfigurasi paling efisien dan optimal pada eksperimen ini, menghasilkan akurasi uji tertinggi sebesar **61,39%** dengan nilai kerugian terendah (**1,1348**).

---

## Cara Menjalankan Proyek

1. Pastikan pustaka pendukung seperti TensorFlow, Keras, dan Matplotlib telah terpasang pada lingkungan Python Anda (`pip install tensorflow keras matplotlib`).
2. Pastikan file gambar visualisasi hasil pelatihan (`epoch.png` dan `learningrate.png`) berada di direktori yang sama dengan dokumen `README.md` ini.
3. Buka file Jupyter Notebook (`.ipynb`) melalui Google Colab atau Jupyter Notebook lokal, lalu jalankan seluruh sel secara berurutan dari atas ke bawah.