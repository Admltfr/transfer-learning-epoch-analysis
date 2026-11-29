# Eksperimen Transfer Learning: Perbandingan VGG16 dan ResNet50 pada Dataset CIFAR-10

Proyek ini mengeksplorasi penerapan teknik **Transfer Learning** (*feature extraction*) menggunakan dua arsitektur Convolutional Neural Network (CNN) populer—**VGG16** dan **ResNet50**—dengan bobot *pre-trained* dari **ImageNet** untuk mengklasifikasikan citra beresolusi kecil (32x32 piksel) pada dataset **CIFAR-10**.

---

## Deskripsi Eksperimen

Eksperimen dilakukan secara terkontrol dengan membekukan seluruh lapisan konvolusi dasar sehingga bobot bawaannya tidak berubah selama pelatihan, serta menambahkan bagian klasifikasi (*classifier head*) yang identik pada kedua model:
* Lapisan perata (*flattening*) untuk mengubah peta fitur multidimensi menjadi vektor satu dimensi.
* Lapisan tersembunyi (*fully connected layer*) dengan 128 unit neuron menggunakan fungsi aktivasi ReLU.
* Lapisan keluaran (*output layer*) dengan 10 unit neuron menggunakan fungsi aktivasi Softmax untuk menghasilkan probabilitas masing-masing kelas.

Variabel bebas yang diuji adalah **durasi pelatihan**, yaitu perbandingan antara **5 Epoch** dan **10 Epoch**, sementara variabel kontrol lainnya dipertahankan tetap sama:
* **Dataset:** CIFAR-10 (50.000 data latih, 10.000 data uji, 10 kelas objek) (Sumber: https://cave.cs.toronto.edu/kriz/cifar.html)
* **Dimensi Masukan:** Citra berwarna berukuran 32x32 piksel dengan 3 kanal warna (RGB)
* **Algoritma Optimasi:** Adam dengan tingkat pembelajaran (*learning rate*) sebesar 0,001 (Default)
* **Fungsi Kerugian:** *Sparse Categorical Crossentropy*
* **Ukuran Batch:** 32 sampel per iterasi pembaruan bobot

---

## Hasil Visualisasi dan Perbandingan Performa

### 1. Skenario 5 Epoch
![Perbandingan Validation Accuracy dan Loss - 5 Epoch](epoch5.png)

### 2. Skenario 10 Epoch
![Perbandingan Validation Accuracy dan Loss - 10 Epoch](epoch10.png)

### 3. Tabel Ringkasan Pengamatan

| Aspek Pengamatan | Skenario 5 Epoch | Skenario 10 Epoch |
| :--- | :--- | :--- |
| **Kesiapan Fitur Awal (Epoch 1)** | ResNet50 unggul sejak awal (~58,5%) dibanding VGG16 (~53,9%). | Pola konsisten: ResNet50 langsung memulai di ~58,5%, sedangkan VGG16 di ~53,9%. |
| **Titik Optimal (*Sweet Spot*)** | ResNet50 mencapai *loss* terendah di Epoch 3 (~1,12) dan akurasi puncak di Epoch 4 (~61,4%). | Terkonfirmasi bahwa titik terbaik kedua model berhenti di **Epoch 4** (ResNet50 *loss* ~1,10, VGG16 *loss* ~1,19). |
| **Pergerakan Validation Loss** | Baru menunjukkan indikasi awal kenaikan pada Epoch 5 (ResNet50 ~1,16, VGG16 ~1,23). | Setelah Epoch 4, *loss* **melonjak tajam** hingga akhir pelatihan (ResNet50 menembus ~1,37 dan VGG16 ke ~1,35). |
| **Pergerakan Validation Accuracy** | Kurva naik cukup stabil di rentang ~59% hingga ~61,5%. | Puncak akurasi ResNet50 tertahan di Epoch 5 (~62,0%), lalu turun bertahap ke ~60,6% pada Epoch 10. |

---

## Analisis dan Pembahasan

1. **Keunggulan Arsitektur Residual (ResNet50 vs. VGG16):**
   **ResNet50** secara konsisten mengungguli **VGG16** sejak *epoch* pertama. Pada citra berukuran kecil (32x32 piksel), tumpukan lapisan konvolusi berurutan dan penyusutan dimensi pada VGG16 mereduksi peta fitur akhir menjadi terlalu sempit, sehingga banyak detail spasial hilang. Sebaliknya, mekanisme jalur pintas (*skip connection*) pada ResNet50 mampu mempertahankan informasi fitur tingkat rendah hingga menengah dengan lebih baik.

2. **Analogi Proses Belajar dan Terjadinya *Overfitting*:**
   Proses pelatihan ini dapat diibaratkan seperti dua murid (**VGG16** dan **ResNet50**) yang mempelajari satu buku latihan soal yang sama untuk menghadapi ujian (data validasi):
   * **Epoch 1–4 (Memahami Konsep):** Mengulang materi sebanyak 3–4 kali membuat model memahami pola umum objek, ditandai dengan naiknya akurasi validasi dan turunnya tingkat kesalahan validasi (*validation loss*) ke titik terendah.
   * **Epoch 5–10 (Menghafal / *Overfitting*):** Memaksa model mengulang data latih yang sama hingga 10 kali membuat lapisan klasifikasi mulai menghafal pola spesifik data latih (*overfitting*), sehingga tingkat kesalahan saat menghadapi data uji kembali melonjak tajam.

3. **Fenomena *Overconfident* dan Pengaruh Skala Masukan:**
   * Kenaikan tajam pada nilai kerugian validasi di Epoch 5–10 meskipun akurasi validasi hanya turun tipis menunjukkan bahwa model menjadi terlalu percaya diri (*overconfident*) terhadap prediksi yang keliru pada data baru.
   * Nilai piksel citra masukan dari dataset CIFAR-10 digunakan langsung pada rentang aslinya (0–255) tanpa tahap normalisasi maupun prapemrosesan khusus masing-masing arsitektur, yang turut membatasi konvergensi akurasi di kisaran ~60–62% pada skenario lapisan dasar yang dibekukan.

---

## Kesimpulan

Berdasarkan hasil pengujian pada dataset CIFAR-10 dengan metode ekstraksi fitur (*feature extraction*), dapat disimpulkan tiga hal utama:

1. **Efektivitas Arsitektur:** **ResNet50** memberikan performa klasifikasi dan kualitas ekstraksi fitur yang lebih baik dibandingkan **VGG16** pada citra beresolusi kecil (32x32 piksel), karena struktur *skip connection* mampu menjaga informasi fitur tetap utuh dibandingkan reduksi dimensi sekuensial milik VGG16.
2. **Batas Optimal Durasi Pelatihan:** Penambahan durasi pelatihan dari 5 menjadi 10 *epoch* tidak berbanding lurus dengan peningkatan kemampuan generalisasi model. Kedua arsitektur mencapai titik kesalahan validasi terendah pada **Epoch ke-4**, dan pelatihan lebih lanjut setelah titik tersebut justru memicu *overfitting* karena lapisan klasifikasi mulai menghafal data latih.
3. **Konfigurasi Terbaik:** Untuk skenario *baseline* tanpa regularisasi tambahan, kombinasi **ResNet50 dengan durasi 4 hingga 5 epoch** merupakan konfigurasi paling efisien dan optimal karena menghasilkan akurasi validasi tertinggi (~61,4%–62,0%) sekaligus menjaga tingkat kesalahan prediksi tetap rendah.

---

## Cara Menjalankan Proyek

1. Pastikan pustaka pendukung seperti TensorFlow dan Matplotlib telah terpasang pada lingkungan Python Anda.
2. Buka dan jalankan seluruh sel pada file Jupyter Notebook secara berurutan, serta pastikan file gambar visualisasi hasil pelatihan (`epoch5.png` dan `epoch10.png`) berada di direktori yang sama dengan dokumen ini.