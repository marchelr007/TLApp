# Translator Bahasa Indonesia → Inggris (Deep Learning Sequential LSTM)

Aplikasi penerjemah sederhana **Bahasa Indonesia ke Bahasa Inggris** berbasis model **Deep Learning `Sequential` (Encoder–Decoder LSTM)** menggunakan TensorFlow/Keras dan antarmuka web interaktif **Gradio**.

Proyek ini mendokumentasikan alur *end-to-end* mulai dari pengolahan data mentah (*preprocessing*), pelatihan dan evaluasi model *Sequential*, hingga demo aplikasi web di Google Colab.

---

## Struktur Repositori

```text
TLApp/
├── 01_data_preprocessing.ipynb          # Tahap 1: EDA, cleaning, tokenisasi, padding, & split data
├── 02_model_sequential_lstm.ipynb       # Tahap 2: Model Keras Sequential LSTM, training, evaluasi, & Gradio
├── 03_app_gradio_colab.ipynb            # Tahap 3: Demo aplikasi web Gradio mandiri (tanpa training ulang)
├── data/
│   ├── raw_id_en.csv                    # Dataset mentah (315 baris dengan noise realistis)
│   ├── cleaned_id_en.csv                # Dataset bersih (300 pasangan kalimat unik)
│   └── processed/
│       ├── dataset_arrays.npz           # Array train / val / test (X & y int32)
│       ├── vocab_id.json                # Kamus kata Indonesia (515 token, max_len = 5)
│       ├── vocab_en.json                # Kamus kata Inggris (543 token, max_len = 7)
│       └── distribusi_panjang_kalimat.png
├── .gitignore
└── README.md
```

---

## Ringkasan Dataset & Preprocessing

- **Data Mentah (`data/raw_id_en.csv`):** `315` pasangan kalimat percakapan sehari-hari dalam 10 topik, mengandung nilai kosong/spasi (`3` baris), duplikat (`12` baris), dan format tidak seragam (`259` baris).
- **Data Bersih (`data/cleaned_id_en.csv`):** `300` pasangan kalimat unik (huruf kecil `a–z`, tanpa tanda baca/spasi ganda).
- **Panjang Kalimat:**
  - Indonesia (input): `2–5` kata (rata-rata `3.98`, median `4.00`) → `max_len_id = 5`
  - Inggris (target): `2–7` kata (rata-rata `4.65`, median `5.00`) → `max_len_en = 7`
- **Vocabulary:** `515` token bahasa Indonesia & `543` token bahasa Inggris (dengan `0 = <pad>` dan `1 = <unk>`).
- **Split Dataset:** Train `240` (`80%`), Validation `30` (`10%`), Test `30` (`10%`).

---

## Arsitektur Model Keras `Sequential`

Model menggunakan pola **Encoder–Decoder LSTM**:

```text
Input(shape=(5,))
  → Embedding(515, 128, mask_zero=True)
  → LSTM(256)                           # Encoder
  → RepeatVector(7)                     # Bridge ke panjang target
  → LSTM(256, return_sequences=True)    # Decoder
  → Dropout(0.2)
  → TimeDistributed(Dense(543, activation="softmax"))
```

- **Optimizer & Loss:** `Adam(learning_rate=0.003)` & `sparse_categorical_crossentropy`
- **Callbacks:** `EarlyStopping` & `ReduceLROnPlateau`
- **Evaluasi Tambahan:** *Masked Token Accuracy* (menghitung akurasi hanya pada token asli dengan mengabaikan `<pad> = 0`).

---

## Cara Menjalankan di Google Colab

### A. Menjalankan Preprocessing (`01_data_preprocessing.ipynb`)
1. Upload `01_data_preprocessing.ipynb` dan folder `data/raw_id_en.csv` ke Colab (atau jalankan secara lokal karena hanya memakai `pandas`, `numpy`, `matplotlib`, `scikit-learn`).
2. Jalankan seluruh sel untuk melihat setiap tahapan pembersihan dan tokenisasi.

### B. Melatih Model & Membuka Demo Gradio (`02_model_sequential_lstm.ipynb`)
1. Upload `02_model_sequential_lstm.ipynb` ke [Google Colab](https://colab.research.google.com/).
2. Upload 3 file dari `data/processed/` ke folder kerja `content/` di panel kiri Colab:
   - `dataset_arrays.npz`
   - `vocab_id.json`
   - `vocab_en.json`
3. Klik **Runtime → Run all**.
4. Setelah selesai, model terlatih akan tersimpan di `models/translator_seq_lstm.keras` dan antarmuka web Gradio akan langsung aktif beserta tautan publik sementara (`*.gradio.live`).

### C. Demo Cepat Tanpa Training Ulang (`03_app_gradio_colab.ipynb`)
1. Upload `03_app_gradio_colab.ipynb` ke Google Colab.
2. Upload `translator_seq_lstm.keras`, `vocab_id.json`, dan `vocab_en.json` ke folder `content/`.
3. Klik **Runtime → Run all** untuk langsung menjalankan aplikasi web Gradio.

---

## Catatan Keterbatasan & Pengembangan Lanjutan

Karena dataset latih berukuran mini (`240` kalimat latih vs `515` kata unik) dan arsitektur `Sequential` murni mengompresi input ke satu *context vector* (`RepeatVector`), model cenderung mengalami *overfitting* pada kalimat variasi baru. Untuk meningkatkan akurasi generalisasi ke depannya:
- Perbesar korpus paralel (misalnya dataset Tatoeba `ind-eng` sebanyak `2.000–15.000` kalimat).
- Gunakan Keras *Functional API* untuk menerapkan *Teacher Forcing* dan mekanisme *Attention*, atau arsitektur *Transformer*.
