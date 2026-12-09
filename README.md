# Hybrid Stacking Ensemble Learning untuk Klasifikasi Akun Buzzer di Media Sosial

Repositori ini memuat kode sumber eksperimen, dokumentasi teknis, dan artefak model terlatih dari penelitian skripsi:

* **Judul:** Implementasi Hybrid Stacking Ensemble Learning Menggunakan Fitur Teks dan Aktivitas Akun untuk Klasifikasi Akun Buzzer di Media Sosial
* **Penulis:** Muhammad Miftah Faturohman Adi (`22.11.5027`)
* **Program Studi:** Informatika, Fakultas Ilmu Komputer, Universitas AMIKOM Yogyakarta
* **Dosen Pembimbing:** Ir. Ferian Fauzi Abdulloh, S.Kom., M.Kom.
* **Tahun:** 2026

---

## Ringkasan Metodologi

Penelitian ini merancang arsitektur **Hybrid Stacking Ensemble 2-Level** pada *benchmark dataset* publik **Cresci-2017** (1.089.708 baris data bersih dari 10.173 akun unik) dengan protokol ketat pencegahan kebocoran data tingkat akun (*account-level data leakage*):

1. **Rekayasa Fitur Hybrid (5.005 Dimensi):** Menggabungkan **5 fitur rasio perilaku akun** (`followers_ratio`, `tweet_freq`, `fav_per_tweet`, `listed_ratio`, dan `verified_flag`) dengan **5.000 fitur teks TF-IDF Unigram-Bigram** (`ngram_range=(1, 2)`).
2. **Pencegahan Kebocoran Data (`GroupShuffleSplit`):** Pemisahan data 80:20 berbasis identitas `screen_name` menghasilkan **876.939 data latih** (8.138 akun unik) dan **212.769 data uji murni** (2.035 akun unik) dengan **0% tumpang tindih akun** (*0% account overlap*).
3. **Isolasi Transformasi & Penyeimbangan Data Latih:** `StandardScaler` dan `TfidfVectorizer` di-*fit* secara eksklusif hanya pada data latih. *Random undersampling* diterapkan khusus pada data latih menjadi **50.000 sampel seimbang** (25.000 Non-Buzzer : 25.000 Buzzer), sementara 212.769 data uji dibiarkan dalam kondisi alami (*imbalanced*) untuk mensimulasikan lalu lintas media sosial riil.
4. **Arsitektur Stacking 2-Level:**
   * **Level 0 (Base Learners):** `LogisticRegression(C=0.5)`, `RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=5)`, dan `XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8)`.
   * **Level 1 (Meta-Learner):** `LogisticRegression(C=1.0)` dengan validasi silang 5-lipatan (`cv=5`, `stack_method='predict_proba'`).

---

## Hasil Eksperimen & Studi Ablasi (212.769 Data Uji Murni)

| No | Skenario / Model | Precision (Buzzer) | Recall (Buzzer) | F1-Score (Buzzer) | ROC-AUC | PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | Perilaku Saja (Single XGBoost) | 0,8592 | 0,9634 | 0,9083 | 0,9831 | 0,8868 |
| 2 | Teks Saja (Single XGBoost) | 0,3250 | 0,9216 | 0,4806 | 0,8242 | 0,5256 |
| 3 | Hybrid (Single XGBoost) | 0,8748 | 0,9533 | 0,9124 | 0,9887 | 0,9344 |
| 4 | **Hybrid (Usulan Stacking Ensemble)** | **0,8890** | **0,9711** | **0,9282** | **0,9913** | **0,9477** |

* **Akurasi Keseluruhan Model Usulan:** `97,22%`
* **Tingkat Kesalahan Klasifikasi:** *False Positive Rate* `2,76%` (4.783 data) dan *False Negative Rate* `2,89%` (1.140 data).

---

## Struktur Repositori & Artefak Model

```text
hybrid-stacking-buzzer-detection/
├── Eksperimen_Hybrid_Stacking_Buzzer.ipynb   # Notebook utama eksperimen (Google Colab)
├── models/                                   # Direktori artefak model & preprocessing terlatih
│   ├── tfidf_vectorizer_clean.pkl            # Objek TfidfVectorizer terlatih
│   ├── behavior_scaler_clean.pkl             # Objek StandardScaler terlatih
│   └── hybrid_stacking_model_clean.pkl       # Model Hybrid Stacking Ensemble 2-Level terlatih
├── requirements.txt                          # Daftar dependensi pustaka Python
└── README.md                                 # Dokumentasi repositori
```

> **Catatan Berkas Model:** Apabila berkas `hybrid_stacking_model_clean.pkl` berukuran lebih dari 25 MB, berkas tersebut dapat diunduh pada tab **Releases** di sisi kanan repositori ini.

---

## Panduan Penggunaan Model Terlatih

1. Instal seluruh dependensi pustaka yang dibutuhkan:
   ```bash
   pip install -r requirements.txt
   ```

2. Muat objek *preprocessing* dan model terlatih menggunakan `joblib` pada Python:
   ```python
   import joblib
   import numpy as np
   from scipy.sparse import hstack, csr_matrix

   # 1. Muat artefak preprocessing dan model
   vectorizer = joblib.load('models/tfidf_vectorizer_clean.pkl')
   scaler     = joblib.load('models/behavior_scaler_clean.pkl')
   model      = joblib.load('models/hybrid_stacking_model_clean.pkl')

   # 2. Contoh transformasi dan prediksi sampel baru
   sample_text = ["breaking news special promo click link now"]
   # Urutan fitur perilaku: [followers_ratio, tweet_freq, fav_per_tweet, listed_ratio, verified_flag]
   sample_behavior = np.array([[0.15, 45.2, 0.0, 0.0005, 0]])

   X_text_vec = vectorizer.transform(sample_text)
   X_beh_std  = scaler.transform(sample_behavior)
   X_hybrid   = hstack([csr_matrix(X_beh_std), X_text_vec]).tocsr()

   pred_class = model.predict(X_hybrid)[0]
   pred_prob  = model.predict_proba(X_hybrid)[0, 1]

   label_str = "Buzzer" if pred_class == 1 else "Non-Buzzer"
   print(f"Hasil Prediksi: {label_str} (Probabilitas Buzzer: {pred_prob:.4f})")
   ```