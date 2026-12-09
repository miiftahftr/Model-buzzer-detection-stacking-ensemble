<div align="center">

# 🛡️ Hybrid Stacking Ensemble Learning

### Klasifikasi Akun Buzzer di Media Sosial Berbasis Fitur Teks & Aktivitas Akun

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-189AB4?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![Dataset](https://img.shields.io/badge/Dataset-Cresci--2017-1DA1F2?style=for-the-badge&logo=x&logoColor=white)](#)
[![Leakage](https://img.shields.io/badge/Account%20Overlap-0%25%20Verified-2EA44F?style=for-the-badge)](#)

_Repositori resmi kode sumber eksperimen dan artefak model terlatih untuk Skripsi Program Studi Informatika, Fakultas Ilmu Komputer, Universitas AMIKOM Yogyakarta._

</div>

---

## 📋 Informasi Penelitian

| Atribut              | Keterangan                                                                                                                             |
| :------------------- | :------------------------------------------------------------------------------------------------------------------------------------- |
| **Judul Skripsi**    | Implementasi Hybrid Stacking Ensemble Learning Menggunakan Fitur Teks dan Aktivitas Akun untuk Klasifikasi Akun Buzzer di Media Sosial |
| **Penulis**          | **Muhammad Miftah Faturohman Adi** (`22.11.5027`)                                                                                      |
| **Program Studi**    | Informatika — Fakultas Ilmu Komputer, Universitas AMIKOM Yogyakarta                                                                    |
| **Dosen Pembimbing** | **Ir. Ferian Fauzi Abdulloh, S.Kom., M.Kom.**                                                                                          |
| **Tahun**            | 2026                                                                                                                                   |

---

## 🎯 Sorotan Capaian Utama (_Key Highlights_)

<table>
  <tr>
    <td align="center" width="25%">
      <h3>97,22%</h3>
      <b>Accuracy</b><br/>
      <sub>Pada 212.769 data uji murni</sub>
    </td>
    <td align="center" width="25%">
      <h3>0,9282</h3>
      <b>F1-Score (Buzzer)</b><br/>
      <sub>Precision 0,8890 | Recall 0,9711</sub>
    </td>
    <td align="center" width="25%">
      <h3>0,9477</h3>
      <b>PR-AUC Score</b><br/>
      <sub>Evaluasi objektif kelas minoritas</sub>
    </td>
    <td align="center" width="25%">
      <h3>0,9913</h3>
      <b>ROC-AUC Score</b><br/>
      <sub>Daya pisah probabilistik tinggi</sub>
    </td>
  </tr>
</table>

---

## 🏗️ Arsitektur & Pipeline Metodologi

Untuk mengatasi masalah _human mimicry_ dan mencegah **kebocoran data tingkat akun (_account-level data leakage_)**, penelitian ini menerapkan alur eksperimen terisolasi pada **1.089.708 data bersih** dari **10.173 akun unik** (_dataset_ Cresci-2017):

```mermaid
flowchart TD
    A[("Dataset Cresci-2017<br/>1.089.708 Baris | 10.173 Akun")] --> B["GroupShuffleSplit (80:20)<br/>Berbasis screen_name (0% Account Overlap)"]

    B --> C["Data Latih Awal<br/>876.939 Baris (8.138 Akun)"]
    B --> D["Data Uji Murni (Imbalanced)<br/>212.769 Baris (2.035 Akun)"]

    C --> E["Isolasi Fit Transformasi<br/>TF-IDF (5.000) + StandardScaler (5)"]
    E --> F["Random Undersampling Data Latih<br/>50.000 Sampel Seimbang (50:50)"]

    F --> G["Matriks Hybrid Sparse (5.005 Dimensi)"]
    D -.->|".transform() Saja"| G2["Matriks Uji Hybrid (5.005 Dimensi)"]

    subgraph Stacking ["Arsitektur Hybrid Stacking Ensemble 2-Level"]
        direction TB
        G --> L0_1["Level 0: Logistic Regression (C=0.5)"]
        G --> L0_2["Level 0: Random Forest (n=150, depth=12)"]
        G --> L0_3["Level 0: XGBoost (n=150, depth=4, lr=0.05)"]

        L0_1 & L0_2 & L0_3 -->|"Probabilitas (5-Fold CV)"| L1["Level 1 Meta-Learner:<br/>Logistic Regression (C=1.0)"]
    end

    L1 --> H["Evaluasi Akhir & Studi Ablasi<br/>Precision, Recall, F1, ROC-AUC, PR-AUC"]
    G2 --> H
```

### Pilar Utama Rekayasa Fitur & Validasi:

1. **5 Fitur Rasio Perilaku Akun:** `followers_ratio`, `tweet_freq`, `fav_per_tweet`, `listed_ratio`, dan `verified_flag` yang dinormalisasi menggunakan `StandardScaler`.
2. **5.000 Fitur Teks N-Gram:** Ekstraksi `TfidfVectorizer` dengan rentang Unigram-Bigram (`ngram_range=(1, 2)`, `stop_words='english'`).
3. **Protokol Anti-Data Leakage:** Pemisahan berbasis `screen_name` menjamin **0% tumpang tindih akun** antara data latih dan data uji, serta isolasi `.fit()` eksklusif pada data latih.

---

## 📊 Hasil Eksperimen & Studi Ablasi (_Ablation Study_)

Pengujian komparatif dilakukan pada himpunan **212.769 data uji murni tidak seimbang** (2.035 akun baru) untuk mengukur kontribusi penggabungan fitur dan arsitektur _stacking_:

| No  | Skenario / Arsitektur Model                | Dimensi Fitur | Precision  |   Recall   |  F1-Score  |  ROC-AUC   |   PR-AUC   |
| :-: | :----------------------------------------- | :-----------: | :--------: | :--------: | :--------: | :--------: | :--------: |
|  1  | Perilaku Saja (_Single XGBoost_)           |       5       |   0,8592   |   0,9634   |   0,9083   |   0,9831   |   0,8868   |
|  2  | Teks Saja (_Single XGBoost_)               |     5.000     |   0,3250   |   0,9216   |   0,4806   |   0,8242   |   0,5256   |
|  3  | Hybrid (_Single XGBoost_)                  |     5.005     |   0,8748   |   0,9533   |   0,9124   |   0,9887   |   0,9344   |
|  4  | **🏆 Hybrid (_Usulan Stacking Ensemble_)** |   **5.005**   | **0,8890** | **0,9711** | **0,9282** | **0,9913** | **0,9477** |

> **Analisis Matriks Konfusi:** Model usulan menjaga tingkat kesalahan klasifikasi tetap sangat rendah di bawah **3%**, dengan _False Positive Rate_ sebesar **2,76%** (4.783 data) dan _False Negative Rate_ sebesar **2,89%** (1.140 data).

---

## 📁 Struktur Repositori

```text
hybrid-stacking-buzzer-detection/
├── 📓 Eksperimen_Hybrid_Stacking_Buzzer.ipynb   # Notebook utama eksperimen (Google Colab)
├── 📦 models/                                   # Direktori artefak model & preprocessing terlatih
│   ├── tfidf_vectorizer_clean.pkl               # Objek TfidfVectorizer terlatih
│   ├── behavior_scaler_clean.pkl                # Objek StandardScaler terlatih
│   └── hybrid_stacking_model_clean.pkl          # Model Hybrid Stacking Ensemble 2-Level terlatih
├── 📄 requirements.txt                          # Daftar dependensi pustaka Python
└── 📖 README.md                                 # Dokumentasi proyek
```

> [!NOTE]
> **Unduhan Berkas Model Besar:** Apabila ukuran berkas `hybrid_stacking_model_clean.pkl` melebihi batas unggahan web standar GitHub (25 MB), berkas tersebut tersedia secara lengkap pada menu **[Releases](../../releases)** di sisi kanan halaman repositori ini.

---

## 🚀 Cara Menggunakan Model Terlatih

<details>
<summary><b>Klik untuk melihat contoh kode inferensi Python (Load Model & Prediksi)</b></summary>

1. **Instalasi Dependensi:**

   ```bash
   pip install -r requirements.txt
   ```

2. **Memuat Model dan Melakukan Prediksi Sampel Baru:**

   ```python
   import joblib
   import numpy as np
   from scipy.sparse import hstack, csr_matrix

   # 1. Muat artefak preprocessing dan model terlatih
   vectorizer = joblib.load('models/tfidf_vectorizer_clean.pkl')
   scaler     = joblib.load('models/behavior_scaler_clean.pkl')
   model      = joblib.load('models/hybrid_stacking_model_clean.pkl')

   # 2. Siapkan sampel input baru
   sample_text = ["breaking news special promo click link now"]
   # Urutan fitur perilaku: [followers_ratio, tweet_freq, fav_per_tweet, listed_ratio, verified_flag]
   sample_behavior = np.array([[0.15, 45.2, 0.0, 0.0005, 0]])

   # 3. Transformasi dan penggabungan matriks hybrid (5.005 dimensi)
   X_text_vec = vectorizer.transform(sample_text)
   X_beh_std  = scaler.transform(sample_behavior)
   X_hybrid   = hstack([csr_matrix(X_beh_std), X_text_vec]).tocsr()

   # 4. Prediksi kelas dan probabilitas
   pred_class = model.predict(X_hybrid)[0]
   pred_prob  = model.predict_proba(X_hybrid)[0, 1]

   label_str = "Buzzer" if pred_class == 1 else "Non-Buzzer"
   print(f"Hasil Prediksi : {label_str}")
   print(f"Probabilitas   : {pred_prob:.4f}")
   ```

</details>

---

<div align="center">
  <sub>Dikembangkan oleh <b>Muhammad Miftah Faturohman Adi</b> • Program Studi Informatika, Universitas AMIKOM Yogyakarta (2026)</sub>
</div>
