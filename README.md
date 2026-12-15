<div align="center">

# 🛡️ Hybrid Stacking Ensemble Learning

### Social Media Buzzer Account Classification Using Textual & Account Activity Features

[![Live Demo](https://img.shields.io/badge/Live_Demo-Vercel-000000?style=for-the-badge&logo=vercel)](https://YOUR-VERCEL-DOMAIN.vercel.app)
[![API Status](https://img.shields.io/badge/REST_API-Railway-0B0D0E?style=for-the-badge&logo=railway)](https://buzzer-detector-api-production.up.railway.app/health)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-189AB4?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![Dataset](https://img.shields.io/badge/Dataset-Cresci--2017-1DA1F2?style=for-the-badge&logo=x&logoColor=white)](#)
[![Leakage](https://img.shields.io/badge/Account%20Overlap-0%25%20Verified-2EA44F?style=for-the-badge)](#)

_Official experimental source code, pre-trained model artifacts, and deployment links for the Undergraduate Thesis in Informatics, Faculty of Computer Science, Universitas AMIKOM Yogyakarta._

</div>

---

## 🌐 Live Deployment & Repository Ecosystem

This project is implemented using a **Decoupled Architecture** separating the offline machine learning training pipeline, the containerized inference REST API, and the interactive web prototype:

| Component                                   | Role & Tech Stack                                                                                                                   | Repository & Live Links                                                                                                                                               |
| :------------------------------------------ | :---------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. ML Research & Training** _(This Repo)_ | Data preprocessing, feature engineering, 2-Level Stacking training, and ablation experiments (`Python`, `Scikit-Learn`, `XGBoost`). | [Model-buzzer-detection-stacking-ensemble](https://github.com/YOUR-GITHUB-USERNAME/Model-buzzer-detection-stacking-ensemble)                                          |
| **2. Inference REST API (Backend)**         | Real-time prediction microservice (`FastAPI`, `Docker`, `Joblib`) hosted on Railway.                                                | [buzzer-detector-api](https://github.com/YOUR-GITHUB-USERNAME/buzzer-detector-api) • [API Health Check](https://buzzer-detector-api-production.up.railway.app/health) |
| **3. Web Prototype UI (Frontend)**          | Interactive testing dashboard (`HTML5`, `CSS3`, `Vanilla JS`) with Dark/Light mode hosted on Vercel.                                | [buzzer-detector-ui](https://github.com/YOUR-GITHUB-USERNAME/buzzer-detector-ui) • **[Launch Live Demo](https://YOUR-VERCEL-DOMAIN.vercel.app)**                      |

---

## 📋 Thesis Information

| Attribute            | Details                                                                                                                                |
| :------------------- | :------------------------------------------------------------------------------------------------------------------------------------- |
| **Indonesian Title** | Implementasi Hybrid Stacking Ensemble Learning Menggunakan Fitur Teks dan Aktivitas Akun untuk Klasifikasi Akun Buzzer di Media Sosial |
| **English Title**    | Implementation of Hybrid Stacking Ensemble Learning Using Text and Account Activity Features for Social Media Buzzer Classification    |
| **Author**           | **Muhammad Miftah Faturohman Adi** (`22.11.5027`)                                                                                      |
| **Department**       | Informatics — Faculty of Computer Science, Universitas AMIKOM Yogyakarta                                                               |
| **Supervisor**       | **Ferian Fauzi Abdulloh, S.Kom., M.Kom.**                                                                                              |
| **Year**             | 2026                                                                                                                                   |

---

## 🎯 Key Performance Highlights

<table>
  <tr>
    <td align="center" width="25%">
      <h3>97.22%</h3>
      <b>Accuracy</b><br/>
      <sub>On 212,769 unseen test records</sub>
    </td>
    <td align="center" width="25%">
      <h3>0.9282</h3>
      <b>F1-Score (Buzzer)</b><br/>
      <sub>Precision 0.8890 | Recall 0.9711</sub>
    </td>
    <td align="center" width="25%">
      <h3>0.9477</h3>
      <b>PR-AUC Score</b><br/>
      <sub>Objective minority-class evaluation</sub>
    </td>
    <td align="center" width="25%">
      <h3>0.9913</h3>
      <b>ROC-AUC Score</b><br/>
      <sub>Strong probabilistic separation</sub>
    </td>
  </tr>
</table>

---

## 🏗️ Architecture & Methodology Pipeline

To address modern _human mimicry_ behaviors and eliminate **account-level data leakage**, this study enforces a strictly isolated experimental pipeline across **1,089,708 clean tweets** from **10,173 unique accounts** (_Cresci-2017_ benchmark dataset):

```mermaid
flowchart TD
    A[("Cresci-2017 Dataset<br/>1,089,708 Records | 10,173 Accounts")] --> B["GroupShuffleSplit (80:20)<br/>Grouped by screen_name (0% Account Overlap)"]

    B --> C["Initial Training Set<br/>876,939 Records (8,138 Accounts)"]
    B --> D["Pure Imbalanced Test Set<br/>212,769 Records (2,035 Accounts)"]

    C --> E["Isolated Fit Transformation<br/>TF-IDF (5,000) + StandardScaler (5)"]
    E --> F["Training Random Undersampling<br/>50,000 Balanced Samples (50:50)"]

    F --> G["Hybrid Sparse Matrix (5,005 Dimensions)"]
    D -.->|".transform() Only"| G2["Hybrid Test Matrix (5,005 Dimensions)"]

    subgraph Stacking ["Two-Level Hybrid Stacking Ensemble Architecture"]
        direction TB
        G --> L0_1["Level 0: Logistic Regression (C=0.5)"]
        G --> L0_2["Level 0: Random Forest (n=150, depth=12)"]
        G --> L0_3["Level 0: XGBoost (n=150, depth=4, lr=0.05)"]

        L0_1 & L0_2 & L0_3 -->|"Predicted Probabilities (5-Fold CV)"| L1["Level 1 Meta-Learner:<br/>Logistic Regression (C=1.0)"]
    end

    L1 --> H["Final Evaluation & Ablation Study<br/>Precision, Recall, F1, ROC-AUC, PR-AUC"]
    G2 --> H
```

### Core Feature Engineering & Validation Pillars:

1. **5 Account Behavioral Ratio Features:** `followers_ratio`, `tweet_freq`, `fav_per_tweet`, `listed_ratio`, and `verified_flag`, standardized via `StandardScaler`.
2. **5,000 N-Gram Text Features:** Extracted via `TfidfVectorizer` using Unigram-Bigram ranges (`ngram_range=(1, 2)`, `stop_words='english'`).
3. **Anti-Data Leakage Protocol:** Account-grouped splitting (`screen_name`) guarantees **0% account overlap** between training and testing sets, paired with strictly isolated `.fit()` transformations on the training set only.

---

## 📊 Experimental Results & Ablation Study

Comparative experiments were conducted on the same **212,769 purely imbalanced test records** (2,035 completely unseen accounts) to evaluate feature contributions and ensemble architecture gains:

| No  | Scenario / Model Architecture                | Feature Dim | Precision  |   Recall   |  F1-Score  |  ROC-AUC   |   PR-AUC   |
| :-: | :------------------------------------------- | :---------: | :--------: | :--------: | :--------: | :--------: | :--------: |
|  1  | Behavior-Only (_Single XGBoost_)             |      5      |   0.8592   |   0.9634   |   0.9083   |   0.9831   |   0.8868   |
|  2  | Text-Only (_Single XGBoost_)                 |    5,000    |   0.3250   |   0.9216   |   0.4806   |   0.8242   |   0.5256   |
|  3  | Hybrid (_Single XGBoost_)                    |    5,005    |   0.8748   |   0.9533   |   0.9124   |   0.9887   |   0.9344   |
|  4  | **🏆 Hybrid (_Proposed Stacking Ensemble_)** |  **5,005**  | **0.8890** | **0.9711** | **0.9282** | **0.9913** | **0.9477** |

> **Confusion Matrix Summary:** The proposed model maintains cross-class error rates strictly below **3%**, achieving a **False Positive Rate of 2.76%** (4,783 records) and a **False Negative Rate of 2.89%** (1,140 records).

---

## 📁 Repository Structure

```text
Model-buzzer-detection-stacking-ensemble/
├── 📓 Eksperimen_Hybrid_Stacking_Buzzer.ipynb   # Main Google Colab experiment notebook
├── 📦 models/                                   # Pre-trained model & preprocessing artifacts
│   ├── tfidf_vectorizer_clean.pkl               # Fitted TfidfVectorizer object
│   ├── behavior_scaler_clean.pkl                # Fitted StandardScaler object
│   └── hybrid_stacking_model_clean.pkl          # Trained 2-Level Hybrid Stacking Ensemble model
├── 📄 requirements.txt                          # Python library dependencies
└── 📖 README.md                                 # Project documentation
```

---

## 🚀 Quickstart: Using Pre-Trained Models

<details>
<summary><b>Click to expand Python inference example (Load Model & Predict)</b></summary>

1. **Install Dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

2. **Load Artifacts and Run Inference on New Samples:**

   ```python
   import joblib
   import numpy as np
   from scipy.sparse import hstack, csr_matrix

   # 1. Load pre-trained preprocessing objects and stacking model
   vectorizer = joblib.load('models/tfidf_vectorizer_clean.pkl')
   scaler     = joblib.load('models/behavior_scaler_clean.pkl')
   model      = joblib.load('models/hybrid_stacking_model_clean.pkl')

   # 2. Prepare a new sample input
   sample_text = ["breaking news special promo click link now"]
   # Behavioral feature order: [followers_ratio, tweet_freq, fav_per_tweet, listed_ratio, verified_flag]
   sample_behavior = np.array([[0.15, 45.2, 0.0, 0.0005, 0]])

   # 3. Transform and construct the 5,005-dimensional hybrid sparse matrix
   X_text_vec = vectorizer.transform(sample_text)
   X_beh_std  = scaler.transform(sample_behavior)
   X_hybrid   = hstack([csr_matrix(X_beh_std), X_text_vec]).tocsr()

   # 4. Predict class label and buzzer probability (Encoded classes: 0 = Buzzer, 1 = Non-Buzzer)
   pred_class = model.predict(X_hybrid)[0]
   pred_prob  = model.predict_proba(X_hybrid)[0, 0]

   label_str = "Buzzer" if pred_class == 0 else "Non-Buzzer"
   print(f"Predicted Class    : {label_str}")
   print(f"Buzzer Probability : {pred_prob:.4f}")
   ```

</details>

---

<div align="center">
  <sub>Developed by <b>Muhammad Miftah Faturohman Adi</b> • Informatics Study Program, Universitas AMIKOM Yogyakarta (2026)</sub>
</div>
