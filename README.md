# 🌱 SubLyra: Green Credit & Financial Inclusion Prediction
A machine learning underwriting prototype for **SubLyra** (B2B Climate-Smart Finance Engine).
https://sublyra-climate-smart-finance-financial-inclusion-prediction-g.streamlit.app/

---

## 🏢 The Company
**SubLyra** provides alternative credit and sustainability scoring software to emerging-market banks, microfinance institutions (MFIs), and mobile-money operators. The dataset is the **World Bank Global Findex Database (2025 Microdata)**—covering over **144,000 individual respondents** across global economies, capturing mobile phone ownership, internet connectivity, digital payments, savings, borrowing, and workforce behaviors.

## ❗ The Business Problem
Millions of individuals and informal micro-businesses in emerging markets lack formal credit histories, forcing traditional lenders either to reject them outright or rely on slow, expensive manual underwriting. At the same time, lenders rarely weigh environmental risk or resource efficiency in credit decisions. Capital continues flowing into polluting, high-cost practices—like diesel-powered farming and kerosene lighting—while high-potential green borrowers remain invisible.

> *How to turn unbanked behavioral survey data into an instant financial readiness and green-credit screen.*

## 🎯 Your Role
As the lead data scientist at **SubLyra**, build an end-to-end machine learning pipeline that segments everyday consumers from informal micro-entrepreneurs, predicts their readiness to adopt formal financial services using survey-weighted modeling, and matches **"Invisible Prime"** unbanked applicants to tailored green financial products.

---

## 📊 Methodology & Feature Engineering

### 1. Informal Micro-Entrepreneur Proxy (`is_micro_entrepreneur`)
Because household financial surveys do not include a standalone business-registration column, **SubLyra** engineers a behavioral proxy flag to distinguish informal SMEs from general consumers:
* **Non-Wage Workforce:** Respondents actively working (`emp_in = 1`) who do not receive formal employer wages (`fin32 = 2`).
* **Agricultural Producers:** Respondents receiving payments for the sale of crops, livestock, or agricultural goods (`fin37 = 1`).
* **Business Borrowers:** Respondents borrowing specifically for farm or business operations (`fin22a = 1`).
* **Global Segment Split:** **86.3% Everyday Individuals** (`0`) vs. **13.7% Micro-Entrepreneurs** (`1`).

### 2. Survey-Weighted Gradient Boosting
* **Model:** `HistGradientBoostingClassifier` trained with native categorical handling (`educ`, `inc_q`) and World Bank population sampling weights (`sample_weight=wgt`).
* **Target (`y`):** Formal financial institution account access (`account_fin`), trained on both banked (`95,972`) and unbanked (`48,118`) respondents to uncover unbanked applicants whose digital and demographic profiles match formal banking users.

---

## 📈 Model Performance (Test Set: 28,818 Respondents)

| Metric | Score | Significance |
| :--- | :--- | :--- |
| **Weighted ROC-AUC** | **0.8508** | Strong ranking power across true national population weights. |
| **Weighted PR-AUC** | **0.9058** | High precision-recall reliability for identifying financially ready applicants. |
| **Overall Accuracy** | **78.0%** | Balanced classification across banked and unbanked cohorts. |
| **Unbanked "Invisible Prime"** | **~38% Unlocked** | Currently unbanked respondents scoring ≥ 65% readiness for green credit onboarding. |

---

## 🚀 Interactive Prototype & Underwriting Tiers
The trained model is serialized as `SubLyra_model.joblib` and deployed via a lightweight **Streamlit** application (`app.py`) that routes applicants into three actionable B2B tiers:

1. **✅ Tier 1 — Approved for Green Micro-Credit (Score ≥ 65):**
   * *Agricultural Micro-Entrepreneurs:* Solar Irrigation Pump & Cold-Storage Micro-Loan (replaces diesel pumps).
   * *Non-Farm Micro-Businesses:* Solar Shop Power & Clean-Tech Inventory Credit Line.
   * *Everyday Individuals:* Pay-As-You-Go (PAYG) Home Solar Kit & Clean Cookstove Financing.
2. **🟡 Tier 2 — Digital Savings Pathway (Score 40–64):**
   * Zero-fee mobile savings account to build 90 days of digital cash-flow history before credit extension.
3. **🔴 Tier 3 — Foundational Inclusion Referral (Score < 40):**
   * Bundled feature-phone and digital ID onboarding via telecom partners.

---

## 🛠️ How to Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com
cd sublyra-green-credit-engine
```

### 2. Install Dependencies
```bash
pip install streamlit pandas numpy scikit-learn joblib shap
```

### 3. Launch the Streamlit App
Ensure `app.py` and `SubLyra_model.joblib` are in the same directory, then run:
```bash
python -m streamlit run app.py
```
Open **`[https://sublyra-climate-smart-finance-financial-inclusion-prediction-g.streamlit.app/]`** in your browser to test live applicant profiles.

---

## 📁 Repository Structure
```text
├── app.py                        # Interactive Streamlit underwriting dashboard
├── SubLyra_model.joblib          # Compressed survey-weighted HistGradientBoosting model
├── sublyra_training.ipynb        # Data cleaning, proxy engineering, training & SHAP analysis
├── requirements.txt              # Python package dependencies
└── README.md                     # Project overview and documentation
```
