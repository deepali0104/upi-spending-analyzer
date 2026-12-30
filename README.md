# UPI Spending Analyzer & Anomaly Alerts

A web dashboard that studies how 50 people spend money through UPI. It flags payments that look unusual and explains each alert in plain English. It then checks how accurate those alerts are, comparing simple rules against four machine learning models.

**Built with:** Python (pandas, NumPy, Matplotlib, Seaborn, scikit-learn, FastAPI) · HTML, CSS and JavaScript · Vercel

---

## What the app does

1. **Shows spending at a glance.** Total spent, number of payments, average payment, success rate and failed/pending count.
2. **Draws four charts.** Spend by category, when people spend (day × hour), spend by UPI app and bank, and how well the alerts catch each type of anomaly.
3. **Flags unusual payments.** Five easy-to-read rules mark suspicious payments. Each alert gets a severity (High or Medium) and a reason, for example:
   > *₹20,527.47 is 33.6x this user's usual payment; Paid at 04:00-04:59, an unusual hour; First payment from a new device (DEVX020) in a new city (Jaipur)*
4. **Lets you explore.** Filter by user, user type, category, UPI app or bank. Search the alert table, upload your own CSV, and download every flagged alert as a CSV.
5. **Compares ML models.** Shows how Logistic Regression, Decision Tree, Random Forest and Gradient Boosting perform, and which features matter most.

## Screenshots

| Spending by category | When people spend |
|---|---|
| ![Spending by category](docs/images/category_spend.png) | ![Day x hour heatmap](docs/images/day_hour_heatmap.png) |
| **Spending by UPI app & bank** | **How many anomalies the rules catch** |
| ![Spending by app and bank](docs/images/app_bank.png) | ![Recall by anomaly type](docs/images/recall_by_type.png) |

---

## The dataset

`Dataset/upi_transactions.csv` is a **synthetic** (computer-generated) dataset of **22,382 UPI payments** made by **50 users** (U001 to U050) during **2025**.

| Column group | Columns |
|---|---|
| Who and when | `transaction_id`, `user_id`, `user_type` (student, salaried or family), `timestamp` |
| Payment details | `amount`, `category` (10 types), `merchant_name`, `payee_vpa`, `txn_type` (P2P/P2M), `upi_app`, `bank`, `city`, `device_id`, `status` |
| Time | `hour`, `day_of_week`, `is_weekend` |
| Behavior | `amount_vs_median` (this payment ÷ the user's usual payment), `txns_last_5min`, `mins_since_prev`, `new_payee`, `new_device`, `new_city` |
| Answer key | `is_anomaly` (413 anomalies), `anomaly_type` |

## Rules the project follows

These rules keep the results honest:

- **No cheating (data leakage).** `transaction_id`, `is_anomaly` and `anomaly_type` are never used to make a prediction. The answer key is only used afterwards, to grade the results.
- **Only completed payments count as spending.** Totals, averages and spending charts use only `status == "SUCCESS"`.
- **January is a warm-up month.** To know what's unusual for a user, you first need their history. January builds that history, so it is left out of alerts, training and evaluation.
- **No peeking at the future.** The models train on February to September and are tested on October to December.

---

## How it works

### 1. Rule-based alerts

| Rule | A payment is flagged when... |
|---|---|
| `high_amount` | It is at least **3×** the user's usual amount. You can change this with a slider (2× to 5×). |
| `odd_hour` | It happens between **midnight and 5 AM** and is at least 1.5× the usual amount |
| `rapid_burst` | The user made **3 or more** earlier payments in the last 5 minutes |
| `duplicate` | It has the **same amount and payee** as the previous payment, within 5 minutes |
| `new_device_city` | It comes from a **new device and a new city** at the same time |

An alert is **High** severity if it breaks two or more rules, or if it is a duplicate or new device + city. Otherwise it is **Medium**.

### 2. Machine learning models

Four models learn to predict `is_anomaly` from the amount, the time and behavior features, and the category, app, bank, user type and status:

| Model | In simple words |
|---|---|
| Binary Logistic Regression | Draws a weighted line between normal and unusual payments |
| Decision Tree | A flowchart of yes/no questions |
| Random Forest | 100 decision trees that vote together |
| Gradient Boosting | Trees built one after another, each fixing the last one's mistakes |

Anomalies are rare (about 2% of payments). Every model is told to give that rare class extra weight, so it doesn't just predict "normal" for everything.

Training runs once on your computer (`model_comparison.py`). The results are saved to `public/model_metrics.json`, so the website never has to retrain.

---

## Results

### Spending (completed payments only)

- **₹3.47 crore** spent across **21,289** successful payments, an average of **₹1,631**.
- The success rate is **95.1%**. 1,093 payments failed or are pending.
- **Shopping** (₹163.7 lakh) and **Rent** (₹85.2 lakh) are the biggest categories.
- Families spend the most per payment (₹1,874), then salaried users (₹1,729), then students (₹1,114).

### How good are the alerts?

Tested on the October to December payments, which none of the models saw while training:

| Approach | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|
| **Gradient Boosting** | **0.868** | 0.938 | **0.901** | 0.999 |
| Random Forest | 0.835 | 0.946 | 0.887 | 0.999 |
| Logistic Regression | 0.687 | 1.000 | 0.815 | 0.996 |
| Decision Tree | 0.723 | 0.911 | 0.806 | 0.954 |
| Rule engine | 0.308 | 0.821 | 0.448 | n/a* |

*Precision* = of the payments flagged, how many were real anomalies. *Recall* = of the real anomalies, how many were caught.

\*The rules give only yes/no answers, with no score to rank payments by, so ROC-AUC can't be calculated.

**What this means:**

- **The rules catch most anomalies but raise many false alarms.** Across February to December they catch 84% of anomalies, but only 29% of their alerts are real. Most false alarms come from `high_amount`, because a genuine big purchase also looks like 3× the usual amount.
- **The ML models are far more precise.** Gradient Boosting has twice the rule engine's F1-Score.
- **The models fix the rules' weak spot.** The rules miss many `rapid_burst` cases (they catch 55%), because the first payments in a burst don't have 3 earlier payments yet. Gradient Boosting catches 98%.

## Testing

`test_models.py` runs 22 checks and prints a PASS/FAIL table:

| Check | What it proves | Result |
|---|---|---|
| Data leakage | No answer-key columns in the inputs, January excluded, SUCCESS-only totals | Pass |
| Train/test split | No shared rows, and training data is strictly older than test data | Pass |
| Shuffled labels | With random answers the models learn nothing (ROC-AUC 0.30 and 0.23, limit ≤ 0.55) | Pass |
| Overfitting | Train and test ROC-AUC differ by less than 0.05 for every model | Pass |
| Edge cases | A normal payment gets low risk (0.0004) | Pass |
| | Single-signal suspicious payments get high risk | **Fail** (see below) |
| Recall per anomaly type | Every model catches at least 70% of each type | Fails only for Decision Tree on `duplicate` (62.5%) |
| Rule engine ROC-AUC | Reported as "not available", not a made-up number | Pass |

Result: **17 of 22 checks pass.** The 5 failures are the known limitations below, kept on purpose.

## Known limitations

**The ML models take a shortcut.** Gradient Boosting relies almost entirely on `amount` (importance 0.57) and `mins_since_prev` (0.30). It gives **zero** weight to `new_device` and `new_city`.

In this dataset, every anomaly also comes with a huge amount or a very fast follow-up payment, so the model never needed to learn the other signals. Payments with only one warning sign get a low risk score:

| Test payment | Risk score |
|---|---|
| 8× the usual amount, normal hour | 0.017 |
| 4× the usual amount at 2 AM | 0.007 |
| 5 payments in 5 minutes | 0.0005 |
| New device + new city | 0.0001 |

A real fraud showing only one of these signs would slip past the model. The rule engine checks each sign directly, which is why **combining rules and ML** is the safer design.

**Other caveats:**
- The data is synthetic, so real fraud would be harder to separate.
- The test months have only 4 `odd_hour` and 3 `new_device_city` anomalies, so those percentages jump in big steps.

---

## Project structure

```
├── api/index.py                  Backend: loads data, runs the rules, draws the charts
├── public/                       Website
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   └── model_metrics.json        Saved ML results (created by model_comparison.py)
├── Dataset/upi_transactions.csv  The dataset
├── model_comparison.py           Trains and compares the 4 ML models
├── test_models.py                Checks for leakage, overfitting and model behavior
├── UPI_Spending_Analysis.ipynb   Step-by-step notebook version of the analysis
├── docs/images/                  Chart images for this README
├── requirements.txt              Packages the website needs
├── requirements-dev.txt          Extra packages for training and running locally
└── vercel.json                   Vercel deployment settings
```

## Run it on your computer

You need Python 3.11 or newer.

```bash
git clone https://github.com/deepali0104/upi-spending-analyzer.git
cd upi-spending-analyzer

python -m venv .venv
.venv\Scripts\activate             # Mac/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt

python model_comparison.py         # optional: retrain the models
python test_models.py              # optional: run the checks
uvicorn api.index:app --reload     # start the app
```

Then open **http://localhost:8000** in your browser.

## Deploy on Vercel

1. Sign in to [vercel.com](https://vercel.com) with GitHub.
2. Click **Add New → Project** and import this repository.
3. Keep **Framework Preset: Other** and click **Deploy**.

Vercel serves the website from `public/` and runs `api/index.py` as a serverless function. Uploaded CSV files must be under 4.5 MB, which is Vercel's limit.

## API endpoints

| Method | Path | Returns |
|---|---|---|
| GET | `/api/analyze` | KPIs, top 50 alerts, alert accuracy and the 4 charts |
| POST | `/api/upload` | The same analysis for an uploaded CSV |
| GET / POST | `/api/export-alerts` | All flagged alerts as a CSV download |

Optional filters: `user_id`, `user_type`, `category`, `upi_app`, `bank` and `alert_sensitivity` (default 3.0). Interactive docs are at `/docs` when running locally.
