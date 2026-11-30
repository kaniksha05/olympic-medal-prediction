# Olympic Athletes: Medal Prediction (1896–2016)

**Machine Learning Project 3**  
**Team:** Kaniksha, Kavin Ganapathy, Gnanasree Shivaji

Can we predict whether an Olympic athlete will win a medal using only information available *before* an event starts? In this project, we explore 120 years of modern Olympic Games data (Athens 1896 to Rio 2016, 271,116 athlete-event rows), engineer leak-free historical features, train and compare classification models, and analyze what actually drives medal predictions—and where the data falls short.

---

## Team & Repository Structure

To keep the workflow modular and easy to follow, we split the project into three notebooks backed by a shared helper module (`utils.py`), alongside the full combined notebook:

| File | Owner | Scope |
|---|---|---|
| `01_eda.ipynb` | Kavin Ganapathy | Problem formulation, exploratory data analysis, missingness analysis, and key EDA takeaways |
| `02_feature_engineering_and_modeling.ipynb` | Gnanasree Shivaji | Deduplication, leak-free feature engineering, chronological split, baseline models, and HGB tuning |
| `03_evaluation_and_interpretation.ipynb` | Kaniksha | Diagnostics, subgroup analysis, top-*k*% lift, ablation study, feature importance, split leakage check, and conclusions |
| `utils.py` | Shared | Reusable data loading, cleaning, feature engineering, preprocessing pipelines, and evaluation helpers |
| `Olympics_Medal_Prediction.ipynb` | Combined | Complete end-to-end workflow in a single notebook |
| `requirements.txt` | Shared | Python dependencies |

---

## Setup & How to Run

1. **Clone the repository** and enter the project folder:
   ```bash
   git clone <repo-url>
   cd <repo-folder>
   ```
2. **Create a virtual environment and install dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. **Place the dataset** (`Project3_dataset.csv`, or the original `athlete_events.csv`) in the root project folder.
4. **Run the notebooks** in VS Code or Jupyter (select the `.venv` kernel). Because shared logic lives in `utils.py`, each of the three notebooks can be run independently in any order.

---

## Problem Formulation

- **Unit of observation:** One athlete competing in one event at one Olympic Games.
- **Target:** Binary classification (`Medal_bin = 1` for Gold, Silver, or Bronze; `0` otherwise).
- **Pre-event constraint:** Every feature must be knowable *before* the event takes place (demographics, biometrics, sport, nation, field size, host status, and strictly past results—never anything from the same Games).
- **Evaluation metrics:** Only **14.7%** of rows end in a medal, so plain accuracy is misleading (always predicting "no medal" gives ~85% accuracy). We evaluate with **PR-AUC (average precision)**, **ROC-AUC**, and **F1 / Precision / Recall** for the medal class, tuning decision thresholds on the validation set only.
- **Chronological split:** To mirror predicting future Olympics, we split by time rather than randomly:
  - **Train:** 1896–2004 (215,846 rows, 14.9% medal rate)
  - **Validation:** 2006–2008 (17,984 rows, 14.3% medal rate)
  - **Test:** 2010–2016 (35,901 rows, 14.2% medal rate)

---

## Key EDA Insights

1. **Class imbalance:** Out of 271,116 raw rows, 231,333 are non-medalists and 39,783 (14.67%) are medalists.
2. **Missing biometrics are era-dependent:** `Height` (~22%) and `Weight` (~23%) are mostly missing in pre-1960 Games rather than missing at random, so we keep explicit missingness indicator flags.
3. **Team events inflate medal rows:** Every member of a medal-winning team receives a medal row. Multi-athlete/team entries (`team_size > 1`) have nearly double the medal rate of individual entries (**16.4% vs. 8.4%**).
4. **Host-nation advantage:** Athletes competing in their home country win medals at a substantially higher rate (**23.4% vs. 14.0%** for non-hosts).
5. **Experience & demographics:** Returning Olympians win more often than debutants. Female participation rose from near zero in early Games to nearly 50% by 2016, while age distributions for medalists and non-medalists both peak in the early-to-mid 20s.

---

## Cleaning & Feature Engineering

After dropping **1,385 exact duplicate rows** (leaving **269,731 rows** across 51 Olympic Games), we built three groups of pre-event features:

- **Physical & demographic:** `Age`, `Height`, `Weight`, `BMI`, `is_female`, plus missingness flags (`Age_missing`, `Height_missing`, `Weight_missing`).
- **Event context:** `Season`, `Year`, `Sport`, `NOC`, `is_host` (mapped across all 42 host cities), `team_size`, `field_size`, `nations_in_event`, and athlete biometrics relative to the event's median (`age_rel`, `height_rel`, `weight_rel`).
- **Leak-free history:** Using cumulative sums shifted strictly to earlier Games (`GameOrder`), we computed each athlete's `prior_games` and `prior_medals`, plus each nation's prior medal count and medal rate overall (`noc_*`), within the sport (`nocsport_*`), and within the exact event (`nocevent_*`). Automated assertions verify zero same-Games or debut leakage.

---

## Models & Test Set Results (2010–2016)

All models were built inside `scikit-learn` pipelines with class weighting (`class_weight="balanced"`) and preprocessing fit strictly on the training set. Decision thresholds were tuned for F1 on the 2006–2008 validation set.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Dummy (prior baseline) | 0.500 | 0.142 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.804 | 0.446 | 0.401 | 0.562 | 0.468 |
| Random Forest | 0.820 | 0.464 | 0.425 | 0.543 | 0.477 |
| HistGradientBoosting (default) | 0.802 | 0.458 | 0.460 | 0.431 | 0.445 |
| **HistGradientBoosting (tuned)** | **0.816** | **0.477** | **0.444** | **0.509** | **0.474** |

- **Tuning:** Smaller, more regularized trees (`lr=0.05`, `max_leaf_nodes=15`, `l2_regularization=5.0`) performed best on validation PR-AUC (0.5213) and lifted test PR-AUC to **0.477** (~3.4× the 0.142 random baseline).
- **Top-*k*% ranking lift:** Among the top **1%** highest-scored entries in the test set, **87.7%** actually won a medal (**6.2×** lift over random). The top **5%** achieve **60.8%** precision (capturing 21.5% of all medals), and the top **20%** capture **57.6%** of all medals at **40.8%** precision.
- **Subgroup patterns:** Performance is solid in both Summer (PR-AUC 0.478) and Winter (PR-AUC 0.474, ROC-AUC 0.841), higher on team entries (PR-AUC 0.498 vs. 0.343 individual) and returning athletes (0.500 vs. 0.453 debuts). By sport, predictability is highest in Swimming (PR-AUC 0.638) and Gymnastics (0.541), and lowest in high-variance sports like Shooting (0.172) and Football (ROC-AUC 0.719).

---

## What Drives Predictions? (Ablation & Feature Importance)

Retraining the tuned HGB model on progressively richer feature sets shows where the predictive power comes from:

| Feature Set | ROC-AUC | PR-AUC | F1 |
|---|---:|---:|---:|
| A. Physical + sport only | 0.674 | 0.255 | 0.321 |
| B. + nation, host, event context | 0.785 | 0.402 | 0.440 |
| C. + athlete/nation history (full) | 0.816 | 0.477 | 0.474 |
| D. History + context only (no physical) | 0.807 | 0.470 | 0.476 |

Removing all physical attributes (`Age`, `Height`, `Weight`, `BMI`) barely changes PR-AUC (0.477 → 0.470) or F1 (0.474 → 0.476). Permutation importance on the test set confirms the same pattern—the top predictors are `NOC` (0.090 PR-AUC drop), `nocevent_prior_rate` (0.070), `Sport` (0.034), `nations_in_event` (0.030), `nocsport_prior_rate` (0.026), and `prior_medals` (0.018). Logistic Regression standardized coefficients agree with these findings.

---

## Why Temporal Splitting Matters

To show why evaluation design is critical here, we also evaluated the exact same tuned HGB model on a **random 75/25 stratified split**:

| Split Strategy | ROC-AUC | PR-AUC |
|---|---:|---:|
| Random 75/25 split | 0.882 | 0.635 |
| Temporal split (test 2010–2016) | 0.816 | 0.477 |

Random splitting artificially inflates PR-AUC by **+0.158** because teammates from the same team event—and the same athlete competing in multiple events at the same Games—leak across train and test.

---

## Limitations & Conclusions

### Main Limitations
- **Team-event inflation:** One team medal creates multiple positive rows, so row-level predictions partly learn "strong nation in a team sport."
- **No actual performance data:** The dataset has no world rankings, qualification times, season-best results, injury reports, coaching, or funding data—so individual talent is only approximated indirectly via past Olympic results and nation strength.
- **Non-stationarity:** Geopolitical changes and renamed/dissolved NOCs (`URS`, `GDR`, `FRG`, `YUG`, etc.) break historical continuity, and new or renamed events have sparse event-level history.
- **Uncalibrated scores:** Because we use `class_weight="balanced"`, predicted scores are shifted upward and should be used for ranking/thresholding rather than raw probabilities.
- **Selection bias & cutoff:** Only athletes who qualified for the Olympics appear in the dataset, and data ends at Rio 2016.

### Conclusions
Olympic medals are **partially predictable** before an event begins: our tuned Gradient Boosting model achieves **0.816 ROC-AUC** and **0.477 PR-AUC** on unseen 2010–2016 Games (3.4× the random baseline, with 87.7% precision in the top 1% of predictions). Almost all of that signal comes from **nation strength, event context, and past results** rather than physical measurements. At the same time, moderate precision/recall (~44% / ~51%) reflects a clear ceiling: without current-season performance data, who actually steps onto the podium remains heavily decided on the day of competition.
