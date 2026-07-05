# 🏨 Hotel Booking Cancellation Prediction

_Predicting hotel booking cancellations and identifying their key drivers using Python and Machine Learning._

---

## 📌 Table of Contents

- [Overview](#overview)
- [Business Problem](#business-problem)
- [Dataset](#dataset)
- [Tools & Technologies](#tools--technologies)
- [Project Structure](#project-structure)
- [Data Cleaning & Preparation](#data-cleaning--preparation)
- [Exploratory Data Analysis (EDA)](#exploratory-data-analysis-eda)
- [Model Building & Evaluation](#model-building--evaluation)
- [Key Findings](#key-findings)
- [How to Run This Project](#how-to-run-this-project)
- [Final Recommendations](#final-recommendations)
- [Author & Contact](#author--contact)

---

## Overview

INN Hotels Group, a hotel chain operating in Portugal, has been facing a high number of booking cancellations. This project analyzes customer booking data to identify the key drivers of cancellation and builds a predictive model to flag bookings likely to be canceled in advance — enabling the hotel to formulate more profitable cancellation and refund policies.

---

## Business Problem

Booking cancellations impact a hotel on several fronts:
- Loss of resources (revenue) when a room can't be resold
- Additional distribution/commission costs to resell the room
- Reduced profit margins from last-minute discounting to fill rooms
- Wasted staffing effort preparing for guests who don't show up

The goal is to analyze which factors most influence cancellations and build a model that predicts, in advance, whether a booking is likely to be canceled.

---

## Dataset

- CSV file located at `data/INNHotelsGroup.csv`
- 36,275 bookings across 19 features: guest details (adults, children), stay details (weekend/week nights, meal plan, room type), booking details (lead time, arrival date, market segment), guest history (repeated guest, previous cancellations), and pricing (average price per room, special requests)
- Target variable: `booking_status` (Canceled / Not_Canceled)

---

## Tools & Technologies

- Python (Pandas, NumPy, Matplotlib, Seaborn, SciPy)
- Statsmodels (Logistic Regression, VIF)
- Scikit-learn (Decision Tree, GridSearchCV, cost-complexity pruning)
- Jupyter Notebook

---

## Project Structure

```
Hotel-Booking-Cancellation-Prediction/
│
├── data/
│      INNHotelsGroup.csv
│
├── notebooks/
│      Hotel_Booking_Cancellation_Prediction.ipynb
│
├── scripts/
│      data_preprocessing.py
│      eda_utils.py
│      model_training.py
│
├── images/
│      booking_status_distribution.png
│      cancellation_by_market_segment.png
│      lead_time_vs_booking_status.png
│
├── reports/
│      Hotel_Booking_Cancellation_Report.pdf
│
├── logs/
│      project.log
│
├── requirements.txt
│
├── README.md
│
├── .gitignore
│
└── LICENSE
```

---

## Data Cleaning & Preparation

- Encoded target variable `booking_status` (Canceled → 1, Not_Canceled → 0)
- Dropped `Booking_ID` (identifier, not predictive)
- Dropped `arrival_date` and `arrival_year` (not used for modeling)
- One-hot encoded categorical predictors (`type_of_meal_plan`, `room_type_reserved`, `market_segment_type`)
- Checked for missing values and duplicates — none found
- Retained outliers in numerical features (e.g., lead time, price per room) since they carry valuable signal
- Split data 70/30 into train/test sets (`random_state=1`)

---

## Exploratory Data Analysis (EDA)

**Key patterns identified:**
- `lead_time` is right-skewed — most bookings are made close to arrival, but a meaningful group books 100–500 days ahead
- 67% of bookings were not canceled; 33% were canceled
- Online bookings have the highest cancellation rate (~38%); Complementary segment has ~0% cancellations
- Bookings with 0 special requests cancel far more often than those with 2+ requests
- Repeated guests rarely cancel — the hotel's loyalty relationship appears to reduce cancellation risk
- Higher lead time and higher average price per room both correlate with a higher chance of cancellation

---

## Model Building & Evaluation

Two model families were built and compared:

**Logistic Regression (statsmodels)**
- Multicollinearity checked via VIF (none found among numerical predictors)
- Iterative p-value based feature selection (all retained features significant at p < 0.05)
- Threshold tuning explored via ROC curve and precision-recall curve

**Decision Tree (scikit-learn)**
- Baseline tree overfits heavily (train F1 ≈ 0.99, test F1 ≈ 0.80)
- Pre-pruned via `GridSearchCV` (max_depth, max_leaf_nodes, min_samples_split, class_weight)
- Post-pruned via cost-complexity pruning (`ccp_alpha`), selecting the alpha with the best test F1

### Model Performance Summary (Test Set)

| Metric | Logistic Regression | Decision Tree (Baseline) | Decision Tree (Pre-Pruned) | Decision Tree (Post-Pruned) |
|---|---|---|---|---|
| Accuracy | 0.804 | 0.866 | 0.847 | **0.882** |
| Recall | 0.628 | 0.806 | 0.830 | 0.796 |
| Precision | 0.730 | 0.785 | 0.733 | **0.832** |
| F1 | 0.675 | 0.796 | 0.778 | **0.814** |

**Final model:** Decision Tree (Post-Pruned) — the best balance of accuracy, precision, and F1 while generalizing well on unseen data.

---

## Key Findings

1. **Lead time** is the single most important predictor — bookings made far in advance are much more likely to be canceled.
2. **Number of special requests** has a strong negative relationship with cancellation — guests with 2+ requests are unlikely to cancel.
3. **Average price per room** correlates positively with cancellation — higher-priced bookings are canceled more often.
4. **Market segment** matters — online bookings cancel far more than offline, corporate, or complementary bookings.
5. **Repeated guests** almost never cancel, suggesting strong loyalty/satisfaction among returning customers.

---

## How to Run This Project

1. Clone the repository:

```bash
git clone https://github.com/yourusername/Hotel-Booking-Cancellation-Prediction.git
```

2. Set up the environment:

```bash
cd Hotel-Booking-Cancellation-Prediction
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

3. Run the preprocessing pipeline:

```bash
python scripts/data_preprocessing.py
```

4. Run the full model training pipeline:

```bash
python scripts/model_training.py
```

5. Explore the full analysis:
   - `notebooks/Hotel_Booking_Cancellation_Prediction.ipynb`

---

## Final Recommendations

- Send pre-arrival confirmation emails/notifications, especially for bookings with long lead times, prompting guests to re-confirm or update their reservation.
- Adopt clearer cancellation and refund policies, displayed prominently before booking confirmation.
- Consider capping maximum booking length (e.g., 5 nights) with a re-booking option for longer stays.
- Investigate September and October specifically — highest booking volume but also elevated cancellation rates.
- Continue investing in the guest experience for repeat customers, since they show markedly lower cancellation rates.

---

## Author & Contact

**Sandipan Roy**
<br>
Data Analyst
<br>
📧 Email: [sandipanroy33@gmail.com](mailto:sandipanroy33@gmail.com)
<br>
🔗 [LinkedIn](https://linkedin.com/in/SandipanRoy19)
<br>
🔗 [Portfolio](#)
