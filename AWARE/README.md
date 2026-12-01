# AWARE: Civic Issue Delay Prediction

AWARE is a small machine learning project that predicts whether a reported civic issue (a pothole, overflowing dustbin, power outage, and so on) is likely to be **delayed**, based on what the citizen reports. It was built around reports from Aligarh, Uttar Pradesh.

The project covers the full pipeline: data cleaning, exploratory analysis, two trained models, and a desktop dashboard where you pick the issue details and get a delay risk percentage.

## What it does

- Cleans raw civic reports and builds a binary target: **delayed (1)** or **not delayed (0)**
- Analyses the real reports and plots category, locality, issue age and submission-time patterns
- Trains and compares **Logistic Regression** and **Random Forest** classifiers
- Provides a **CustomTkinter** dashboard for live predictions and for viewing the graphs

## How "delayed" is defined

The target is created in `Preprocessing.py`. A report is labelled **delayed (1)** if either:

- it is still unresolved (`resolved_days == -1`), or
- it was resolved, but the total days of the issue exceeded **45** (approximate issue age at reporting + days taken to resolve)

Otherwise it is labelled **not delayed (0)**.

## Data

| File | What it is |
|---|---|
| `Data/Real_Dataset.csv` | Reports collected from real users (27 reports) |
| `Data/Synthetic_Dataset.csv` | Small hand-adjusted synthetic set (39 reports) |
| `Data/aware_synthetic_reports.csv` | Larger synthetic set used for training (300 reports) |
| `Data/processed_dataset.csv` | Output of `Preprocessing.py`, the model input |

**Features used by the models:** category, subcategory, state, city, mohalla / locality, approximate issue age (converted to days: today = 0, 1-3 days = 2, 4-7 days = 5, 1-4 weeks = 21, more than 1 month = 30).

The processed training set has 300 rows: 166 delayed and 134 not delayed.

## Project structure

```
aware/
├── Data/                    datasets (raw and processed)
├── Graphs/                  generated charts
├── model/                   saved pipelines (.pkl)
├── Preprocessing.py         cleans data and builds the target
├── Analysis.py              exploratory analysis and charts
├── Logestic_Regression.py   trains and evaluates Logistic Regression
├── Random_Forest.py         trains and evaluates Random Forest, plots feature importance
├── dashbord.py              CustomTkinter desktop app
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/<your-username>/aware.git
cd aware
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to run

Run everything from the repo root, in this order:

```bash
python Preprocessing.py          # creates Data/processed_dataset.csv
python Analysis.py               # creates the charts in Graphs/
python Logestic_Regression.py    # trains and saves model/prediction_logestic_regression.pkl
python Random_Forest.py          # trains, saves the model, creates Graphs/Feature_Importance.png
python dashbord.py               # opens the dashboard
```

## Models

Both models are scikit-learn `Pipeline`s: a `ColumnTransformer` (one-hot encoding for categorical columns, standard scaling for numeric ones) followed by the classifier. Data is split 80/20 with `random_state=42`.

| Model | Test accuracy | 5-fold CV (mean) |
|---|---|---|
| Logistic Regression (default settings) | ~0.88 | ~0.90 |
| Random Forest (300 trees, max depth 3) | ~0.87 | ~0.90 |

Random Forest results vary slightly between runs because no random seed is set for the model.

## Analysis highlights

Charts below come from the real dataset (`Analysis.py`) and the Random Forest model.

![Reports by category](Graphs/Pipe_Chart_Categary.png)
![Reports by locality](Graphs/Bar_Graph_Areas.png)
![Distribution of issue age](Graphs/Bar_Graph_IssueAge.png)
![Report submission time](Graphs/Histogram_Time.png)
![Random Forest feature importance](Graphs/Feature_Importance.png)

In the real data, cleanliness (32.1%) and infrastructure (28.6%) are the most reported categories, Civil Lines and Jamalpur have the most reports, and most reports are submitted between 6 PM and midnight.

In the Random Forest, **approximate issue age** is the most important feature, followed by the infrastructure and cleanliness categories.

## Dashboard

`dashbord.py` offers two model screens (Logistic Regression and Random Forest) and a Graphs screen. On a model screen you select category, subcategory, locality and issue age, then press **Predict Delay Risk** to get the model's delay probability as a percentage.

## Limitations

Please read these before relying on any number above.

- **The models are trained on synthetic data.** The real dataset has only 27 reports, which is far too small to train or fairly evaluate a model. The ~0.90 accuracy reflects how well the models learn the synthetic data and the labelling rule, not how well they would predict real-world delays.
- **Issue age feeds the target.** The delay label is computed partly from the approximate issue age, and issue age is also an input feature. This is why it dominates the feature importance, and it likely inflates accuracy.
- **Small, local scope.** All reports are from Aligarh, so the model should not be applied to other cities.
- **Approximate inputs.** Issue age is a user-selected range converted to a single number of days.
- **Pickle files** can break across scikit-learn versions, and should only be loaded from sources you trust. Re-run the training scripts to regenerate them.

## Future work

- Collect more real reports and validate the models on them
- Define the target without depending on the issue age input
- Add precision, recall and a confusion matrix, since accuracy alone hides class errors
- Add an ordinal or regression model that predicts days to resolution

## Tech stack

Python, pandas, scikit-learn, matplotlib, seaborn, joblib, CustomTkinter, Pillow

## License

Add a license of your choice (MIT is a common default).
