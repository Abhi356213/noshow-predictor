# No-Show Predictor

Predicting which medical appointments will be missed, built end to end the way a real ML system would be: exploration, features, a tracked model, an API, Docker and tests.

About 1 in 5 appointments in this dataset is a no-show. Each one is an empty provider slot that another patient could have used. If a clinic knew which upcoming visits were high-risk, staff could call those patients first or double-book carefully.

> Status: exploration (Part 3) and features with a time-based split (Part 4) done. Model, API and Docker are in progress.

## Data

[Medical Appointment No Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments) by Joni Hoppen (Kaggle, CC BY-NC-SA 4.0). Public appointment records from Vitória, Brazil, April–June 2016.

The data isn't included in this repo. To run the notebooks, download the CSV from Kaggle and put it at `data/KaggleV2-May-2016.csv`.

## What the exploration found

Notebook: [`notebooks/01_explore.ipynb`](notebooks/01_explore.ipynb)

**The basics.** 110,527 appointments, 62,299 patients, about 6 weeks of data (2016-04-29 to 2016-06-08). No missing values. 20.2% of appointments were missed.

**Lead time is the strongest pattern so far.** Same-day appointments are almost never missed (4.6%). The no-show rate climbs as the gap between booking and appointment grows, reaching about 33% for appointments booked a month or more ahead.

**SMS reminders look harmful at first, but they aren't.** Patients who got an SMS missed 27.6% of appointments vs 16.7% for those who didn't. That's backwards from what you'd expect. The catch: SMS was only sent for appointments booked days in advance, which are missed more often anyway, and same-day patients never got one. Comparing within the same lead-time range, patients with an SMS missed *less* in every group, for example 28.1% vs 33.8% at 8–14 days and 30.2% vs 37.5% at 31+ days. The overall number was confounded by lead time. (This is an observational dataset, so it's consistent with SMS helping, not proof.)

**Many patients come back.** 24,379 patients (39%) have two or more appointments. A random train/test split would let the model see the same patient in both sets and look better than it really is. So the model will be trained on earlier weeks and tested on later weeks, and any "past no-shows" feature will only use appointments before the one being predicted.

**Data errors to clean.** 5 appointments were booked after they happened (negative lead time) and 1 patient has age -1. These get removed in the feature step.

## Features and time-based split

Code: [`src/noshow_predictor/features.py`](src/noshow_predictor/features.py) · Checks: [`notebooks/02_features.ipynb`](notebooks/02_features.ipynb)

All cleaning and feature steps live in one Python module, so training and the future API prepare data the same way (no training/serving skew).

- **Cleaning.** Removed the 6 impossible rows (5 negative lead times, 1 negative age). 110,521 appointments remain.
- **13 features:** age, gender, welfare program, 4 health flags, SMS, lead days, appointment weekday, booking hour, past visits and past no-shows.
- **Past behaviour, without leakage.** `prior_noshows` counts a patient's misses on earlier days only. Patients with no past misses miss 19.2% of appointments; with 3 or more, 39.9%.
- **Time-based split.** Train on appointments before 2016-05-25 (71,369 rows), test on 2016-05-25 onward (39,152 rows, 35.4%). The model is tested the way it would be used: learn from the past, predict the future. No-show rate: 21.0% train, 18.6% test.

## Architecture

Solid arrows are code that exists today. Dashed arrows are planned (see the [roadmap](#roadmap)).

![Architecture: the Kaggle CSV feeds the EDA notebook and features.py, which are built. Training with XGBoost, MLflow tracking and a FastAPI prediction API in Docker are planned, along with a patient history source that is still undecided.](docs/architecture.svg)

Two parts of the API design are still open: how it loads the trained model, and where it gets a patient's past visits and no-shows. A single request doesn't contain that history, and 2 of the 13 features depend on it.

### When the API gets a bad request (planned)

The API isn't built yet; this is the intended behaviour. A request with an impossible value, such as age -1, is rejected with a 422 that names the field and the reason. The prediction code never runs.

![Sequence: the client sends age -1, FastAPI validates the body with Pydantic, validation fails, and the client gets a 422 with the error detail. The predict handler is never called.](docs/bad-request.svg)

## Run it yourself

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Abhi356213/noshow-predictor.git
cd noshow-predictor
uv sync                      # installs the exact package versions from uv.lock
# download the CSV from Kaggle into data/
```

Then open `notebooks/01_explore.ipynb` (exploration) or `notebooks/02_features.ipynb` (features and split) in VS Code or Jupyter and choose the project's `.venv` kernel.

## Roadmap

- [x] Exploratory analysis
- [x] Feature engineering with a time-based split
- [ ] XGBoost model, tracked in MLflow
- [ ] FastAPI prediction endpoint
- [ ] Docker
- [ ] Tests and GitHub Actions CI
