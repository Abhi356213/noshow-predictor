"""Prepare appointment data for the no-show model.
Training and the API use the same preparation steps."""

from pathlib import Path
import pandas as pd

# Rename CSV columns for consistent names and correct spelling
RENAME = {
    "PatientId": "patient_id",
    "AppointmentID": "appointment_id",
    "Gender": "gender",
    "ScheduledDay": "scheduled_day",
    "AppointmentDay": "appointment_day",
    "Age": "age",
    "Neighbourhood": "neighbourhood",
    "Scholarship": "scholarship",
    "Hipertension": "hypertension",
    "Diabetes": "diabetes",
    "Alcoholism": "alcoholism",
    "Handcap": "handicap",
    "SMS_received": "sms_received",
    "No-show": "no_show",
}

# The patient facts the model uses, always in this order
FEATURES = [
    "age",
    "is_female",
    "scholarship",
    "hypertension",
    "diabetes",
    "alcoholism",
    "handicap",
    "sms_received",
    "lead_days",
    "appt_weekday",
    "scheduled_hour",
    "prior_visits",
    "prior_noshows",
]

# What the model predicts: 1 = missed, 0 = attended
TARGET = "no_show"


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the Kaggle CSV and fix names and types."""
    df = pd.read_csv(path)                                     # open the file
    df = df.rename(columns=RENAME)                             # fix names
    df["no_show"] = (df["no_show"] == "Yes").astype(int)      # Yes -> 1, No -> 0
    df["scheduled_day"] = pd.to_datetime(df["scheduled_day"])       # text -> date
    df["appointment_day"] = pd.to_datetime(df["appointment_day"])   # text -> date
    return df


def _lead_days(df: pd.DataFrame) -> pd.Series:
    """Calendar days between booking and appointment."""
    return (
        df["appointment_day"].dt.normalize()   # visit date
        - df["scheduled_day"].dt.normalize()   # minus booking date
    ).dt.days


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop impossible rows: negative lead time or negative age."""
    keep = (_lead_days(df) >= 0) & (df["age"] >= 0)   # True = sensible row
    return df[keep].reset_index(drop=True)


def _add_patient_history(df: pd.DataFrame) -> pd.DataFrame:
    """Count each patient's visits and no-shows on EARLIER days."""
    daily = (
        df.groupby(["patient_id", "appointment_day"])["no_show"]   # per patient, per day
        .agg(visits="size", misses="sum")
        .reset_index()
        .sort_values(["patient_id", "appointment_day"])            # oldest first
    )
    by_patient = daily.groupby("patient_id")                       # each patient separately

    # running total minus today = earlier days only
    daily["prior_visits"] = by_patient["visits"].cumsum() - daily["visits"]
    daily["prior_noshows"] = by_patient["misses"].cumsum() - daily["misses"]

    history = daily[["patient_id", "appointment_day", "prior_visits", "prior_noshows"]]
    return df.merge(history, on=["patient_id", "appointment_day"], how="left")

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create every column in FEATURES."""
    df = df.copy()                                    # don't change the original
    df["lead_days"] = _lead_days(df)                  # days booked ahead
    df["is_female"] = (df["gender"] == "F").astype(int)        # F -> 1, M -> 0
    df["appt_weekday"] = df["appointment_day"].dt.dayofweek   # 0 = Monday
    df["scheduled_hour"] = df["scheduled_day"].dt.hour        # hour booked (UTC)
    df = _add_patient_history(df)                     # past visits and misses
    return df

def time_split(df: pd.DataFrame, cutoff: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Before cutoff = train; on or after = test."""
    cutoff_ts = pd.Timestamp(cutoff, tz="UTC")        # match the data's time zone
    train = df[df["appointment_day"] < cutoff_ts].reset_index(drop=True)    # the past
    test = df[df["appointment_day"] >= cutoff_ts].reset_index(drop=True)   # the "future"
    return train, test                                # two tables back