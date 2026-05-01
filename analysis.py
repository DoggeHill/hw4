import os
from collections import Counter
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
import holidays
from astral import LocationInfo
from astral.sun import sun
import matplotlib.pyplot as plt
import seaborn as sns


DATA_FILE = "cyclodetectors.csv"
FIG_DIR = "figures"
TIMEZONE = "Europe/Prague"


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["EndOfInterval"] = pd.to_datetime(df["EndOfInterval"], format="%d.%m.%Y %H:%M")
    df["cyclists_total"] = (
        df["FirstDirection_Cyclists"] + df["SecondDirection_Cyclists"]
    )
    df["pedestrians_total"] = (
        df["FirstDirection_Pedestrians"] + df["SecondDirection_Pedestrians"]
    )
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour"] = df["EndOfInterval"].dt.hour
    df["weekday"] = df["EndOfInterval"].dt.weekday
    df["month"] = df["EndOfInterval"].dt.month
    df["day"] = df["EndOfInterval"].dt.day
    df["date"] = df["EndOfInterval"].dt.date
    df["is_weekend"] = df["weekday"].isin([5, 6]).astype(int)
    return df


def add_holiday_features(df: pd.DataFrame) -> pd.DataFrame:
    cz_holidays = holidays.Czechia()
    df = df.copy()
    df["is_holiday"] = df["date"].apply(lambda d: int(d in cz_holidays))
    return df


def add_daylight_feature(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_daylight"] = False

    coords_by_loc = {
        loc: (group["Latitude"].iloc[0], group["Longitude"].iloc[0])
        for loc, group in df.groupby("LocationId")
    }
    for loc, (lat, lon) in coords_by_loc.items():
        location_info = LocationInfo(name=str(loc), region="Brno", timezone=TIMEZONE, latitude=lat, longitude=lon)
        subset = df[df["LocationId"] == loc].copy()
        unique_dates = subset["date"].unique()
        sunrise_sunset = {}
        for date in unique_dates:
            s = sun(location_info.observer, date=date, tzinfo=TIMEZONE)
            sunrise_sunset[date] = (s["sunrise"].time(), s["sunset"].time())

        daylight = []
        for _, row in subset.iterrows():
            sunrise, sunset = sunrise_sunset[row["date"]]
            current_time = row["EndOfInterval"].time()
            daylight.append(int(sunrise <= current_time <= sunset))

        df.loc[subset.index, "is_daylight"] = pd.Series(daylight, index=subset.index, dtype=bool)
    return df


def prepare_features(df: pd.DataFrame):
    feature_cols = [
        "LocationId",
        "hour",
        "weekday",
        "month",
        "is_weekend",
        "is_holiday",
        "is_daylight",
        "Latitude",
        "Longitude",
        "pedestrians_total",
    ]
    X = df[feature_cols]
    y = df["cyclists_total"]
    encoder = OrdinalEncoder(dtype=int)
    X = X.copy()
    X["LocationId"] = encoder.fit_transform(X[["LocationId"]])
    return X, y, encoder


def train_and_evaluate(X: pd.DataFrame, y: pd.Series):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        max_depth=12,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2 = r2_score(y_test, y_pred)
    print(f"Test RMSE: {rmse:.2f}")
    print(f"Test R^2: {r2:.3f}")

    results = permutation_importance(
        model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1
    )
    feature_importances = pd.DataFrame(
        {"feature": X.columns, "importance": results.importances_mean}
    ).sort_values("importance", ascending=False)
    print("\nPermutation importance")
    print(feature_importances)
    return model, feature_importances, X_test, y_test, y_pred


def plot_feature_importance(feature_importances: pd.DataFrame):
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.figure(figsize=(10, 5))
    sns.barplot(
        data=feature_importances,
        x="importance",
        y="feature",
        palette="viridis",
    )
    plt.title("Permutation Feature Importance")
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "feature_importance.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved feature importance plot to {path}")


def plot_patterns(df: pd.DataFrame):
    os.makedirs(FIG_DIR, exist_ok=True)
    location_counts = df["LocationId"].value_counts()
    best_location = location_counts.idxmax()
    subset = df[df["LocationId"] == best_location]
    title_loc = f"LocationId={best_location} ({len(subset)} rows)"

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    hourly = subset.groupby("hour")["cyclists_total"].mean().reset_index()
    sns.lineplot(data=hourly, x="hour", y="cyclists_total", ax=axes[0])
    axes[0].set_title(f"Average cyclists by hour — {title_loc}")
    axes[0].set_ylabel("Average cyclists")

    weekday_order = list(range(7))
    weekly = subset.groupby("weekday")["cyclists_total"].mean().reset_index()
    sns.barplot(
        data=weekly, x="weekday", y="cyclists_total", order=weekday_order, ax=axes[1]
    )
    axes[1].set_title(f"Average cyclists by weekday — {title_loc}")
    axes[1].set_ylabel("Average cyclists")
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "location_time_patterns.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved location-time patterns plot to {path}")

    holiday_summary = subset.groupby("is_holiday")["cyclists_total"].mean().reset_index()
    plt.figure(figsize=(6, 4))
    sns.barplot(data=holiday_summary, x="is_holiday", y="cyclists_total", palette="magma")
    plt.title(f"Holiday effect on cyclists — {title_loc}")
    plt.xlabel("Holiday")
    plt.ylabel("Average cyclists")
    path = os.path.join(FIG_DIR, "holiday_effect.png")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    print(f"Saved holiday effect plot to {path}")


def main():
    df = load_data(DATA_FILE)
    print(f"Loaded {len(df)} rows")
    df = add_time_features(df)
    df = add_holiday_features(df)
    df = add_daylight_feature(df)
    X, y, encoder = prepare_features(df)
    model, feature_importances, X_test, y_test, y_pred = train_and_evaluate(X, y)
    plot_feature_importance(feature_importances)
    plot_patterns(df)


if __name__ == "__main__":
    main()
