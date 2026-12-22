"""Question 2: compare three PVOD forecasts on the question-1 protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from io import StringIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
EXPERT = ROOT / "packages" / "energy-expert"
sys.path.insert(0, str(EXPERT))
sys.path.insert(0, str(EXPERT / "examples"))

from eneygyexpert.backtesting import rolling_cross_validate
from eneygyexpert.data import ForecastData, ForecastWindow, KEY_COLUMNS
from eneygyexpert.pipeline import automatic_window_count
from eneygyexpert.test_rolling import rolling_test_forecast
from eneygyexpert.window_models import ModelCapabilities
from pvod_split_pipeline import load_station

H = 96
NWP_COLUMNS = ("nwp_globalirrad", "nwp_directirrad", "nwp_temperature")
MODELS = ("SeasonalNaive", "AutoRidge", "NWP-Ridge")
ALPHAS = (0.1, 1.0, 10.0, 100.0)
COLORS = ("#D18B26", "#5674A5", "#138477")
KEYS = ["unique_id", "origin", "ds", "lead"]
Q1_FILES = ("selection.json", "validation_SeasonalNaive.csv", "validation_AutoRidge.csv",
            "test_comparison_forecasts.csv", "validation_scores.csv", "test_comparison_scores.csv")


def load_station_matching_q1(path: Path) -> pd.DataFrame:
    """Resolve duplicate timestamps in the same way as the archived Q1 run.

    The source has two distinct records at 2019-01-01 01:15. Q1's archived
    MASE confirms that the later row in the raw CSV was retained. Resolve
    duplicates in input order before calling the upstream loader, whose
    default sort of identical timestamps is not stable across environments.
    Read as text to preserve the original numeric representations.
    """
    raw = pd.read_csv(path, dtype=str)
    timestamps = pd.to_datetime(raw.date_time)
    unique = raw.loc[~timestamps.duplicated(keep="last")]
    return load_station(StringIO(unique.to_csv(index=False)))


def nwp_features(rows: pd.DataFrame) -> np.ndarray:
    """Only use archived/future NWP fields and the known target timestamp."""
    g = rows.nwp_globalirrad.to_numpy(dtype=float) / 1000.0
    direct = rows.nwp_directirrad.to_numpy(dtype=float) / 1000.0
    temperature = (rows.nwp_temperature.to_numpy(dtype=float) - 20.0) / 10.0
    hour = rows.ds.dt.hour + rows.ds.dt.minute / 60.0
    phase = 2 * np.pi * hour.to_numpy() / 24.0
    return np.column_stack((g, direct, g**2, g * temperature,
                            g * np.sin(phase), g * np.cos(phase)))


class NwpRidgeWindowModel:
    """Pooled physical-feature ridge, with parameters frozen within each split."""

    capabilities = ModelCapabilities(
        uses_future_covariates=True,
        requires_future_covariates_in_history=True,
        required_future_covariate_cols=NWP_COLUMNS,
    )

    def __init__(self, alpha: float, alias: str = "NWP-Ridge", estimator=None):
        self.alpha = alpha
        self.alias = alias
        self.estimator = estimator

    def fit_frozen(self, window: ForecastWindow, freq: str):
        # Scaling and regression use historical rows only. With no intercept,
        # zero global/direct irradiance gives zero predicted power.
        estimator = make_pipeline(
            StandardScaler(with_mean=False),
            Ridge(alpha=self.alpha, fit_intercept=False),
        )
        estimator.fit(nwp_features(window.history), window.history.y.to_numpy())
        return NwpRidgeWindowModel(self.alpha, self.alias, estimator)

    def forecast(self, window: ForecastWindow, freq: str) -> pd.DataFrame:
        fitted = self if self.estimator is not None else self.fit_frozen(window, freq)
        future = window.future_covariates
        result = future.loc[:, list(KEY_COLUMNS)].copy()
        result[self.alias] = np.maximum(0.0, fitted.estimator.predict(nwp_features(future)))
        return result


def forecast_data(frame: pd.DataFrame) -> ForecastData:
    """Keep observed weather out of the model's input contract."""
    return ForecastData(
        frame, "15min", historical_covariate_cols=NWP_COLUMNS,
        future_covariate_cols=NWP_COLUMNS,
        future_covariates=frame.loc[:, [*KEY_COLUMNS, *NWP_COLUMNS]],
    )


def load_baselines(q1: Path, split: str) -> pd.DataFrame:
    if split == "validation":
        rows = pd.concat([pd.read_csv(q1 / f"validation_{model}.csv")
                          for model in MODELS[:2]], ignore_index=True)
    else:
        rows = pd.read_csv(q1 / "test_comparison_forecasts.csv")
        rows = rows.loc[rows.model.isin(MODELS[:2])].copy()
    for col in ("ds", "origin"):
        rows[col] = pd.to_datetime(rows[col])
    return rows


def expected_keys(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    size = (end - start) // pd.Timedelta(minutes=15) + 1
    rows = frame.loc[frame.ds.between(start, end)].iloc[:(size // H) * H]
    keys = rows.loc[:, ["unique_id", "ds", "y"]].reset_index(drop=True)
    keys["lead"] = np.tile(np.arange(1, H + 1, dtype=np.int64), len(keys) // H)
    keys["origin"] = keys.ds - pd.to_timedelta(keys.lead * 15, unit="min")
    return keys


def combine_forecasts(baselines, new, frame, start, end) -> pd.DataFrame:
    forecasts = pd.concat([baselines, new], ignore_index=True)
    if set(forecasts.model) != set(MODELS):
        raise ValueError("Unexpected or missing forecast method")
    expected = expected_keys(frame, start, end).sort_values(KEYS).reset_index(drop=True)
    for model in MODELS:
        actual = forecasts.loc[forecasts.model == model, [*KEYS, "y"]]
        actual = actual.sort_values(KEYS).reset_index(drop=True)
        if len(actual) != len(expected) or not actual[KEYS].eq(expected[KEYS]).to_numpy().all():
            raise ValueError(f"{model}: rolling forecast keys differ from question 1")
        if not np.allclose(actual.y, expected.y, atol=1e-10, rtol=0):
            raise ValueError(f"{model}: targets differ from station00.csv")
    if not np.isfinite(forecasts.y_pred).all():
        raise ValueError("Non-finite predictions")
    previous = frame.set_index("ds").y
    naive = forecasts.loc[forecasts.model == "SeasonalNaive"]
    if not np.allclose(naive.y_pred, previous.loc[naive.ds - pd.Timedelta(days=1)],
                       atol=1e-10, rtol=0):
        raise ValueError("Archived SeasonalNaive forecasts differ from the lag-96 rule")
    forecasts["absolute_error"] = (forecasts.y_pred - forecasts.y).abs()
    forecasts["squared_error"] = (forecasts.y_pred - forecasts.y)**2
    return forecasts.sort_values(["origin", "model", "lead"]).reset_index(drop=True)


def window_scores(predictions: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the upstream origin-specific seasonal MASE denominator."""
    scores = predictions.groupby(["origin", "model"], as_index=False).agg(
        mae=("absolute_error", "mean"), mse=("squared_error", "mean"),
        n_points=("y", "size"),
    )
    past = frame.set_index("ds").y
    scale = past.diff(H).abs().expanding().mean()
    scores["scale"] = scores.origin.map(scale)
    if not (scores.scale > 0).all() or not (scores.n_points == H).all():
        raise ValueError("Invalid MASE denominator or window length")
    scores["rmse"] = np.sqrt(scores.pop("mse"))
    scores["mase"] = scores.mae / scores.scale
    return scores


def aggregate(scores: pd.DataFrame) -> pd.DataFrame:
    result = scores.assign(mse=scores.rmse**2).groupby("model", as_index=False).agg(
        n_windows=("origin", "nunique"), n_points=("n_points", "sum"),
        mae=("mae", "mean"), mse=("mse", "mean"), mase=("mase", "mean"),
    )
    result["rmse"] = np.sqrt(result.pop("mse"))
    return result[["model", "n_windows", "n_points", "mae", "rmse", "mase"]].sort_values("mae")


def weather_stats(frame: pd.DataFrame, origins) -> pd.DataFrame:
    """Retrospective scenario diagnostics using current and two prior 24h totals."""
    radiation = frame.set_index("ds").lmd_totalirrad
    totals = radiation.rolling(H, min_periods=H).sum() * 0.25
    day = pd.Timedelta(days=1)
    records = []
    for origin in origins:
        # The target horizon ends one day after origin; the other two totals
        # end at origin and one day before origin, respectively.
        values = totals.reindex([origin - day, origin, origin + day]).to_numpy()
        if not np.isfinite(values).all() or values.mean() <= 0 or values[1] <= 0:
            raise ValueError(f"Invalid irradiance totals at {origin}")
        records.append({"origin": origin, "irradiance_d_minus_2": values[0],
                        "irradiance_d_minus_1": values[1], "irradiance_d": values[2],
                        "cv3": float(values.std(ddof=0) / values.mean()),
                        "relative_change": float(abs(values[2] - values[1]) / values[1])})
    return pd.DataFrame(records)


def scenario_labels(frame: pd.DataFrame, train_end: pd.Timestamp, origins):
    # Full training-only 24h blocks, right-aligned to training end, require
    # three complete days for the CV. No validation or test values set cutoffs.
    first_origin = frame.ds.iloc[0] + pd.Timedelta(minutes=15 * (2 * H - 1))
    reference_origins = pd.date_range(train_end - pd.Timedelta(days=1),
                                     first_origin, freq="-1D")[::-1]
    reference = weather_stats(frame, reference_origins)
    stable_cutoff = float(reference.cv3.quantile(0.25))
    change_cutoff = float(reference.relative_change.quantile(0.90))
    scenarios = weather_stats(frame, origins)
    scenarios["scenario"] = np.select(
        [scenarios.relative_change >= change_cutoff, scenarios.cv3 <= stable_cutoff],
        ["S2 abrupt", "S1 stable"], default="Other",
    )
    return scenarios, reference, stable_cutoff, change_cutoff


def scenario_comparison(scores: pd.DataFrame, scenarios: pd.DataFrame) -> pd.DataFrame:
    labeled = scores.merge(scenarios[["origin", "scenario"]], on="origin", validate="many_to_one")
    all_scores = aggregate(scores).assign(scenario="All")
    tables = [all_scores]
    for label, group in labeled.groupby("scenario", sort=True):
        tables.append(aggregate(group).assign(scenario=label))
    return pd.concat(tables, ignore_index=True)[["scenario", "model", "n_windows", "n_points",
                                               "mae", "rmse", "mase"]]


def lead_comparison(forecasts: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    rows = forecasts.merge(frame[["ds", "lmd_totalirrad"]], on="ds", validate="many_to_one")
    rows["lead_band"] = pd.cut(rows.lead, [0, 24, 48, 72, 96],
                               labels=["0-6h", "6-12h", "12-18h", "18-24h"])
    rows["daylight"] = rows.lmd_totalirrad > 0
    result = rows.groupby(["lead_band", "model"], observed=True).agg(
        n_points=("y", "size"), daylight_points=("daylight", "sum"),
        mae=("absolute_error", "mean"), mse=("squared_error", "mean"),
    ).reset_index()
    daytime = rows.loc[rows.daylight].groupby(["lead_band", "model"], observed=True).absolute_error.mean()
    result = result.merge(daytime.rename("daylight_mae").reset_index(),
                          on=["lead_band", "model"], how="left")
    result["rmse"] = np.sqrt(result.pop("mse"))
    return result


def worst_case(forecasts: pd.DataFrame, scores: pd.DataFrame, frame: pd.DataFrame):
    origin = scores.groupby("origin").mae.mean().idxmax()
    case_scores = scores.loc[scores.origin == origin].copy()
    case_predictions = forecasts.loc[forecasts.origin == origin]
    biases = (case_predictions.y_pred - case_predictions.y).groupby(case_predictions.model).mean()
    case_scores["mean_bias"] = case_scores.model.map(biases)
    points = case_predictions.pivot(index="ds", columns="model", values="y_pred")
    weather = frame.set_index("ds")
    points = points.join(weather[["y", "lmd_totalirrad", "nwp_globalirrad", "nwp_temperature", "lmd_temperature"]])
    points["previous_lmd_totalirrad"] = weather.lmd_totalirrad.loc[points.index - pd.Timedelta(days=1)].to_numpy()
    return origin, case_scores, points.reset_index()


def make_plots(scenarios: pd.DataFrame, leads: pd.DataFrame, case: pd.DataFrame, output: Path):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 180, "axes.grid": True, "grid.alpha": 0.2})

    groups = [s for s in ("All", "S1 stable", "S2 abrupt") if s in set(scenarios.scenario)]
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(8.7, 4.6), layout="constrained")
    for i, (model, color) in enumerate(zip(MODELS, COLORS)):
        values = scenarios.loc[scenarios.model == model].set_index("scenario").mae.reindex(groups)
        bars = ax.bar(x + (i - 1) * 0.23, values, width=0.22, color=color, label=model)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    counts = scenarios.groupby("scenario").n_windows.first()
    ax.set_xticks(x, [f"{g}\n({counts[g]} windows)" for g in groups])
    ax.set_ylabel("MAE (original power unit)")
    ax.set_title("Test error by weather scenario", loc="left", weight="bold")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.set_ylim(0, scenarios.mae.max() * 1.27)
    ax.grid(False, axis="x")
    ax.set_axisbelow(True)
    fig.savefig(output / "scenario_mae.png")
    plt.close(fig)

    bands = ["0-6h", "6-12h", "12-18h", "18-24h"]
    fig, ax = plt.subplots(figsize=(8.7, 4.6), layout="constrained")
    for model, color in zip(MODELS, COLORS):
        data = leads.loc[leads.model == model].set_index("lead_band").reindex(bands)
        ax.plot(bands, data.mae, marker="o", lw=2, color=color, label=model)
    ax.set_ylabel("MAE (original power unit)")
    ax.set_xlabel("Hours after 17:30 origin (quarter-hour steps)")
    ax.set_title("Error by lead time", loc="left", weight="bold")
    ax.legend(frameon=False)
    fig.savefig(output / "lead_mae.png")
    plt.close(fig)

    fig, (power, radiation) = plt.subplots(2, 1, figsize=(10, 6.8), sharex=True, layout="constrained")
    power.plot(case.ds, case.y, label="Observed power", color="#202731", lw=2.4)
    for model, color in zip(MODELS, COLORS):
        power.plot(case.ds, case[model], label=model, color=color, lw=1.7)
    power.set_title("Largest mean window error across the three methods", loc="left", weight="bold")
    power.set_ylabel("Power (original unit)")
    power.legend(ncol=2, frameon=False, loc="upper left")
    radiation.plot(case.ds, case.lmd_totalirrad, label="Observed irradiance", color="#202731", lw=2.2)
    radiation.plot(case.ds, case.nwp_globalirrad, label="NWP irradiance", color=COLORS[2], lw=1.8)
    radiation.plot(case.ds, case.previous_lmd_totalirrad, label="Previous 24h (shifted)", color=COLORS[0], ls="--", lw=1.6)
    radiation.set_ylabel("Irradiance (original unit)")
    radiation.set_xlabel("Timestamp in station00.csv")
    radiation.legend(frameon=False, loc="upper right", fontsize=9)
    radiation.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    fig.savefig(output / "worst_case.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--station", type=Path, default=EXPERT / "dataset" / "PVOD" / "station00.csv")
    parser.add_argument("--q1-results", type=Path, default=ROOT / "hw3" / "q1_repro" / "results")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    frame = load_station_matching_q1(args.station)
    frame["unique_id"] = "PVOD"
    with (args.q1_results / "selection.json").open(encoding="utf-8") as file:
        selection = json.load(file)
    boundaries = {k: pd.Timestamp(v) for k, v in selection["boundaries"].items()}
    train_n = int(len(frame) * 0.6)
    validation_end_n = train_n + int(len(frame) * 0.2)
    expected = dict(train_end=frame.ds.iloc[train_n - 1], validation_start=frame.ds.iloc[train_n],
                    validation_end=frame.ds.iloc[validation_end_n - 1], test_start=frame.ds.iloc[validation_end_n],
                    test_end=frame.ds.iloc[-1])
    if expected != boundaries:
        raise ValueError("Data split differs from question 1")

    # Use the same training-only inner-window count as the question-1 workflow.
    train = frame.iloc[:train_n]
    inner_count = automatic_window_count(len(train), H, H, 672)
    if inner_count != selection["inner_n_windows"]:
        raise ValueError("Inner window count differs from question 1")
    candidates = [NwpRidgeWindowModel(alpha, f"NWP-Ridge-alpha-{alpha:g}") for alpha in ALPHAS]
    print(f"Tuning NWP-Ridge on {inner_count} train-only windows...", flush=True)
    tuning = rolling_cross_validate(
        forecast_data(train), candidates, validation_start=train.ds.iloc[0],
        validation_end=boundaries["train_end"], h=H, n_windows=inner_count,
        step_size=H, seasonality=H,
    )
    if not tuning.failures.empty or len(tuning.summary) != len(candidates):
        raise RuntimeError(f"Inner tuning failed: {tuning.failures}")
    best_alias = tuning.best_model("mae")
    alpha = next(model.alpha for model in candidates if model.alias == best_alias)
    tuning.summary.assign(alpha=tuning.summary.model.map({m.alias: m.alpha for m in candidates})).to_csv(
        args.output / "tuning_scores.csv", index=False)
    model = NwpRidgeWindowModel(alpha)
    data = forecast_data(frame)

    results = {}
    for split, start, end in (
        ("validation", boundaries["validation_start"], boundaries["validation_end"]),
        ("test", boundaries["test_start"], boundaries["test_end"]),
    ):
        new = rolling_test_forecast(data, model, test_start=start, test_end=end, h=H,
                                    step_size=H, seasonality=H, full_fit_history=True)
        forecasts = combine_forecasts(load_baselines(args.q1_results, split), new.forecasts,
                                      frame, start, end)
        scores = window_scores(forecasts, frame)
        overall = aggregate(scores)
        # Cross-check archived baseline errors and all NWP scores against the
        # same upstream implementation, including origin-specific MASE.
        for baseline in MODELS[:2]:
            source_file = "validation_scores.csv" if split == "validation" else "test_comparison_scores.csv"
            archived = pd.read_csv(args.q1_results / source_file).set_index("model").loc[baseline]
            measured = overall.set_index("model").loc[baseline]
            if not np.allclose(measured[["mae", "rmse", "mase"]].to_numpy(dtype=float),
                               archived[["mae", "rmse", "mean_mase"]].to_numpy(dtype=float),
                               atol=1e-10, rtol=1e-10):
                raise ValueError(f"{split}: archived metrics differ for {baseline}")
        measured = overall.set_index("model").loc[model.alias]
        upstream = new.summary.iloc[0]
        if not np.allclose(measured[["mae", "rmse", "mase"]].to_numpy(dtype=float),
                           upstream[["mae", "rmse", "mean_mase"]].to_numpy(dtype=float),
                           atol=1e-10, rtol=1e-10):
            raise ValueError(f"{split}: NWP-Ridge metrics differ from upstream")
        overall.to_csv(args.output / f"{split}_scores.csv", index=False)
        forecasts.to_csv(args.output / f"{split}_forecasts.csv", index=False)
        results[split] = (forecasts, scores, overall)

    forecasts, scores, test_overall = results["test"]
    scenarios, reference, stable, change = scenario_labels(frame, boundaries["train_end"], scores.origin.unique())
    scenario_summary = scenario_comparison(scores, scenarios)
    if not {"S1 stable", "S2 abrupt"} <= set(scenario_summary.scenario):
        raise ValueError("Both predefined weather scenarios need test windows")
    leads = lead_comparison(forecasts, frame)
    origin, case_scores, case = worst_case(forecasts, scores, frame)
    scenarios.to_csv(args.output / "test_scenarios.csv", index=False)
    reference.to_csv(args.output / "training_weather_reference.csv", index=False)
    scores.merge(scenarios, on="origin", validate="many_to_one").to_csv(args.output / "test_window_scores.csv", index=False)
    scenario_summary.to_csv(args.output / "scenario_scores.csv", index=False)
    leads.to_csv(args.output / "lead_scores.csv", index=False)
    case_scores.to_csv(args.output / "worst_case_scores.csv", index=False)
    case.to_csv(args.output / "worst_case_points.csv", index=False)
    make_plots(scenario_summary, leads, case, args.output)

    info = {
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__, "matplotlib": matplotlib.__version__,
        "duplicate_timestamp_policy": "keep last source row before upstream grid cleanup",
        "station_sha256": hashlib.sha256(args.station.read_bytes()).hexdigest(),
        "q1_archive_sha256": {name: hashlib.sha256((args.q1_results / name).read_bytes()).hexdigest()
                              for name in Q1_FILES},
        "data_rows": len(frame), "train_rows": len(train), "h": H, "step": H,
        "boundaries": {k: v.isoformat() for k, v in boundaries.items()},
        "inner_windows": inner_count, "alpha_grid": ALPHAS, "selected_alpha": alpha,
        "validation_winner": results["validation"][2].iloc[0].model,
        "scenario_train_windows": len(reference), "stable_cv_p25": stable,
        "abrupt_change_p90": change, "nighttime_included": True,
        "case_origin": origin.isoformat(), "case_mean_mae": float(case_scores.mae.mean()),
    }
    (args.output / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("Validation:\n", results["validation"][2].to_string(index=False))
    print("Test:\n", test_overall.to_string(index=False))
    print("Scenarios:\n", scenario_summary.to_string(index=False))
    print(f"Selected alpha: {alpha}; largest-error origin: {origin}; reports: {args.output}")


if __name__ == "__main__":
    main()
