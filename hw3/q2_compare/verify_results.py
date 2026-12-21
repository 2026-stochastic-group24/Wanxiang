"""Independently verify the three archived PVOD methods and Q2 results."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
H = 96
MODELS = ("SeasonalNaive", "AutoRidge", "NWP-Ridge")
METRICS = ["mae", "rmse", "mase"]
WEATHER = ["irradiance_d_minus_2", "irradiance_d_minus_1", "irradiance_d", "cv3", "relative_change"]
Q1_FILES = {"selection.json", "validation_SeasonalNaive.csv", "validation_AutoRidge.csv",
            "test_comparison_forecasts.csv", "validation_scores.csv", "test_comparison_scores.csv"}


def verify_close(actual, expected, label: str) -> None:
    np.testing.assert_allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float),
                               rtol=1e-9, atol=1e-9, err_msg=label)


def verify_source(path: Path, expected: str) -> None:
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Input file SHA-256 differs from run_info.json: {path}")


def load_raw(path: Path) -> pd.DataFrame:
    """Independent chronological cleaning using the documented Q1 duplicate rule."""
    frame = pd.read_csv(path, parse_dates=["date_time"])
    frame = frame.sort_values("date_time", kind="stable").drop_duplicates("date_time", keep="last")
    gaps = frame.date_time.diff() > pd.Timedelta(minutes=15)
    if gaps.any():
        frame = frame.loc[frame.date_time >= frame.loc[gaps, "date_time"].iloc[-1]]
    frame = frame.set_index("date_time")
    grid = pd.date_range(frame.index[0], frame.index[-1], freq="15min")
    if not frame.index.equals(grid):
        raise ValueError("Station data is not a complete regular 15-minute grid")
    return frame


def feature_matrix(frame: pd.DataFrame) -> np.ndarray:
    g = frame.nwp_globalirrad.to_numpy() / 1000
    d = frame.nwp_directirrad.to_numpy() / 1000
    t = (frame.nwp_temperature.to_numpy() - 20) / 10
    angle = np.pi * (frame.index.hour.to_numpy() + frame.index.minute.to_numpy() / 60) / 12
    return np.stack((g, d, g*g, g*t, g*np.sin(angle), g*np.cos(angle)), axis=1)


def nwp_fit(features: np.ndarray, y: np.ndarray, n: int, alpha: float):
    """Independent normal-equation solution of the scaled, uncentered ridge fit."""
    scale = features[:n].std(axis=0)
    scale[scale == 0] = 1
    x = features[:n] / scale
    coef = np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), x.T @ y[:n])
    return coef, scale


def mase_scale(y: np.ndarray, origin: int) -> float:
    history = y[:origin+1]
    return float(np.abs(history[H:] - history[:-H]).mean())


def window_metrics(prediction: np.ndarray, target: np.ndarray, scale: float) -> np.ndarray:
    error = prediction - target
    mae = np.abs(error).mean()
    return np.array([mae, np.sqrt(np.square(error).mean()), mae / scale])


def aggregate(windows: pd.DataFrame) -> np.ndarray:
    return np.array([windows.mae.mean(), np.sqrt(np.square(windows.rmse).mean()), windows.mase.mean()])


def equivalent_autoridge_fit(y: np.ndarray, fit_size: int, alpha: float) -> float:
    """Arithmetic equivalent for the Q1 archive's daily/first-difference lag-96 fit."""
    daily = y[H:fit_size] - y[:fit_size-H]
    delta = np.diff(daily)
    z = (delta - delta.mean()) / delta.std()
    lagged = z[:-H]
    return float((lagged @ z[H:]) / (lagged @ lagged + alpha))


def equivalent_autoridge_predict(history: np.ndarray, coefficient: float) -> np.ndarray:
    daily = history[H:] - history[:-H]
    daily_forecast = daily[-1] + np.cumsum(coefficient * np.diff(daily)[-H:])
    return history[-H:] + daily_forecast


def weather_values(irradiance: np.ndarray, origin: int) -> np.ndarray:
    totals = np.array([irradiance[origin-2*H+1:origin-H+1].sum(),
                       irradiance[origin-H+1:origin+1].sum(),
                       irradiance[origin+1:origin+H+1].sum()]) / 4
    return np.r_[totals, totals.std() / totals.mean(), abs(totals[2] - totals[1]) / totals[1]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--station", type=Path,
                        default=ROOT / "packages/energy-expert/dataset/PVOD/station00.csv")
    parser.add_argument("--q1-results", type=Path, default=ROOT / "hw3/q1_repro/results")
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()

    info = json.loads((args.results / "run_info.json").read_text(encoding="utf-8"))
    if (info["h"] != H or info["step"] != H or info["nighttime_included"] is not True or
        set(info["q1_archive_sha256"]) != Q1_FILES or
        info["duplicate_timestamp_policy"] != "keep last source row before upstream grid cleanup"):
        raise ValueError("Unexpected evaluation protocol or input manifest")
    verify_source(args.station, info["station_sha256"])
    for name, expected_hash in info["q1_archive_sha256"].items():
        verify_source(args.q1_results / name, expected_hash)
    print("PASS: experiment input hashes")

    station = load_raw(args.station)
    timestamps = station.index
    y = station.power.to_numpy()
    irradiance = station.lmd_totalirrad.to_numpy()
    features = feature_matrix(station)
    if not all(np.isfinite(a).all() for a in (y, irradiance, features)):
        raise ValueError("Station power or weather contains non-finite values")
    train_n = int(len(station) * 0.6)
    test_start = train_n + int(len(station) * 0.2)
    boundaries = dict(train_end=timestamps[train_n-1], validation_start=timestamps[train_n],
                      validation_end=timestamps[test_start-1], test_start=timestamps[test_start],
                      test_end=timestamps[-1])
    if (len(station) != info["data_rows"] or train_n != info["train_rows"] or
        {k: v.isoformat() for k, v in boundaries.items()} != info["boundaries"]):
        raise ValueError("Station cleanup or chronological split differs")
    selection = json.loads((args.q1_results / "selection.json").read_text(encoding="utf-8"))
    expected_inner = (train_n - 672 - H) // H + 1
    if info["inner_windows"] != expected_inner or selection["inner_n_windows"] != expected_inner:
        raise ValueError("Training-window count differs from the Q1 evaluation protocol")

    # Recalculate all candidate MAEs using only historical rows at each of the
    # training-period rolling origins. This is independent of scikit-learn.
    tuning = pd.read_csv(args.results / "tuning_scores.csv").set_index("alpha")
    if not tuning.index.is_unique or set(tuning.index) != set(info["alpha_grid"]):
        raise ValueError("Training alpha grid differs from run_info.json")
    origins = range(train_n-1-info["inner_windows"]*H, train_n-1, H)
    alpha_scores = {}
    for alpha in info["alpha_grid"]:
        errors = []
        for origin in origins:
            coef, scale = nwp_fit(features, y, origin+1, alpha)
            target = slice(origin+1, origin+1+H)
            prediction = np.maximum(0, (features[target] / scale) @ coef)
            errors.append(window_metrics(prediction, y[target], mase_scale(y, origin)))
        average = np.mean(errors, axis=0)
        verify_close(average, tuning.loc[alpha, ["mean_mae", "mean_rmse", "mean_mase"]], "inner tuning")
        verify_close(np.std(errors, axis=0, ddof=1), tuning.loc[alpha, ["std_mae", "std_rmse", "std_mase"]],
                     "inner tuning dispersion")
        if tuning.loc[alpha, "model"] != f"NWP-Ridge-alpha-{alpha:g}":
            raise ValueError(f"Unexpected tuning-model label for alpha={alpha}")
        alpha_scores[alpha] = average[0]
    if min(alpha_scores, key=alpha_scores.get) != info["selected_alpha"]:
        raise ValueError("Selected NWP-Ridge alpha differs from training-only results")
    print(f"PASS: all {len(alpha_scores)*len(origins)} inner training-window evaluations")

    config = selection["tuning_logs"]["AutoRidge"][0]["best_config"]
    if config["mlf_init_params"]["lags"] != [H] or config["model_params"]["fit_intercept"]:
        raise ValueError("This arithmetic AutoRidge check targets the supplied Q1 configuration")
    auto_alpha = config["model_params"]["alpha"]

    for split, start, end in (("validation", train_n, test_start), ("test", test_start, len(y))):
        saved = pd.read_csv(args.results / f"{split}_forecasts.csv", parse_dates=["origin", "ds"])
        if (len(saved) != 3*((end-start)//H)*H or saved.duplicated(["model", "origin", "ds"]).any() or
            set(saved.model) != set(MODELS) or set(saved.unique_id) != {"PVOD"} or
            not np.isfinite(saved[["y", "y_pred", "absolute_error", "squared_error"]]).to_numpy().all()):
            raise ValueError(f"{split} prediction rows do not match the common grid")
        nwp_coef, scale = nwp_fit(features, y, start, info["selected_alpha"])
        auto_coef = equivalent_autoridge_fit(y, start, auto_alpha)
        scores = []
        for origin in range(start-1, end-H, H):
            target = slice(origin+1, origin+H+1)
            history = y[:origin+1]
            expected = {
                "SeasonalNaive": history[-H:],
                "AutoRidge": equivalent_autoridge_predict(history, auto_coef),
                "NWP-Ridge": np.maximum(0, (features[target] / scale) @ nwp_coef),
            }
            for name, predicted in expected.items():
                rows = saved.loc[(saved.model == name) & (saved.origin == timestamps[origin])].sort_values("lead")
                if rows.ds.tolist() != timestamps[target].tolist() or rows.lead.tolist() != list(range(1, H+1)):
                    raise ValueError(f"{split} {name}: common timestamp or lead mismatch")
                verify_close(rows.y, y[target], f"{split} {name} true values")
                verify_close(rows.y_pred, predicted, f"{split} {name} independent predictions")
                stored_error = rows.y_pred.to_numpy() - rows.y.to_numpy()
                verify_close(rows.absolute_error, np.abs(stored_error), f"{split} {name} absolute errors")
                verify_close(rows.squared_error, np.square(stored_error), f"{split} {name} squared errors")
                history_scale = mase_scale(y, origin)
                values = window_metrics(predicted, y[target], history_scale)
                scores.append(dict(model=name, origin=timestamps[origin], position=origin,
                                   n_points=H, scale=history_scale, mae=values[0], rmse=values[1], mase=values[2]))
        windows = pd.DataFrame(scores)
        overall = pd.read_csv(args.results / f"{split}_scores.csv").set_index("model")
        if not overall.index.is_unique or set(overall.index) != set(MODELS):
            raise ValueError(f"{split}: overall score table has an unexpected model list")
        for name, group in windows.groupby("model"):
            verify_close(aggregate(group), overall.loc[name, METRICS].to_numpy(dtype=float), f"{split} overall {name}")
            if overall.loc[name, "n_windows"] != len(group) or overall.loc[name, "n_points"] != len(group)*H:
                raise ValueError(f"{split} {name}: aggregate counts differ")
        if split == "validation" and overall.mae.idxmin() != info["validation_winner"]:
            raise ValueError("Validation MAE ranking disagrees with run_info.json")
        print(f"PASS: {split} {len(saved):,} common-grid forecasts and overall error metrics")

    # After the loop, windows contains the test split. Independently calculate
    # training-only thresholds and all test scenario labels from raw weather.
    reference_origins = list(range(train_n-1-H, 2*H-2, -H))[::-1]
    reference = np.array([weather_values(irradiance, o) for o in reference_origins])
    saved_reference = pd.read_csv(args.results / "training_weather_reference.csv", parse_dates=["origin"])
    if (len(reference) != info["scenario_train_windows"] or
        saved_reference.origin.tolist() != timestamps[reference_origins].tolist()):
        raise ValueError("Training weather-reference origins or count differ")
    verify_close(reference, saved_reference[WEATHER], "weather reference")
    cv_cut, change_cut = np.quantile(reference[:, 3], .25), np.quantile(reference[:, 4], .90)
    verify_close([cv_cut, change_cut], [info["stable_cv_p25"], info["abrupt_change_p90"]], "scenario cutoffs")
    observed = pd.read_csv(args.results / "test_scenarios.csv", parse_dates=["origin"]).set_index("origin")
    expected_test_origins = timestamps[windows.position.unique()]
    if not observed.index.is_unique or set(observed.index) != set(expected_test_origins):
        raise ValueError("Test weather table does not cover exactly the test origins")
    labels = {}
    for o in windows.position.unique():
        values = weather_values(irradiance, o)
        label = "S2 abrupt" if values[-1] >= change_cut else "S1 stable" if values[-2] <= cv_cut else "Other"
        verify_close(values, observed.loc[timestamps[o], WEATHER], "scenario weather values")
        if observed.loc[timestamps[o], "scenario"] != label:
            raise ValueError(f"Incorrect scenario label at {timestamps[o]}")
        labels[timestamps[o]] = label
    windows["scenario"] = windows.origin.map(labels)
    # Verify every column in the published per-window score table, including
    # the historical MASE scale and the matched weather diagnostic fields.
    expected_windows = windows.merge(observed.reset_index()[["origin", *WEATHER]], on="origin", validate="many_to_one")
    expected_windows = expected_windows.sort_values(["origin", "model"]).reset_index(drop=True)
    saved_windows = pd.read_csv(args.results / "test_window_scores.csv", parse_dates=["origin"])
    saved_windows = saved_windows.sort_values(["origin", "model"]).reset_index(drop=True)
    if (list(saved_windows[["origin", "model", "scenario"]].itertuples(index=False, name=None)) !=
        list(expected_windows[["origin", "model", "scenario"]].itertuples(index=False, name=None))):
        raise ValueError("Per-window score table keys or labels differ")
    numeric_columns = ["n_points", "scale", *METRICS, *WEATHER]
    verify_close(saved_windows[numeric_columns], expected_windows[numeric_columns], "per-window score table")
    summary = pd.read_csv(args.results / "scenario_scores.csv").set_index(["scenario", "model"])
    expected_groups = ["All", *sorted(set(labels.values()))]
    if not summary.index.is_unique or set(summary.index) != {(s, m) for s in expected_groups for m in MODELS}:
        raise ValueError("Scenario score table has unexpected scene/model pairs")
    for scenario in expected_groups:
        selected = windows if scenario == "All" else windows.loc[windows.scenario == scenario]
        for name, group in selected.groupby("model"):
            row = summary.loc[(scenario, name)]
            verify_close(aggregate(group), row[METRICS].to_numpy(dtype=float), "scenario metrics")
            if row.n_windows != len(group) or row.n_points != len(group)*H:
                raise ValueError("Incorrect scenario sample count")
    print("PASS: weather percentile thresholds, every label, per-window scores and all scenario scores")

    # Lead-time metrics and the selected worst-case window use the verified
    # test forecasts rather than any separately transcribed values.
    lead = pd.read_csv(args.results / "lead_scores.csv").set_index(["lead_band", "model"])
    expected_leads = {f"{lo//4}-{(lo+24)//4}h" for lo in (0, 24, 48, 72)}
    if not lead.index.is_unique or set(lead.index) != {(band, m) for band in expected_leads for m in MODELS}:
        raise ValueError("Lead score table has unexpected interval/model pairs")
    for lo in (0, 24, 48, 72):
        band = f"{lo//4}-{(lo+24)//4}h"
        for name in MODELS:
            points = saved.loc[(saved.model == name) & saved.lead.between(lo+1, lo+24)]
            error = points.y_pred - points.y
            day = station.loc[points.ds, "lmd_totalirrad"].to_numpy() > 0
            row = lead.loc[(band, name)]
            verify_close([error.abs().mean(), np.sqrt(np.square(error).mean())], row[["mae", "rmse"]].to_numpy(dtype=float), "lead metrics")
            if row.n_points != len(points) or row.daylight_points != day.sum():
                raise ValueError("Incorrect lead-time sample count")
            if day.any():
                verify_close(error.abs().to_numpy()[day].mean(), row.daylight_mae, "daylight MAE")
            elif not pd.isna(row.daylight_mae):
                raise ValueError("An empty daylight group must not have a daylight MAE")
    origin = windows.groupby("origin").mae.mean().idxmax()
    if origin.isoformat() != info["case_origin"]:
        raise ValueError("Worst-error window selection differs")
    case = pd.read_csv(args.results / "worst_case_points.csv", parse_dates=["ds"])
    case_scores = pd.read_csv(args.results / "worst_case_scores.csv", parse_dates=["origin"]).set_index("model")
    if (not case_scores.index.is_unique or set(case_scores.index) != set(MODELS) or
        not case_scores.origin.eq(origin).all() or not case_scores.n_points.eq(H).all() or len(case) != H):
        raise ValueError("Worst-case score or point table has unexpected rows")
    case_weather = station.loc[case.ds]
    verify_close(case.y, case_weather.power, "case actual power")
    for column in ["lmd_totalirrad", "nwp_globalirrad", "nwp_temperature", "lmd_temperature"]:
        verify_close(case[column], case_weather[column], "case meteorological data")
    verify_close(case.previous_lmd_totalirrad, station.loc[case.ds-pd.Timedelta(days=1), "lmd_totalirrad"],
                 "case previous irradiation")
    for name in MODELS:
        exact = saved.loc[(saved.origin == origin) & (saved.model == name)].sort_values("lead")
        if case.ds.tolist() != exact.ds.tolist():
            raise ValueError("Worst-error curve timestamps differ")
        verify_close(case[name], exact.y_pred, "case model curve")
        verify_close((case[name]-case.y).mean(), case_scores.loc[name, "mean_bias"], "case mean bias")
        verify_close(windows.loc[(windows.origin == origin) & (windows.model == name), ["scale", *METRICS]].iloc[0],
                     case_scores.loc[name, ["scale", *METRICS]], "case error metrics and MASE scale")
    verify_close(windows.loc[windows.origin == origin, "mae"].mean(), info["case_mean_mae"], "case mean MAE")
    print("PASS: all lead-time metrics and all worst-error window data")
    print("Question 2 verification passed.")


if __name__ == "__main__":
    main()
