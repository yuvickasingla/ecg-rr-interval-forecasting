"""Simple, read-only Streamlit interface for the RR forecasting project."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.models import ForecastModel

st.set_page_config(page_title="RR Forecasting | Project Demo", page_icon="💓", layout="wide")

st.markdown("""
<style>
    .block-container {max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem;}
    [data-testid="stMetric"] {background: rgba(255,255,255,.055); border: 1px solid rgba(255,255,255,.14);
        padding: 16px 18px; border-radius: 12px;}
    [data-testid="stMetricLabel"] p, [data-testid="stMetricValue"] div {color: inherit !important;}
    .project-tag {color:#52708f; font-size:.82rem; text-transform:uppercase;
        letter-spacing:.12em; font-weight:700;}
    .lede {font-size:1.08rem; color:#536273; max-width:850px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="project-tag">Project demonstration</div>', unsafe_allow_html=True)
st.title("Forecasting heart beat intervals")
st.markdown('<div class="lede">Can a model use recent ECG-derived RR intervals to predict the next beats, and preserve useful heart-rate variability patterns?</div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Project files")
    out = Path(st.text_input("Results folder", "outputs"))
    data_dir = Path(st.text_input("ECG data folder", "data/bidmc"))
    alt_out = Path(st.text_input("Second implementation results", "alternate_project_review/outputs"))


@st.cache_data
def read_csv(path):
    return pd.read_csv(path)


@st.cache_resource
def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    args = ck["args"]
    net = ForecastModel(args["model"], 2 if args["use_resp"] else 1,
                        args["horizon"], quantiles=args["loss"] == "quantile")
    net.load_state_dict(ck["model"])
    net.eval()
    return net, ck


@st.cache_data
def load_record(record_path, use_resp=False, rr_source="ecg"):
    from src.data import read_patient
    return read_patient(record_path, use_resp=use_resp, rr_source=rr_source)


@st.cache_data
def forecast_record(record_path, checkpoint_path):
    net, ck = load_model(checkpoint_path)
    args = ck["args"]
    mean, std = ck["scaler"]
    record = load_record(record_path, bool(args["use_resp"]), args.get("rr_source", "ecg"))
    rr = record["rr"]
    normalized = (rr - mean) / std
    channels = [normalized]
    if args["use_resp"]:
        resp = record["resp"] if record["resp"] is not None else np.zeros_like(rr)
        channels.append(resp[:len(rr)])
    values = np.stack(channels, axis=-1)
    window, horizon = args["window"], args["horizon"]
    windows = np.asarray([values[j-window:j] for j in range(window, len(rr)-horizon+1)], dtype=np.float32)
    if not len(windows):
        return record, None, None, None
    with torch.no_grad():
        pred = net(torch.from_numpy(windows)).cpu().numpy()
    if pred.ndim == 3:
        pred = pred[:, :, 1]
    pred = pred * std + mean
    targets = np.asarray([rr[j:j+horizon] for j in range(window, len(rr)-horizon+1)])
    origins = np.arange(window, len(rr)-horizon+1)
    stitched = np.full(len(rr), np.nan)
    stitched[origins] = pred[:, 0]
    return record, stitched, pred, targets


def result_table(root, horizon):
    path = root / f"results_h{horizon}.csv"
    if not path.exists():
        path = root / "results.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = read_csv(str(path))
    if "horizon" in frame.columns:
        frame = frame[pd.to_numeric(frame.horizon, errors="coerce") == horizon]
    if "model" not in frame.columns:
        return pd.DataFrame()
    labels = {"lstm": "LSTM", "gru": "GRU", "transformer": "Transformer",
              "persistence": "Last observed beat", "moving_average": "Moving average",
              "moving_avg5": "Moving average", "ARIMA": "ARIMA"}
    frame = frame.copy()
    frame["Model"] = frame.model.astype(str).map(lambda value: labels.get(value, value))
    columns = [c for c in ("Model", "MAE_ms", "RMSE_ms") if c in frame.columns]
    frame = frame[columns].rename(columns={"MAE_ms": "MAE (ms)", "RMSE_ms": "RMSE (ms)"})
    return frame.drop_duplicates("Model", keep="last")


pages = st.tabs(["Project overview", "Explore a forecast", "Results & method", "Compare implementations"])

with pages[0]:
    st.subheader("The question")
    st.write("We compare sequence models that forecast upcoming heart beat intervals from recent ECG-derived RR intervals. The goal is to test whether learned patterns improve on simple forecasting baselines, then check what those forecasts retain about heart-rate variability (HRV).")

    c1, c2, c3 = st.columns(3)
    c1.metric("Recordings", "53", "BIDMC ICU dataset")
    c2.metric("Models", "3", "LSTM · GRU · Transformer")
    c3.metric("Evaluation", "Patient-wise", "held-out patients")

    st.subheader("How it works")
    steps = st.columns(4)
    for col, number, heading, detail in zip(
        steps, ["01", "02", "03", "04"],
        ["Detect", "Clean", "Forecast", "Evaluate"],
        ["Find R-peaks in ECG", "Build RR interval sequences", "Predict the next beat(s)", "Compare with baselines and HRV"]):
        with col:
            st.markdown(f"**{number} · {heading}**")
            st.caption(detail)

    st.info("The dataset’s manual annotations mark breaths, not R-peaks. This project detects beats from ECG with NeuroKit2, then evaluates on patient-wise splits to avoid mixing a patient’s windows across train and test.")

with pages[1]:
    st.subheader("See one patient forecast")
    st.caption("Choose a saved model and patient. The chart overlays the rolling one-step predictions on the measured RR intervals.")

    available_models = [name for name in ("lstm", "gru", "transformer")
                        if list(out.glob(f"{name}_h*_w*_resp0_ecg_*.pt"))]
    if not available_models:
        st.info("No saved ECG-only checkpoints were found in the results folder. Set the folder path in the sidebar to your outputs directory.")
    else:
        left, right = st.columns([1, 2])
        with left:
            model_name = st.selectbox("Model", available_models,
                                      format_func=lambda value: value.upper())
            horizons = sorted({int(p.name.split("_h")[1].split("_")[0])
                               for p in out.glob(f"{model_name}_h*_w*_resp0_ecg_*.pt")})
            horizon = st.selectbox("Forecast horizon (beats)", horizons,
                                   index=horizons.index(5) if 5 in horizons else 0)
            matches = sorted(out.glob(f"{model_name}_h{horizon}_w*_resp0_ecg_*.pt"))
            checkpoint = matches[0] if matches else None
            run_info = {}
            if checkpoint:
                info_path = checkpoint.with_suffix(".json")
                if info_path.exists():
                    run_info = json.loads(info_path.read_text())
            summary = out / "patient_summary.csv"
            if summary.exists():
                patients = read_csv(str(summary)).patient.astype(str).tolist()
            else:
                patients = sorted(p.stem for p in data_dir.glob("bidmc[0-9][0-9].hea")
                                  if not p.stem.endswith("n"))
            if not patients:
                patients = ["bidmc01"]
            held_out = run_info.get("splits", {}).get("test", [])
            if held_out:
                patients = [p for p in held_out if p in patients] + [p for p in patients if p not in held_out]
            patient = st.selectbox("Patient", patients)

        with right:
            record_path = data_dir / patient
            if checkpoint and record_path.with_suffix(".hea").exists():
                if run_info.get("splits") and patient not in run_info["splits"].get("test", []):
                    st.warning("This patient is outside this model’s held-out test split. Use the chart as an example, not as benchmark evidence.")
                record, stitched, pred, targets = forecast_record(str(record_path), str(checkpoint))
                if pred is not None:
                    mae = np.abs(pred - targets).mean() * 1000
                    rmse = np.sqrt(((pred - targets) ** 2).mean()) * 1000
                    m1, m2 = st.columns(2)
                    m1.metric("Patient MAE", f"{mae:.2f} ms")
                    m2.metric("Patient RMSE", f"{rmse:.2f} ms")
                    fig, ax = plt.subplots(figsize=(10, 4))
                    ax.plot(record["rr"], label="Measured RR", lw=1.2, color="#365f91")
                    ax.plot(stitched, label="Forecast", lw=1.2, color="#e28b3c")
                    ax.set(xlabel="Beat number", ylabel="RR interval (seconds)")
                    ax.spines[["top", "right"]].set_visible(False)
                    ax.legend(frameon=False, ncol=2)
                    fig.tight_layout()
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                else:
                    st.info("This recording is too short for the selected window and horizon.")
            elif not record_path.with_suffix(".hea").exists():
                st.info("ECG record files were not found. Set the data folder in the sidebar to the extracted BIDMC folder.")
            else:
                st.info("No saved checkpoint matches this model and horizon.")

with pages[2]:
    st.subheader("What the saved evaluation shows")
    result_path = out / "results.csv"
    selected_horizon = 5
    if result_path.exists():
        all_results = read_csv(str(result_path))
        horizons = sorted(pd.to_numeric(all_results.get("horizon", pd.Series(dtype=float)), errors="coerce").dropna().astype(int).unique().tolist())
        selected_horizon = st.selectbox("Forecast horizon in beats", horizons or [5],
                                        index=(horizons.index(5) if 5 in horizons else 0),
                                        key="results_horizon")
        metrics = result_table(out, selected_horizon)
        if not metrics.empty:
            st.caption("Fixed patient-wise holdout: 8 test patients. MAE and RMSE are easier to interpret here than R², which can look high when RR intervals vary little.")
            st.dataframe(metrics, hide_index=True, use_container_width=True)
            learned = metrics[metrics["Model"].isin(["LSTM", "GRU", "Transformer"])]
            baselines = metrics[metrics["Model"].isin(["Moving average", "Last observed beat", "ARIMA"])]
            if not learned.empty and "MAE (ms)" in learned:
                st.bar_chart(learned.set_index("Model")[["MAE (ms)"]], color="#527da8")
                if not baselines.empty:
                    best_model = learned.loc[learned["MAE (ms)"].idxmin()]
                    best_baseline = baselines.loc[baselines["MAE (ms)"].idxmin()]
                    if pd.notna(best_model["MAE (ms)"]) and pd.notna(best_baseline["MAE (ms)"]):
                        st.info(f"On this single split at {selected_horizon} beats, {best_baseline['Model']} has lower MAE ({best_baseline['MAE (ms)']:.2f} ms) than the best learned model, {best_model['Model']} ({best_model['MAE (ms)']:.2f} ms).")
        else:
            st.info("No saved score table was found for this horizon.")
    else:
        st.info("Run evaluation.py to create the model and baseline result table.")

    cv_path = out / "cv_h5" / "cv_ablation.csv"
    if selected_horizon == 5 and cv_path.exists():
        cv = read_csv(str(cv_path))
        if {"model", "MAE_ms_mean", "MAE_ms_std", "RMSE_ms_mean", "RMSE_ms_std"}.issubset(cv.columns):
            st.markdown("#### Five-fold patient cross-validation")
            st.caption("Mean ± standard deviation across five held-out patient folds. Scores are higher than the single-split table, so performance varies with which patients are held out. These folds do not include matching baseline scores.")
            cv_view = cv[["model", "MAE_ms_mean", "MAE_ms_std", "RMSE_ms_mean", "RMSE_ms_std"]].copy()
            cv_view["Model"] = cv_view.pop("model").str.upper()
            cv_view["MAE (ms), mean ± SD"] = cv_view.pop("MAE_ms_mean").map(lambda x: f"{x:.2f}") + " ± " + cv_view.pop("MAE_ms_std").map(lambda x: f"{x:.2f}")
            cv_view["RMSE (ms), mean ± SD"] = cv_view.pop("RMSE_ms_mean").map(lambda x: f"{x:.2f}") + " ± " + cv_view.pop("RMSE_ms_std").map(lambda x: f"{x:.2f}")
            st.dataframe(cv_view, hide_index=True, use_container_width=True)

    hrv_path = out / "hrv_summary.csv"
    if hrv_path.exists():
        hrv = read_csv(str(hrv_path))
        if "horizon" in hrv:
            hrv = hrv[pd.to_numeric(hrv.horizon, errors="coerce") == selected_horizon]
        if not hrv.empty:
            st.markdown("#### Does a good beat forecast preserve HRV?")
            st.caption("Mean absolute error between HRV metrics calculated from measured and forecast-derived RR sequences.")
            key_cols = [c for c in ("model", "metric") if c in hrv]
            error_col = "absolute_error" if "absolute_error" in hrv else None
            if error_col and len(key_cols) == 2:
                hrv_view = hrv[key_cols + [error_col]].copy()
                hrv_view = hrv_view[hrv_view.metric.isin(["MeanHR", "RMSSD", "SDNN"])]
                hrv_view["model"] = hrv_view.model.str.upper()
                hrv_view = hrv_view.rename(columns={"model": "Model", "metric": "HRV metric", error_col: "Mean absolute error"})
                st.dataframe(hrv_view, hide_index=True, use_container_width=True)
                with st.expander("Show all saved HRV metrics"):
                    full_view = hrv[[*key_cols, error_col]].copy()
                    full_view["model"] = full_view.model.str.upper()
                    full_view = full_view.rename(columns={"model": "Model", "metric": "HRV metric", error_col: "Mean absolute error"})
                    st.dataframe(full_view, hide_index=True, use_container_width=True)

    st.markdown("#### What to take away")
    st.write("A low beat-level error does not guarantee that longer-term HRV statistics are preserved; the HRV results report that separately.")
    st.caption("These are short, eight-minute ICU recordings. Forecast-error flags are illustrative only, and the results are not a clinical assessment.")

    with st.expander("Study design and limitations"):
        st.markdown("""
        - **Data:** BIDMC PPG and Respiration Dataset, 53 recordings of roughly eight minutes each.
        - **Signal path:** ECG R-peak detection → RR interval cleaning → sliding input windows → multi-step forecasts.
        - **Models:** LSTM, GRU, and Transformer, compared with persistence, moving average, and ARIMA baselines where available.
        - **Split:** Patients are partitioned before windows are created, reducing train/test leakage between windows from the same person.
        - **Caution:** This dataset contains ICU patients, and short recordings limit interpretation of some HRV measures, especially frequency-domain measures. This is a forecasting study, not a diagnostic tool.
        """)

    with st.expander("Optional analysis figures"):
        for label, filename in (("Forecast-error illustration", "anomalies.png"),
                                ("Transformer attention", "attention.png")):
            path = out / filename
            if path.exists():
                st.markdown(f"**{label}**")
                st.image(str(path), use_container_width=True)
            else:
                st.caption(f"{label}: no saved figure found.")

with pages[3]:
    st.subheader("Two implementations of the same forecasting task")
    st.write("The project contains two separately developed pipelines. This page compares their saved five-step scores and shows one saved forecast plot from each. It reads summary files and figures only; each implementation's checkpoints use a different format and are not loaded together.")
    st.warning("Treat the scores as descriptive, not as a controlled head-to-head test. The implementations use different patient splits and differ in preprocessing and evaluation details.")

    first = result_table(out, 5)
    second = result_table(alt_out, 5)
    if not first.empty and not second.empty:
        first = first.rename(columns={"MAE (ms)": "First MAE (ms)", "RMSE (ms)": "First RMSE (ms)"})
        second = second.rename(columns={"MAE (ms)": "Second MAE (ms)", "RMSE (ms)": "Second RMSE (ms)"})
        joined = first.merge(second, on="Model", how="outer")
        display_order = ["LSTM", "GRU", "Transformer", "Last observed beat", "Moving average", "ARIMA"]
        joined["_order"] = joined["Model"].map({name: i for i, name in enumerate(display_order)}).fillna(len(display_order))
        joined = joined.sort_values("_order").drop(columns="_order")
        st.markdown("#### Saved H5 results")
        st.caption("Both result files use a 30-beat input window and a five-beat forecast horizon. Units are milliseconds.")
        st.dataframe(joined.round(2), hide_index=True, use_container_width=True)
    else:
        st.info("Could not find both H5 result tables. Check the results-folder paths in the sidebar. Expected files: outputs/results.csv and alternate_project_review/outputs/results_h5.csv.")

    model_for_plot = st.selectbox("Model for saved plot examples", ["lstm", "gru", "transformer"],
                                  index=1, format_func=str.upper, key="compare_plot_model")
    first_plot = out / f"{model_for_plot}_forecast.png"
    second_plot = alt_out / f"{model_for_plot}_h5_w30_noresp_mse_pred_vs_actual.png"
    left, right = st.columns(2)
    with left:
        st.markdown("#### First implementation")
        if first_plot.exists():
            st.image(str(first_plot), use_container_width=True)
        else:
            st.caption("No saved forecast figure found in the first results folder.")
    with right:
        st.markdown("#### Second implementation")
        if second_plot.exists():
            st.image(str(second_plot), use_container_width=True)
        else:
            st.caption("No saved H5 prediction figure found in the second results folder.")
    st.caption("These are illustrative plots from separate saved evaluation runs; they do not show the same held-out patients or a point-by-point matched comparison.")

    st.markdown("#### What differs in the code")
    differences = pd.DataFrame([
        ("Code and checkpoints", "Main files are in src/. Checkpoint keys are read by the main app.", "Separate src/ folder in alternate_project_review/. Checkpoint format differs; this page reads its CSVs and saved plots only."),
        ("R-peak detection", "Uses NeuroKit2 ECG peak detection.", "Checks for .atr/.qrs/.beat annotation files, then falls back to NeuroKit2. BIDMC breath labels are not R-peak labels."),
        ("RR cleaning", "0.3–2.0 s range and centered 11-interval median rule; flagged values interpolated.", "Similar range and local-median checks; interpolation is performed using beat-time anchors."),
        ("Transformer readout", "Uses the encoded representation at the final input position.", "Mean-pools encoded positions across the input window before forecasting."),
        ("Fixed split sizes", "37 train, 8 validation, 8 test patients in the saved run.", "The split code rounds upward for train and validation; with 53 patients this gives 38 train, 8 validation, 7 test."),
        ("Saved evaluation coverage", "H5 comparison includes neural models and persistence, moving average, and ARIMA.", "Saved fixed-split CSVs cover H1, H5, and H10; the H5 table includes persistence and moving average."),
    ], columns=["Area", "First implementation", "Second implementation"])
    st.dataframe(differences, hide_index=True, use_container_width=True)
    st.caption("The comparison shows two implementations of the same project question; it does not combine their models or claim one is definitively better.")
