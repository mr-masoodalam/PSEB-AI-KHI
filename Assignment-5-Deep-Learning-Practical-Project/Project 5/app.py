"""
app.py  ·  Project 5 · City Hospital live training dashboard
Run with:  streamlit run app.py
Needs trainer.py in the same folder.
"""
import time

import pandas as pd
import streamlit as st

import trainer

st.set_page_config(page_title="Live training dashboard", layout="wide")

COLORS = ["#E8710A", "#2563EB"]   # orange = training loss, blue = validation loss
DIAGNOSIS_ICON = {"healthy": "🟢", "overfitting": "🟠", "underfitting": "🔴"}


# ---------------------------------------------------------------
# Data is loaded once per scaling choice, not on every click
# ---------------------------------------------------------------
@st.cache_resource
def get_data(scale):
    return trainer.load_data(scale=scale)


# ---------------------------------------------------------------
# Session memory: survives every button click / widget change
# ---------------------------------------------------------------
if "runs" not in st.session_state:
    st.session_state.runs = []          # the experiments table
if "last" not in st.session_state:
    st.session_state.last = None        # model, hist, data, cfg of the latest run
if "final_test" not in st.session_state:
    st.session_state.final_test = None  # the one-time final test result


# ---------------------------------------------------------------
# STEP 5 · Sidebar: all the settings
# ---------------------------------------------------------------
st.sidebar.header("Settings")
hidden = st.sidebar.select_slider("Hidden layer size", [4, 8, 16, 32, 64, 128, 256], value=256)
dropout = st.sidebar.slider("Dropout", 0.0, 0.8, 0.0, 0.05)
weight_decay = st.sidebar.select_slider("Weight decay", [0.0, 0.0001, 0.001, 0.01, 0.05, 0.1], value=0.0)
lr = st.sidebar.select_slider("Learning rate", [0.0001, 0.001, 0.003, 0.01, 0.03, 0.1], value=0.01)
epochs = st.sidebar.slider("Max epochs", 50, 500, 300, 10)
patience = st.sidebar.slider("Early stopping patience (0 = off)", 0, 50, 0, 5)
scale = st.sidebar.checkbox("Scale the measurements", value=True)
slow = st.sidebar.checkbox("Slow down so I can watch", value=True)

cfg = {"hidden": hidden, "dropout": dropout, "weight_decay": weight_decay,
       "lr": lr, "epochs": epochs, "early_stopping": patience}

# ---------------------------------------------------------------
# Page header
# ---------------------------------------------------------------
st.title("🏥 Live training dashboard")
st.caption("City Hospital · trial cancer screening model · watch the curves, fix them, "
           "and see how many cancers the model finds.")

train_clicked = st.button("▶ Train", type="primary")

# Placeholders: the chart and bar are redrawn while the model learns
chart = st.empty()
bar = st.progress(0.0)


# ---------------------------------------------------------------
# STEP 3 + 5 · Train, and let the engine call us back each epoch
# ---------------------------------------------------------------
def redraw(epoch, hist):
    bar.progress(min(epoch / cfg["epochs"], 1.0))
    if epoch % 5 == 0:
        chart.line_chart(
            pd.DataFrame({"training loss": hist["train"],
                          "validation loss": hist["val"]}),
            color=COLORS)
        if slow:
            time.sleep(0.03)


if train_clicked:
    data = get_data(scale)
    with st.spinner("Training..."):
        model, hist = trainer.train(cfg, data, on_epoch=redraw)

    # final redraw so the chart shows the complete curves
    chart.line_chart(pd.DataFrame({"training loss": hist["train"],
                                   "validation loss": hist["val"]}), color=COLORS)
    bar.progress(1.0)

    # STEP 4 + 6 · diagnose, then measure on VALIDATION data
    verdict = trainer.diagnose(hist)
    val_result = trainer.evaluate(model, data["X_va"], data["y_va"])

    st.session_state.last = {"model": model, "hist": hist, "data": data,
                             "cfg": cfg, "scale": scale,
                             "verdict": verdict, "val": val_result}
    st.session_state.final_test = None   # a new model needs its own final test

    # STEP 7 · keep every run in the experiments table
    st.session_state.runs.append({
        "run": len(st.session_state.runs) + 1,
        "hidden": hidden, "dropout": dropout, "weight_decay": weight_decay,
        "lr": lr, "early_stopping": patience, "scaled": scale,
        "diagnosis": verdict,
        "epochs_run": hist["epochs_run"],
        "best_val_loss": round(hist["best_val"], 3),
        "cancers_found": f'{val_result["cancers_found"]} of {val_result["cancers_total"]}',
        "false_alarms": val_result["false_alarms"],
    })

# If we are only rerunning (button click elsewhere), redraw the last chart
elif st.session_state.last:
    h = st.session_state.last["hist"]
    chart.line_chart(pd.DataFrame({"training loss": h["train"],
                                   "validation loss": h["val"]}), color=COLORS)
    bar.progress(1.0)


# ---------------------------------------------------------------
# STEP 6 · Diagnosis + four numbers
# ---------------------------------------------------------------
last = st.session_state.last
if last:
    st.subheader("Diagnosis")
    verdict = last["verdict"]
    icon = DIAGNOSIS_ICON[verdict]
    if verdict == "healthy":
        st.success(f"{icon} Healthy: both curves come down and stay close.")
    elif verdict == "overfitting":
        st.warning(f"{icon} Overfitting: validation loss climbs back up while training keeps falling.")
    else:
        st.error(f"{icon} Underfitting: training loss is still too high. The model has not learned enough.")

    h, v = last["hist"], last["val"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Epochs run", h["epochs_run"])
    c2.metric("Best validation loss", f'{h["best_val"]:.3f}', help=f'at epoch {h["best_epoch"]}')
    c3.metric("Cancers found", f'{v["cancers_found"]} of {v["cancers_total"]}')
    c4.metric("False alarms", v["false_alarms"])
    st.caption("These four numbers are measured on the validation patients (20% of the data).")
else:
    st.info("Pick your settings in the sidebar and press **Train**.")


# ---------------------------------------------------------------
# STEP 7 · Experiments table + CSV download
# ---------------------------------------------------------------
st.subheader("Experiments")
if st.session_state.runs:
    df = pd.DataFrame(st.session_state.runs)
    st.dataframe(df, use_container_width=True, hide_index=True)
    col_a, col_b = st.columns([1, 5])
    col_a.download_button("⬇ Download CSV", df.to_csv(index=False).encode("utf-8"),
                          file_name="experiments.csv", mime="text/csv")
    if col_b.button("Clear table"):
        st.session_state.runs = []
        st.rerun()
else:
    st.write("No runs yet. Every training run will be added here.")


# ---------------------------------------------------------------
# STEP 7 · Check a patient the model never saw
# ---------------------------------------------------------------
if last:
    st.subheader("Check a patient")
    st.caption("Patients from the test set: the model never trained on them.")
    n_test = len(last["data"]["y_te"])
    idx = st.number_input("Patient number", 0, n_test - 1, 0, 1)
    if st.button("Check this patient"):
        result = trainer.predict_patient(last["model"], last["data"]["X_te"][idx])
        truth = "malignant" if int(last["data"]["y_te"][idx]) == 1 else "benign"
        st.write(f'Model says **{result["verdict"]}** '
                 f'(probability of cancer {result["malignant_probability"]}).')
        st.write(f"Real answer: **{truth}**")
        if result["verdict"] == truth:
            st.success("Correct.")
        else:
            st.error("Wrong. A doctor must review every result.")

    # -----------------------------------------------------------
    # STEP 7 · One-time final test
    # -----------------------------------------------------------
    st.subheader("Final test (one time only)")
    st.caption("Do this ONLY when you are happy with your settings. "
               "It uses the test patients, and it can be run once for each trained model.")
    already = st.session_state.final_test is not None
    if st.button("Run the final test", disabled=already):
        st.session_state.final_test = trainer.evaluate(
            last["model"], last["data"]["X_te"], last["data"]["y_te"])
        st.rerun()

    ft = st.session_state.final_test
    if ft:
        f1, f2, f3 = st.columns(3)
        f1.metric("Accuracy", ft["accuracy"])
        f2.metric("Cancers found", f'{ft["cancers_found"]} of {ft["cancers_total"]}')
        f3.metric("False alarms", ft["false_alarms"])
        st.warning("Ready for real patients? Think about it before you write your report: "
                   "what are three reasons it is NOT ready?")