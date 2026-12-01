"""
trainer.py  ·  Project 5 · City Hospital live training dashboard
The training ENGINE. It knows nothing about Streamlit.
The page (app.py) calls train() and gets a callback after every epoch.
"""
import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42


# ---------------------------------------------------------------
# STEP 1 + 2 · Load the data, split 60/20/20, scale (optional)
# ---------------------------------------------------------------
def load_data(scale=True, seed=SEED):
    """569 patients, 30 measurements. malignant = 1, benign = 0."""
    raw = load_breast_cancer()
    X = raw.data
    y = (raw.target == 0).astype(int)          # sklearn has malignant = 0, so flip it

    # 60% train, then split the remaining 40% in half -> 20% val, 20% test
    X_tr, X_rest, y_tr, y_rest = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=seed)

    if scale:
        scaler = StandardScaler().fit(X_tr)    # fit on TRAINING rows only
        X_tr, X_va, X_te = (scaler.transform(a) for a in (X_tr, X_va, X_te))
    else:
        scaler = None                          # scaling switched off

    to_x = lambda a: torch.tensor(a, dtype=torch.float32)
    to_y = lambda a: torch.tensor(a, dtype=torch.long)
    return {
        "X_tr": to_x(X_tr), "y_tr": to_y(y_tr),
        "X_va": to_x(X_va), "y_va": to_y(y_va),
        "X_te": to_x(X_te), "y_te": to_y(y_te),
        "scaler": scaler,
        "feature_names": list(raw.feature_names),
    }


# ---------------------------------------------------------------
# Model builder: size / dropout come from the sidebar settings
# ---------------------------------------------------------------
def build_model(hidden=64, dropout=0.0):
    return nn.Sequential(
        nn.Linear(30, hidden), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden, 2),
    )


# ---------------------------------------------------------------
# STEP 3 · Training function that reports to the page every epoch
# ---------------------------------------------------------------
def train(cfg, data, on_epoch=None):
    """
    cfg keys: hidden, dropout, weight_decay, lr, epochs,
              early_stopping (patience, 0 = off)
    Returns (model, hist). hist has 'train' and 'val' loss lists,
    plus 'best_epoch', 'best_val' and 'epochs_run'.
    """
    torch.manual_seed(SEED)
    model = build_model(cfg["hidden"], cfg["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                           weight_decay=cfg["weight_decay"])
    loss_fn = nn.CrossEntropyLoss()

    hist = {"train": [], "val": []}
    best_val, best_state, best_epoch, wait = float("inf"), None, 0, 0
    patience = cfg.get("early_stopping", 0)

    for epoch in range(1, cfg["epochs"] + 1):
        # one training step on the whole training set
        model.train()
        loss = loss_fn(model(data["X_tr"]), data["y_tr"])
        opt.zero_grad()
        loss.backward()
        opt.step()

        # measure both losses with dropout OFF
        model.eval()
        with torch.no_grad():
            hist["train"].append(loss_fn(model(data["X_tr"]), data["y_tr"]).item())
            hist["val"].append(loss_fn(model(data["X_va"]), data["y_va"]).item())

        # remember the best model so far
        if hist["val"][-1] < best_val:
            best_val, best_epoch, wait = hist["val"][-1], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1

        # tell the page what just happened (this is the live chart)
        if on_epoch:
            on_epoch(epoch, hist)

        # early stopping
        if patience and wait >= patience:
            break

    # with early stopping, go back to the best epoch's weights
    if patience and best_state is not None:
        model.load_state_dict(best_state)
        # the model we return IS the best checkpoint, so judge it by that epoch
        hist["final_train"] = hist["train"][best_epoch - 1]
        hist["final_val"] = hist["val"][best_epoch - 1]
    else:
        hist["final_train"] = hist["train"][-1]
        hist["final_val"] = hist["val"][-1]

    hist["best_val"] = min(hist["val"])
    hist["best_epoch"] = best_epoch
    hist["epochs_run"] = len(hist["train"])
    return model, hist


# ---------------------------------------------------------------
# STEP 4 · Diagnosis rule
# ---------------------------------------------------------------
def diagnose(hist):
    """
    training loss over 0.3                 -> underfitting
    validation ends 30% above its best     -> overfitting
    otherwise                              -> healthy
    """
    final_train = hist.get("final_train", hist["train"][-1])
    final_val = hist.get("final_val", hist["val"][-1])
    best_val = min(hist["val"])

    if final_train > 0.3:
        return "underfitting"
    if final_val > best_val * 1.3:
        return "overfitting"
    return "healthy"


# ---------------------------------------------------------------
# STEP 6 · Numbers for the hospital: cancers found, false alarms
# ---------------------------------------------------------------
def evaluate(model, X, y):
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(dim=1)
    cancers_total = int((y == 1).sum())
    cancers_found = int(((pred == 1) & (y == 1)).sum())
    false_alarms = int(((pred == 1) & (y == 0)).sum())
    return {
        "accuracy": round(float((pred == y).float().mean()), 3),
        "cancers_found": cancers_found,
        "cancers_total": cancers_total,
        "false_alarms": false_alarms,
    }


# ---------------------------------------------------------------
# STEP 7 (part) · Check one patient the model never saw
# ---------------------------------------------------------------
def predict_patient(model, x_row):
    """x_row: 1D tensor of 30 (already scaled) values."""
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(x_row.reshape(1, 30)), dim=1)[0]
    return {"malignant_probability": round(float(probs[1]), 3),
            "verdict": "malignant" if probs[1] > 0.5 else "benign"}


# ---------------------------------------------------------------
# Quick self-test:  python trainer.py
# ---------------------------------------------------------------
if __name__ == "__main__":
    data = load_data(scale=True)
    print("train / val / test sizes:",
          len(data["y_tr"]), len(data["y_va"]), len(data["y_te"]))

    cfg = {"hidden": 256, "dropout": 0.0, "weight_decay": 0.0,
           "lr": 0.01, "epochs": 300, "early_stopping": 0}
    model, hist = train(cfg, data, on_epoch=lambda e, h:
                        print(f"epoch {e}", end="\r") if e % 50 == 0 else None)

    print("\nepochs run:", hist["epochs_run"])
    print("best val loss:", round(hist["best_val"], 3), "at epoch", hist["best_epoch"])
    print("final train loss:", round(hist["train"][-1], 4))
    print("diagnosis:", diagnose(hist))
    print("validation result:", evaluate(model, data["X_va"], data["y_va"]))
