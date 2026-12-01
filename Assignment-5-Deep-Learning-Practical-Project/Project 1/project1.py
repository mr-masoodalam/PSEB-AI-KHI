"""
Project 1 - Courier Company: Little Data, Big Model

Run:
    python project1.py

Creates:
    curves.png
    best_small.pt
    best_big.pt
    best_big_dropout.pt
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


SEED = 42
EPOCHS = 300


# STEP 1: Load 1,797 digit images and scale pixels from 0-16 to 0-1.
digits = load_digits()
X = digits.data / 16.0
y = digits.target


# STEP 2: Split into 200 training, 798 validation, and 799 test images.
X_tr, X_rest, y_tr, y_rest = train_test_split(
    X,
    y,
    train_size=200,
    random_state=SEED,
    stratify=y,
)

X_va, X_te, y_va, y_te = train_test_split(
    X_rest,
    y_rest,
    test_size=0.5,
    random_state=SEED,
    stratify=y_rest,
)


# Convert NumPy arrays to PyTorch tensors.
X_tr = torch.tensor(X_tr, dtype=torch.float32)
X_va = torch.tensor(X_va, dtype=torch.float32)
X_te = torch.tensor(X_te, dtype=torch.float32)

y_tr = torch.tensor(y_tr, dtype=torch.long)
y_va = torch.tensor(y_va, dtype=torch.long)
y_te = torch.tensor(y_te, dtype=torch.long)

print("Train / validation / test:", len(y_tr), len(y_va), len(y_te))

loss_fn = nn.CrossEntropyLoss()


# STEP 3 and STEP 5: One training loop records both losses.
# It saves the best validation checkpoint and supports early stopping.
def train(name, model, optimizer, epochs=EPOCHS, patience=None):
    history = {"train": [], "val": []}
    best_val_loss = float("inf")
    best_epoch = 0
    wait = 0

    for epoch in range(epochs):
        model.train()

        train_loss = loss_fn(model(X_tr), y_tr)
        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()

        # Evaluation mode switches dropout off.
        model.eval()
        with torch.no_grad():
            current_train_loss = loss_fn(model(X_tr), y_tr).item()
            current_val_loss = loss_fn(model(X_va), y_va).item()

        history["train"].append(current_train_loss)
        history["val"].append(current_val_loss)

        if current_val_loss < best_val_loss:
            best_val_loss = current_val_loss
            best_epoch = epoch + 1
            wait = 0
            torch.save(model.state_dict(), f"best_{name}.pt")
        else:
            wait += 1

        if patience is not None and wait >= patience:
            print(f"{name}: early stopping at epoch {epoch + 1}")
            break

    return history, best_epoch


# STEP 4: Define the three models.
def make_small():
    # One linear layer: 64 inputs -> 10 digit classes.
    return nn.Sequential(
        nn.Linear(64, 10)
    )


def make_big():
    # Two hidden layers, each containing 256 neurons.
    return nn.Sequential(
        nn.Linear(64, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, 10),
    )


def make_big_dropout():
    # Big model with dropout after each hidden layer.
    return nn.Sequential(
        nn.Linear(64, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 10),
    )


# Optimizers and settings follow slide 33.
experiments = [
    ("small", make_small, "SGD", 0.01, 0.0, None),
    ("big", make_big, "Adam", 0.001, 0.0, None),
    ("big_dropout", make_big_dropout, "AdamW", 0.001, 0.05, 30),
]

results = []
histories = {}

for name, builder, optimizer_name, lr, weight_decay, patience in experiments:
    # Give every model the same starting random seed.
    torch.manual_seed(SEED)

    model = builder()

    if optimizer_name == "SGD":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    elif optimizer_name == "Adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

    print(f"\nTraining {name} with {optimizer_name}...")
    history, best_epoch = train(
        name,
        model,
        optimizer,
        epochs=EPOCHS,
        patience=patience,
    )

    histories[name] = history

    # Slide 35: small and big are evaluated after their full training run.
    # The regularised model is evaluated using its best validation checkpoint.
    if name == "big_dropout":
        model.load_state_dict(torch.load(f"best_{name}.pt", map_location="cpu"))

    model.eval()
    with torch.no_grad():
        predictions = model(X_te).argmax(dim=1)
        test_accuracy = (predictions == y_te).float().mean().item()

    results.append(
        {
            "name": name,
            "final_train": history["train"][-1],
            "best_val": min(history["val"]),
            "best_epoch": best_epoch,
            "epochs_run": len(history["train"]),
            "test_acc": test_accuracy,
        }
    )


# STEP 6: Plot all three training and validation curves in one image.
titles = {
    "small": "Small model",
    "big": "Big model",
    "big_dropout": "Big + dropout + decay",
}

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, result in zip(axes, results):
    history = histories[result["name"]]

    ax.plot(history["train"], label="training loss")
    ax.plot(
        history["val"],
        linestyle="--",
        label="validation loss",
    )
    ax.axvline(
        result["best_epoch"] - 1,
        linestyle=":",
        linewidth=1,
        label="best validation epoch",
    )

    ax.set_title(
        f"{titles[result['name']]}\n"
        f"best validation at epoch {result['best_epoch']}"
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_xlim(0, EPOCHS)
    ax.legend()

plt.tight_layout()
plt.savefig("curves.png", dpi=150)
plt.close()

print("\nSaved curves.png")


# STEP 7: Print the results table.
print("\nRESULTS")
print(
    f'{"Model":<25}'
    f'{"Final train loss":<20}'
    f'{"Best validation loss":<25}'
    f'{"Test accuracy":<15}'
)

for result in results:
    print(
        f'{titles[result["name"]]:<25}'
        f'{result["final_train"]:<20.3f}'
        f'{result["best_val"]:.3f} at epoch '
        f'{result["best_epoch"]:<10}'
        f'{result["test_acc"]:.3f}'
    )


# STEP 8: Add your own one-sentence decision.
# Answer: I would ship the Big + Dropout + Weight Decay model because it achieved the best validation loss and test accuracy. More training data would help improve the model further.
