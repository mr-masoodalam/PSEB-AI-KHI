# Project 5 · Live Training Dashboard for City Hospital

A Streamlit page that shows a cancer-screening model **training live**, so you can spot overfitting, fix it, and see how many cancers the model finds.

> This is a learning project. It is not a medical tool.

## Problem

City Hospital's model had a training loss of 0.000. That sounds perfect, but it usually means the model **memorised** the training data (overfitting) and may fail on new patients. This dashboard helps the hospital see the problem and fix it.

## What it does

- Draws training and validation loss **live** while the model trains
- Lets you change settings (model size, dropout, weight decay, learning rate, early stopping, scaling)
- Tells you if the curves are **underfitting, overfitting or healthy**
- Shows how many **cancers were found** and how many **false alarms** there were
- Keeps a table of every experiment
- Lets you check one patient, and run a **final test** once

## Files

```
app.py            the Streamlit page
trainer.py        data, model, training and diagnosis
requirements.txt  libraries
images/           screenshots
README.md
```

## How it works

- **Data:** scikit-learn Breast Cancer dataset (569 patients, 30 measurements each), split 60% train / 20% validation / 20% test.
- **Model:** a small neural network in PyTorch (30 inputs, two hidden layers, 2 outputs).
- **Diagnosis rule:**
  - training loss above 0.3 means **underfitting**
  - validation loss ending 30% above its best means **overfitting**
  - otherwise **healthy**

## Setup and run

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

The page opens at http://localhost:8501.

## Results

### Experiments

| Run | Hidden | Dropout | Weight decay | Early stopping | Diagnosis | Cancers found | False alarms |
|---|---|---|---|---|---|---|---|
| 1 | 256 | 0 | 0 | 0 | | | |
| 2 | 256 | 0.3 | 0.05 | 0 | | | |
| 3 | 256 | 0.3 | 0.05 | 20 | | | |
| 4 | 16 | 0.3 | 0.05 | 20 | | | |
| 5 | 16 | 0.3 | 0.05 | 20 (scaling off) | | | |

### Final test (run once)

- Final settings:
- Accuracy:
- Cancers found:
- False alarms:

### What I found

(Write 3 or 4 sentences: what did dropout and weight decay do, what did early stopping do, what happened with a smaller model, and what happened with scaling off.)

### Screenshots

![Overfitting](images/01_overfitting.png)
![Healthy](images/02_healthy.png)
![Experiments](images/03_experiments.png)
![Final test](images/04_final_test.png)

## Limitations

This model is **not ready for real patients**:

1. **Small data.** Only 569 patients from one dataset, never tested on other hospitals.
2. **It can miss cancers.** A missed cancer is the most dangerous mistake.
3. **A doctor must review every result.** It gives a probability, not a diagnosis.

Also, the test set is small (114 patients) and the results come from one random split.
