# Project 1 – Little Data, Big Model

## Objective
Train and compare three neural network models using only 200 labelled images from the sklearn digits dataset.

## Dataset
- Dataset: sklearn Digits
- Total Images: 1,797
- Training Images: 200
- Validation Images: 798
- Test Images: 799
- Image Size: 8 × 8 pixels

## Models
1. **Small Model:** One linear layer.
2. **Big Model:** Two hidden layers with 256 neurons each.
3. **Regularised Model:** Big model with Dropout (0.3) and Weight Decay (0.05).

## Results
The three models were compared using training loss, validation loss, and test accuracy.

The Big + Dropout + Weight Decay model achieved the best results, with a validation loss of 0.234 and test accuracy of 93.7%.

## Conclusion
I would ship the regularised model because it achieved the lowest validation loss and highest test accuracy. More training data would help improve the model's ability to generalise.

## How to Run
```bash
pip install -r requirements.txt
python project1.py
```

## Output
- `curves.png` – Training and validation loss graphs.
- Model checkpoint files (`.pt`) – Saved model weights.