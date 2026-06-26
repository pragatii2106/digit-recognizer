# Handwritten Digit Recognizer

Trains and compares four different machine learning models on the
classic "hello world" of computer vision: recognizing handwritten
digits (0–9) from small grayscale images. Uses scikit-learn's
built-in digits dataset (1,797 real handwritten digit images,
8×8 pixels each) — no download or internet connection needed.

## Why four models instead of one?

Each represents a genuinely different way of approaching the same
problem:

| Model | Core idea |
|---|---|
| Logistic Regression | Learn a straight decision boundary per digit |
| K-Nearest Neighbors | "This looks like the digits closest to it" |
| Support Vector Machine | Find the boundary with the widest margin |
| Neural Network (MLP) | Learn its own internal features automatically |

## Actual results from this run

```
Logistic Regression       | CV: 0.9603 (+/- 0.0061) | Test: 0.9583
K-Nearest Neighbors       | CV: 0.9882 (+/- 0.0087) | Test: 0.9861
Support Vector Machine    | CV: 0.9882 (+/- 0.0052) | Test: 0.9917
Neural Network (MLP)      | CV: 0.9673 (+/- 0.0102) | Test: 0.9694
```

![Model comparison](model_comparison.png)

**Support Vector Machine won, but only barely** — every model here
scored above 95%, including plain Logistic Regression, which just
draws straight lines. That's a real finding about the *dataset*, not
just the models: once handwritten digits are reduced to small,
centered, clean 8×8 images, the classes become nearly linearly
separable. The hard part of digit recognition in the real world is
mostly the *messy photo → clean small image* step that happens before
any of these models — not the classification itself.

### Where the best model actually got confused

![Confusion matrix](confusion_matrix.png)

The Support Vector Machine made exactly **3 mistakes out of 360**
test images — two 8s mistaken for 1s, one 9 mistaken for a 7:

![Misclassified digits](misclassified_digits.png)

Looking at the actual misclassified images, this isn't a model
failure so much as genuinely ambiguous handwriting — the two
"8"s shown are thin, narrow strokes that don't clearly show the
double-loop shape a typical 8 has.

### Opening the black box: what did Logistic Regression actually learn?

A trained Logistic Regression model for this problem is just 640
numbers (64 pixel weights × 10 digit classes). Reshaping each
digit's 64 weights back into an 8×8 grid turns those numbers into a
picture of what the model is actually looking for:

![Logistic regression coefficients](logistic_regression_coefficients.png)

The clearest example: **Digit 0's map is strongly negative (blue) in
the exact center.** That lines up with how a 0 is actually drawn — a
loop with an empty middle — so a dark pixel right in the center is
genuine evidence *against* it being a zero. This is the difference
between using a model and understanding one.

## What's included

- **`train.py`** — loads the data, trains all four models with 5-fold
  cross-validation plus a held-out test set, saves results and the
  fitted models.
- **`visualize.py`** — generates all five charts shown above.
- **`test_train.py`** — checks data shapes/ranges and that every
  model can actually fit and predict, without retraining the
  expensive models repeatedly (uses a 200-row subset and one cheap
  model for the detailed checks).

## Running it

```bash
pip install -r requirements.txt

python3 train.py        # trains everything, ~2 seconds, writes model_results.json + artifacts.joblib
python3 visualize.py    # reads those, writes all 5 PNGs
python3 -m unittest test_train.py -v
```

## Ideas for extending this further

- Try the same comparison on a *harder* dataset (e.g. full MNIST,
  28×28 instead of 8×8) and see whether the gap between models widens
  once the easy version of the problem becomes a harder one
- Add a confusion-matrix-style chart for a second model, to see if
  different models confuse *different* digit pairs
- Try feeding the model a deliberately messy/rotated digit and see
  whether it still gets it right
