"""
train.py

Loads the digits dataset (1,797 images of handwritten digits, 8x8
pixels each, classes 0-9, built into scikit-learn — no download
needed), trains four different classifiers, and evaluates each one
with 5-fold cross-validation plus a held-out test set.

Why four different models instead of just picking one?
Each represents a different way of "thinking" about the problem:
  - Logistic Regression: draws a straight decision boundary per class
  - K-Nearest Neighbors:  "this looks like the digits near it"
  - Support Vector Machine: finds the boundary with the widest margin
  - MLP (a small neural network): learns its own internal features

Comparing them is more informative than training one model and
hoping it's good — and the result here is itself worth knowing (see
README): on this particular dataset, the gap between them is small.

Saves two things for visualize.py to use:
  - model_results.json : accuracy numbers (small, human-readable)
  - artifacts.joblib    : the actual fitted models + train/test split,
                          so visualize.py doesn't have to retrain
                          anything to draw a confusion matrix.
"""

import json

import joblib
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

RANDOM_STATE = 42

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=3),
    "Support Vector Machine": SVC(kernel="rbf", gamma="scale", random_state=RANDOM_STATE),
    "Neural Network (MLP)": MLPClassifier(
        hidden_layer_sizes=(32,), max_iter=2000, random_state=RANDOM_STATE
    ),
}


def load_data():
    """Returns (X, y): X is (1797, 64) pixel-intensity features,
    y is (1797,) integer labels 0-9."""
    digits = load_digits()
    return digits.data, digits.target


def evaluate_models(X, y, models=None, cv_folds=5, test_size=0.2):
    """
    Splits the data once (stratified, so each digit is represented
    proportionally in both train and test sets), then for each model:
      1. Runs 5-fold cross-validation on the TRAINING set only, to get
         a robust accuracy estimate that doesn't depend on one lucky
         split.
      2. Fits on the full training set and checks accuracy on the
         TEST set, which no model has seen in any form during step 1.

    Returns (results_dict, fitted_models_dict, (X_train, X_test, y_train, y_test)).
    """
    if models is None:
        models = MODELS

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )

    results = {}
    fitted_models = {}

    for name, model in models.items():
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds)
        model.fit(X_train, y_train)
        test_preds = model.predict(X_test)
        test_acc = accuracy_score(y_test, test_preds)

        results[name] = {
            "cv_mean_accuracy": float(cv_scores.mean()),
            "cv_std_accuracy": float(cv_scores.std()),
            "test_accuracy": float(test_acc),
        }
        fitted_models[name] = model

        print(
            f"{name:25s} | CV: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f}) "
            f"| Test: {test_acc:.4f}"
        )

    return results, fitted_models, (X_train, X_test, y_train, y_test)


def save_results(results, path="model_results.json"):
    with open(path, "w") as f:
        json.dump(results, f, indent=2)


def save_artifacts(fitted_models, split_data, path="artifacts.joblib"):
    X_train, X_test, y_train, y_test = split_data
    joblib.dump(
        {
            "models": fitted_models,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
        },
        path,
    )


if __name__ == "__main__":
    X, y = load_data()
    print(f"Loaded {len(X)} digit images, {X.shape[1]} pixels each (8x8), 10 classes.\n")

    results, fitted_models, split_data = evaluate_models(X, y)

    save_results(results)
    save_artifacts(fitted_models, split_data)
    print("\nSaved model_results.json and artifacts.joblib")
