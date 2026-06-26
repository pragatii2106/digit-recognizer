"""
visualize.py

Reads model_results.json and artifacts.joblib (both written by
train.py) and produces five charts:

  1. sample_digits.png       — what the raw data actually looks like
  2. model_comparison.png    — accuracy of all four models, side by side
  3. confusion_matrix.png    — where the best model's mistakes land
  4. misclassified_digits.png— the ACTUAL images the best model got wrong
  5. logistic_regression_coefficients.png
                              — what Logistic Regression "looks for"
                                to recognize each digit, made visible

That last one is the most important chart here. A trained model is
just 640 floating-point numbers (64 pixels x 10 digit classes) — this
reshapes them back into 8x8 images so you can actually see what the
model learned, instead of treating it as an unreadable black box.
"""

import json

import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def load_results(path="model_results.json"):
    with open(path) as f:
        return json.load(f)


def load_artifacts(path="artifacts.joblib"):
    return joblib.load(path)


def plot_sample_digits(out_path="sample_digits.png", n=25):
    digits = load_digits()
    rng = np.random.RandomState(42)
    indices = rng.choice(len(digits.images), size=n, replace=False)

    fig, axes = plt.subplots(5, 5, figsize=(7, 7))
    for ax, idx in zip(axes.flat, indices):
        ax.imshow(digits.images[idx], cmap="gray_r")
        ax.set_title(str(digits.target[idx]), fontsize=10)
        ax.axis("off")

    fig.suptitle("Sample Images from the Digits Dataset (true label above each)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved {out_path}")


def plot_model_comparison(results, out_path="model_comparison.png"):
    names = list(results.keys())
    test_acc = [results[n]["test_accuracy"] for n in names]
    cv_mean = [results[n]["cv_mean_accuracy"] for n in names]
    cv_std = [results[n]["cv_std_accuracy"] for n in names]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(x - width / 2, cv_mean, width, yerr=cv_std, capsize=4, label="Cross-val (train set)")
    ax.bar(x + width / 2, test_acc, width, label="Held-out test set")

    ax.set_ylabel("Accuracy")
    ax.set_title("Model Comparison: Handwritten Digit Classification")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0.9, 1.01)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved {out_path}")


def get_best_model_name(results):
    return max(results, key=lambda name: results[name]["test_accuracy"])


def plot_confusion_matrix(artifacts, results, out_path="confusion_matrix.png"):
    best_name = get_best_model_name(results)
    model = artifacts["models"][best_name]
    X_test, y_test = artifacts["X_test"], artifacts["y_test"]

    preds = model.predict(X_test)
    cm = confusion_matrix(y_test, preds)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ConfusionMatrixDisplay(cm, display_labels=range(10)).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix — {best_name}\n(test accuracy: {results[best_name]['test_accuracy']:.4f})")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved {out_path}")
    return best_name, cm


def plot_misclassified(artifacts, results, out_path="misclassified_digits.png", max_examples=15):
    best_name = get_best_model_name(results)
    model = artifacts["models"][best_name]
    X_test, y_test = artifacts["X_test"], artifacts["y_test"]

    preds = model.predict(X_test)
    wrong_idx = np.where(preds != y_test)[0]

    if len(wrong_idx) == 0:
        print(f"{best_name} made zero mistakes on the test set — nothing to plot.")
        return

    show_idx = wrong_idx[:max_examples]
    n_cols = 5
    n_rows = -(-len(show_idx) // n_cols)  # ceiling division

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 1.6, n_rows * 1.8))
    axes = np.atleast_1d(axes).flatten()

    for ax, idx in zip(axes, show_idx):
        image = X_test[idx].reshape(8, 8)
        ax.imshow(image, cmap="gray_r")
        ax.set_title(f"True: {y_test[idx]}\nPred: {preds[idx]}", fontsize=9)
        ax.axis("off")

    for ax in axes[len(show_idx):]:
        ax.axis("off")

    fig.suptitle(f"{best_name} — {len(wrong_idx)} mistake(s) out of {len(y_test)} test images")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved {out_path} ({len(wrong_idx)} total mistakes, showing up to {max_examples})")


def plot_logistic_regression_coefficients(artifacts, out_path="logistic_regression_coefficients.png"):
    """
    LogisticRegression on a 10-class problem learns one coefficient
    vector per class (one-vs-rest): "how much does each pixel push
    toward / away from this digit?" Each vector has 64 numbers — one
    per pixel — so reshaping it back to 8x8 turns it into an image of
    what the model is actually looking for.
    """
    model = artifacts["models"]["Logistic Regression"]
    coefs = model.coef_  # shape: (10, 64)

    fig, axes = plt.subplots(2, 5, figsize=(11, 5))
    vmax = np.abs(coefs).max()

    for digit, ax in enumerate(axes.flat):
        image = coefs[digit].reshape(8, 8)
        im = ax.imshow(image, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(f"Digit {digit}")
        ax.axis("off")

    fig.suptitle(
        "What Logistic Regression Learned to Look For, Per Digit\n"
        "(red = pixel increases confidence, blue = pixel decreases it)"
    )
    fig.colorbar(im, ax=axes, shrink=0.7, label="Coefficient weight")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


if __name__ == "__main__":
    results = load_results()
    artifacts = load_artifacts()

    plot_sample_digits()
    plot_model_comparison(results)
    best_name, cm = plot_confusion_matrix(artifacts, results)
    plot_misclassified(artifacts, results)
    plot_logistic_regression_coefficients(artifacts)

    print(f"\nBest model: {best_name} (test accuracy: {results[best_name]['test_accuracy']:.4f})")
