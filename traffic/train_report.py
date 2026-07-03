"""
Train the traffic-sign CNN and produce clean evidence for the repo:
  - a per-epoch accuracy/loss log (results/traffic.txt)
  - a training-curve figure (results/traffic_accuracy.png)
  - the final held-out test accuracy

This wraps traffic.py's load_data/get_model so the reported numbers come from
the exact same model the graded script builds.

Usage:
    python train_report.py gtsrb
"""

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from traffic import EPOCHS, NUM_CATEGORIES, TEST_SIZE, get_model, load_data

RESULTS_DIR = os.path.join("..", "results")


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python train_report.py data_directory")

    tf.random.set_seed(42)
    np.random.seed(42)

    images, labels = load_data(sys.argv[1])
    print(f"Loaded {len(images)} images across {NUM_CATEGORIES} categories.")

    labels = tf.keras.utils.to_categorical(labels)
    x_train, x_test, y_train, y_test = train_test_split(
        np.array(images), np.array(labels), test_size=TEST_SIZE, random_state=42
    )

    model = get_model()
    history = model.fit(
        x_train, y_train, epochs=EPOCHS,
        validation_data=(x_test, y_test), verbose=2,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    log_path = os.path.join(RESULTS_DIR, "traffic.txt")
    with open(log_path, "w") as f:
        f.write("=== traffic: GTSRB German traffic-sign CNN (TensorFlow/Keras) ===\n")
        f.write(f"Dataset: {len(images)} images, {NUM_CATEGORIES} categories\n")
        f.write(f"Train/test split: {1 - TEST_SIZE:.0%}/{TEST_SIZE:.0%}, "
                f"epochs={EPOCHS}\n\n")
        f.write("Per-epoch training history:\n")
        f.write(f"{'epoch':>5} {'train_acc':>10} {'train_loss':>11} "
                f"{'val_acc':>9} {'val_loss':>9}\n")
        for i in range(EPOCHS):
            f.write(
                f"{i + 1:>5} "
                f"{history.history['accuracy'][i]:>10.4f} "
                f"{history.history['loss'][i]:>11.4f} "
                f"{history.history['val_accuracy'][i]:>9.4f} "
                f"{history.history['val_loss'][i]:>9.4f}\n"
            )
        f.write(f"\nFinal held-out TEST accuracy: {test_acc:.4f}\n")
        f.write(f"Final held-out TEST loss:     {test_loss:.4f}\n")
    print(f"Wrote {log_path}")

    # Plot training curves.
    epochs_range = range(1, EPOCHS + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs_range, history.history["accuracy"], "o-", label="train")
    ax1.plot(epochs_range, history.history["val_accuracy"], "s-", label="test")
    ax1.set_title("Accuracy"); ax1.set_xlabel("epoch"); ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax2.plot(epochs_range, history.history["loss"], "o-", label="train")
    ax2.plot(epochs_range, history.history["val_loss"], "s-", label="test")
    ax2.set_title("Loss"); ax2.set_xlabel("epoch"); ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig.suptitle(f"GTSRB traffic-sign CNN — final test acc {test_acc:.4f}")
    fig.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "traffic_accuracy.png")
    fig.savefig(fig_path, dpi=110)
    print(f"Wrote {fig_path}")
    print(f"\nFinal test accuracy: {test_acc:.4f}  loss: {test_loss:.4f}")


if __name__ == "__main__":
    main()
