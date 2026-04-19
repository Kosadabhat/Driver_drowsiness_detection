import csv
from pathlib import Path

import matplotlib.pyplot as plt

try:
    from tensorflow.keras.callbacks import EarlyStopping
except ModuleNotFoundError:
    from keras.callbacks import EarlyStopping

from model_def import build_cnn_model
from preprocess_data import prepare_generators, resolve_dataset_root


def save_history(history, output_dir):
    """Save training history as CSV and plots for later viewing."""
    output_dir.mkdir(parents=True, exist_ok=True)

    history_path = output_dir / "history.csv"
    acc_plot_path = output_dir / "accuracy.png"
    loss_plot_path = output_dir / "loss.png"

    keys = list(history.history.keys())
    epochs = len(history.history.get("loss", []))

    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch"] + keys)
        for epoch_idx in range(epochs):
            row = [epoch_idx + 1] + [history.history[key][epoch_idx] for key in keys]
            writer.writerow(row)

    plt.figure(figsize=(8, 5))
    plt.plot(history.history.get("accuracy", []), label="Train Accuracy")
    plt.plot(history.history.get("val_accuracy", []), label="Validation Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(acc_plot_path, dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history.history.get("loss", []), label="Train Loss")
    plt.plot(history.history.get("val_loss", []), label="Validation Loss")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(loss_plot_path, dpi=150)
    plt.close()

    return history_path, acc_plot_path, loss_plot_path


def main():
    base_dir = Path.cwd()
    dataset_root = resolve_dataset_root(base_dir)
    train_generator, val_generator = prepare_generators(dataset_root)

    model = build_cnn_model(input_shape=(64, 64, 3), num_classes=4, dropout_rate=0.5)

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    )

    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=12,
        callbacks=[early_stop],
        verbose=1,
    )

    model_dir = base_dir / "outputs" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "drowsiness_model.h5"
    model.save(model_path)

    training_output_dir = base_dir / "outputs" / "training"
    history_path, acc_plot_path, loss_plot_path = save_history(history, training_output_dir)

    print("\nTraining completed.")
    print(f"Saved model: {model_path}")
    print(f"Saved history CSV: {history_path}")
    print(f"Saved accuracy plot: {acc_plot_path}")
    print(f"Saved loss plot: {loss_plot_path}")


if __name__ == "__main__":
    main()
