from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
except ModuleNotFoundError:
    from keras.models import load_model
    from keras.preprocessing.image import ImageDataGenerator


IMG_SIZE = (64, 64)
BATCH_SIZE = 32
DEFAULT_CLASS_NAMES = ["open", "closed", "yawn", "no_yawn"]


def resolve_dataset_root(base_dir):
    """Find dataset root under common names."""
    candidates = [base_dir / "dataset", base_dir / "Dataset"]
    for root in candidates:
        if root.is_dir():
            return root
    raise FileNotFoundError("Could not find dataset folder under dataset or Dataset")


def load_model_class_order(base_dir):
    """Load class order used during training from preprocess metadata."""
    metadata_path = base_dir / "outputs" / "preprocess" / "preprocess_metadata.json"
    if not metadata_path.exists():
        return DEFAULT_CLASS_NAMES

    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    class_indices = metadata.get("class_indices", {})
    if not class_indices:
        return DEFAULT_CLASS_NAMES

    ordered = [
        class_name
        for class_name, _idx in sorted(class_indices.items(), key=lambda item: int(item[1]))
    ]
    return ordered


def build_test_generator(test_dir, class_order):
    """Create test generator with normalized inputs in model class order."""
    available_dirs = [p.name for p in test_dir.iterdir() if p.is_dir()]
    lower_to_actual = {name.lower(): name for name in available_dirs}

    normalized_order = [class_name.lower() for class_name in class_order]

    missing = [cls for cls in normalized_order if cls not in lower_to_actual]
    if missing:
        raise ValueError(f"Missing expected classes in test folder: {missing}. Available: {available_dirs}")

    ordered_actual_classes = [lower_to_actual[cls] for cls in normalized_order]

    test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    test_generator = test_datagen.flow_from_directory(
        directory=str(test_dir),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        classes=ordered_actual_classes,
        class_mode="categorical",
        shuffle=False,
    )

    return test_generator


def save_evaluation_outputs(test_accuracy, report_text, cm, output_dir, report_class_names):
    """Save evaluation metrics and confusion matrix for later viewing."""
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "test_metrics.txt"
    report_path = output_dir / "classification_report.txt"
    cm_plot_path = output_dir / "confusion_matrix.png"

    with metrics_path.open("w", encoding="utf-8") as f:
        f.write(f"Test Accuracy: {test_accuracy * 100:.2f}%\n")

    with report_path.open("w", encoding="utf-8") as f:
        f.write(report_text)

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(report_class_names))
    plt.xticks(tick_marks, report_class_names, rotation=45)
    plt.yticks(tick_marks, report_class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    threshold = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
            )

    plt.tight_layout()
    plt.savefig(cm_plot_path, dpi=150)
    plt.close()

    return metrics_path, report_path, cm_plot_path


def main():
    base_dir = Path.cwd()
    dataset_root = resolve_dataset_root(base_dir)
    class_order = load_model_class_order(base_dir)
    report_class_names = [class_name.lower() for class_name in class_order]

    test_dir = dataset_root / "test"
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Test folder not found: {test_dir}")

    model_path = base_dir / "outputs" / "models" / "drowsiness_model.h5"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = load_model(model_path)
    test_generator = build_test_generator(test_dir, class_order)

    test_loss, test_accuracy = model.evaluate(test_generator, verbose=1)
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

    test_generator.reset()
    y_prob = model.predict(test_generator, verbose=1)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = test_generator.classes

    report_text = classification_report(y_true, y_pred, target_names=report_class_names, digits=4)
    print("\nClassification Report:")
    print(report_text)

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(report_class_names)))

    output_dir = base_dir / "outputs" / "evaluation"
    metrics_path, report_path, cm_plot_path = save_evaluation_outputs(
        test_accuracy,
        report_text,
        cm,
        output_dir,
        report_class_names,
    )

    print("Saved evaluation outputs:")
    print(f"- {metrics_path}")
    print(f"- {report_path}")
    print(f"- {cm_plot_path}")


if __name__ == "__main__":
    main()
