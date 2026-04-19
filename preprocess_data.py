import json
from pathlib import Path

try:
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
except ModuleNotFoundError:
    from keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = (64, 64)
BATCH_SIZE = 32
NUM_CLASSES = 4


def resolve_dataset_root(base_dir):
    """Find dataset root under common names."""
    candidates = [base_dir / "dataset", base_dir / "Dataset"]
    for root in candidates:
        if root.is_dir():
            return root
    raise FileNotFoundError("Could not find dataset folder under dataset or Dataset")


def prepare_generators(dataset_root):
    """Create train/validation generators with augmentation on train data."""
    train_dir = Path(dataset_root) / "train"
    val_dir = Path(dataset_root) / "val"

    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError(f"Missing train/val folders in {dataset_root}")

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
    )

    val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_generator = train_datagen.flow_from_directory(
        directory=str(train_dir),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=True,
    )

    val_generator = val_datagen.flow_from_directory(
        directory=str(val_dir),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )

    if len(train_generator.class_indices) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} classes, found {len(train_generator.class_indices)}: "
            f"{train_generator.class_indices}"
        )

    if train_generator.class_indices != val_generator.class_indices:
        raise ValueError(
            f"Class mapping mismatch. Train: {train_generator.class_indices}, "
            f"Val: {val_generator.class_indices}"
        )

    return train_generator, val_generator


def save_preprocess_metadata(dataset_root, train_generator, val_generator):
    """Save class mapping and sample counts for reproducibility."""
    output_dir = Path("outputs") / "preprocess"
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "dataset_root": str(dataset_root),
        "image_size": list(IMG_SIZE),
        "batch_size": BATCH_SIZE,
        "num_classes": NUM_CLASSES,
        "class_indices": train_generator.class_indices,
        "train_samples": int(train_generator.samples),
        "val_samples": int(val_generator.samples),
    }

    metadata_path = output_dir / "preprocess_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata_path


def main():
    base_dir = Path.cwd()
    dataset_root = resolve_dataset_root(base_dir)
    train_generator, val_generator = prepare_generators(dataset_root)
    metadata_path = save_preprocess_metadata(dataset_root, train_generator, val_generator)

    print("\nPreprocessing generators are ready.")
    print(f"Dataset root: {dataset_root}")
    print(f"Class indices: {train_generator.class_indices}")
    print(f"Train samples: {train_generator.samples}")
    print(f"Validation samples: {val_generator.samples}")
    print(f"Saved metadata: {metadata_path}")


if __name__ == "__main__":
    main()
