from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}


def resolve_train_path(base_dir):
    """Find train path under dataset or Dataset."""
    candidates = [base_dir / "dataset" / "train", base_dir / "Dataset" / "train"]
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError("Could not find train folder in dataset/train or Dataset/train")


def count_images_in_class(class_path):
    """Return image count and skipped non-image count for one class folder."""
    image_count = 0
    skipped_count = 0

    for item in class_path.iterdir():
        if not item.is_file():
            continue
        if item.suffix.lower() in IMAGE_EXTENSIONS:
            image_count += 1
        else:
            skipped_count += 1

    return image_count, skipped_count


def analyze_dataset(train_path):
    """Count image distribution by class."""
    class_counts = {}
    skipped_counts = {}

    class_dirs = sorted([p for p in train_path.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
    if not class_dirs:
        raise ValueError(f"No class folders found in {train_path}")

    for class_dir in class_dirs:
        image_count, skipped_count = count_images_in_class(class_dir)
        class_counts[class_dir.name] = image_count
        skipped_counts[class_dir.name] = skipped_count

    return class_counts, skipped_counts


def build_report(class_counts, skipped_counts):
    """Create readable text report for class distribution."""
    total_images = sum(class_counts.values())
    lines = [
        "Class Distribution",
        "-" * 45,
        f"{'Class':<12}{'Images':>10}{'Percent':>12}{'Skipped':>11}",
        "-" * 45,
    ]

    for class_name, count in class_counts.items():
        percent = (count / total_images * 100) if total_images else 0
        skipped = skipped_counts.get(class_name, 0)
        lines.append(f"{class_name:<12}{count:>10}{percent:>11.2f}%{skipped:>11}")

    lines.extend([
        "-" * 45,
        f"{'Total':<12}{total_images:>10}",
    ])
    return "\n".join(lines)


def save_outputs(class_counts, skipped_counts, output_dir):
    """Save text, CSV, and bar chart for later viewing."""
    output_dir.mkdir(parents=True, exist_ok=True)

    report_path = output_dir / "class_distribution.txt"
    csv_path = output_dir / "class_distribution.csv"
    plot_path = output_dir / "class_distribution.png"

    report = build_report(class_counts, skipped_counts)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with report_path.open("w", encoding="utf-8") as f:
        f.write(f"Generated on: {timestamp}\n\n")
        f.write(report + "\n")

    total_images = sum(class_counts.values())
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("class_name,image_count,percentage,skipped_non_image\n")
        for class_name, count in class_counts.items():
            percent = (count / total_images * 100) if total_images else 0
            skipped = skipped_counts.get(class_name, 0)
            f.write(f"{class_name},{count},{percent:.2f},{skipped}\n")

    labels = list(class_counts.keys())
    values = list(class_counts.values())

    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, values)
    plt.title("Image Count Per Class")
    plt.xlabel("Class")
    plt.ylabel("Number of Images")
    plt.grid(axis="y", linestyle="--", alpha=0.4)

    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            str(value),
            ha="center",
            va="bottom",
        )

    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()

    return report_path, csv_path, plot_path


def main():
    base_dir = Path.cwd()
    train_path = resolve_train_path(base_dir)
    class_counts, skipped_counts = analyze_dataset(train_path)

    print("\n" + build_report(class_counts, skipped_counts))

    output_dir = base_dir / "outputs" / "eda"
    report_path, csv_path, plot_path = save_outputs(class_counts, skipped_counts, output_dir)

    print("\nSaved EDA outputs:")
    print(f"- {report_path}")
    print(f"- {csv_path}")
    print(f"- {plot_path}")


if __name__ == "__main__":
    main()
