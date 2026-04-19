import argparse
import csv
import random
import shutil
from datetime import datetime
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}


def detect_source_train(base_dir):
    """Find source train folder from common dataset names."""
    candidates = [base_dir / "Dataset" / "train", base_dir / "dataset" / "train"]
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError("Could not find source train folder in Dataset/train or dataset/train")


def parse_args():
    """Parse CLI options for dataset splitting."""
    parser = argparse.ArgumentParser(description="Split one train folder into train/val/test")
    parser.add_argument("--source-train", default=None, help="Path to source train folder")
    parser.add_argument("--output-root", default="dataset", help="Output root for train/val/test")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Train split ratio")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def save_split_summary(rows, output_dir):
    """Save split summary CSV and text report for later viewing."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "split_summary.csv"
    txt_path = output_dir / "split_summary.txt"

    total_train = sum(row["train"] for row in rows)
    total_val = sum(row["val"] for row in rows)
    total_test = sum(row["test"] for row in rows)
    total_images = sum(row["total_images"] for row in rows)
    total_skipped = sum(row["skipped_non_image"] for row in rows)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["class_name", "total_images", "train", "val", "test", "skipped_non_image"],
        )
        writer.writeheader()
        writer.writerows(rows)

    with txt_path.open("w", encoding="utf-8") as f:
        f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("Split Summary\n")
        f.write("-" * 58 + "\n")
        f.write(f"{'Class':<14}{'Total':>8}{'Train':>8}{'Val':>8}{'Test':>8}{'Skip':>8}\n")
        f.write("-" * 58 + "\n")
        for row in rows:
            f.write(
                f"{row['class_name']:<14}{row['total_images']:>8}{row['train']:>8}"
                f"{row['val']:>8}{row['test']:>8}{row['skipped_non_image']:>8}\n"
            )
        f.write("-" * 58 + "\n")
        f.write(
            f"{'TOTAL':<14}{total_images:>8}{total_train:>8}{total_val:>8}{total_test:>8}{total_skipped:>8}\n"
        )

    return csv_path, txt_path


def main():
    args = parse_args()
    base_dir = Path.cwd()
    source_train = Path(args.source_train) if args.source_train else detect_source_train(base_dir)
    output_root = Path(args.output_root)

    split_total = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(split_total - 1.0) > 1e-9:
        raise ValueError("train-ratio + val-ratio + test-ratio must sum to 1.0")

    output_train = output_root / "train"
    if source_train.resolve() == output_train.resolve():
        raise ValueError("Source and destination train folder are identical. Choose a different --output-root")

    random.seed(args.seed)

    class_dirs = sorted([p for p in source_train.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
    if not class_dirs:
        raise ValueError(f"No class folders found in source train directory: {source_train}")

    summary_rows = []

    for class_dir in class_dirs:
        all_files = [p for p in class_dir.iterdir() if p.is_file()]
        image_files = [p for p in all_files if p.suffix.lower() in IMAGE_EXTENSIONS]
        skipped_non_image = len(all_files) - len(image_files)

        random.shuffle(image_files)

        train_end = int(len(image_files) * args.train_ratio)
        val_end = int(len(image_files) * (args.train_ratio + args.val_ratio))

        split_map = {
            "train": image_files[:train_end],
            "val": image_files[train_end:val_end],
            "test": image_files[val_end:],
        }

        for split_name, files in split_map.items():
            dst_dir = output_root / split_name / class_dir.name
            dst_dir.mkdir(parents=True, exist_ok=True)

            for src in files:
                dst = dst_dir / src.name
                if src.resolve() == dst.resolve():
                    continue
                shutil.copy2(src, dst)

        summary_rows.append(
            {
                "class_name": class_dir.name,
                "total_images": len(image_files),
                "train": len(split_map["train"]),
                "val": len(split_map["val"]),
                "test": len(split_map["test"]),
                "skipped_non_image": skipped_non_image,
            }
        )

    split_output_dir = Path("outputs") / "split"
    csv_path, txt_path = save_split_summary(summary_rows, split_output_dir)

    print(f"Source train: {source_train}")
    print(f"Split output root: {output_root}")
    print(f"Saved split summary CSV: {csv_path}")
    print(f"Saved split summary text: {txt_path}")


if __name__ == "__main__":
    main()