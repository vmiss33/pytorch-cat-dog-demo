from __future__ import annotations

import argparse
import os
import random
import shutil
import stat
from pathlib import Path

try:
    from PIL import Image, UnidentifiedImageError
    PIL_AVAILABLE = True
except ModuleNotFoundError:
    PIL_AVAILABLE = False
    Image = None
    UnidentifiedImageError = OSError


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare Cats vs Dogs dataset into train/val/test folders."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("PetImages"),
        help="Source dataset root containing Cat/ and Dog/ folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/split"),
        help="Output root where train/val/test folders are created.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete output directory first if it already exists.",
    )
    return parser.parse_args()


def validate_ratios(train: float, val: float, test: float) -> None:
    total = train + val + test
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"Ratios must sum to 1.0, got {total:.6f}")
    if min(train, val, test) <= 0:
        raise ValueError("Ratios must be > 0.")


def find_class_dir(source_dir: Path, class_name: str) -> Path:
    direct = source_dir / class_name
    if direct.exists():
        return direct
    lower_map = {p.name.lower(): p for p in source_dir.iterdir() if p.is_dir()}
    found = lower_map.get(class_name.lower())
    if found is None:
        raise FileNotFoundError(
            f"Could not find class folder '{class_name}' under {source_dir}"
        )
    return found


def is_valid_image(path: Path) -> bool:
    if not PIL_AVAILABLE:
        return True
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, OSError):
        return False


def collect_valid_images(class_dir: Path) -> tuple[list[Path], int]:
    valid: list[Path] = []
    invalid_count = 0
    for path in class_dir.iterdir():
        if not path.is_file():
            continue
        if path.suffix.lower() not in VALID_EXTENSIONS:
            continue
        if is_valid_image(path):
            valid.append(path)
        else:
            invalid_count += 1
    return valid, invalid_count


def split_items(items: list[Path], train_ratio: float, val_ratio: float) -> tuple[list[Path], list[Path], list[Path]]:
    n_total = len(items)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    n_test = n_total - n_train - n_val
    train_items = items[:n_train]
    val_items = items[n_train : n_train + n_val]
    test_items = items[n_train + n_val : n_train + n_val + n_test]
    return train_items, val_items, test_items


def copy_split(items: list[Path], split_dir: Path) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    for path in items:
        shutil.copy2(path, split_dir / path.name)


def count_files(path: Path) -> int:
    return sum(1 for p in path.iterdir() if p.is_file())


def _rmtree_onerror(func, path, exc_info):
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        raise exc_info[1]


def remove_tree(path: Path) -> None:
    shutil.rmtree(path, onerror=_rmtree_onerror)


def main() -> None:
    args = parse_args()
    validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)

    source_dir = args.source_dir
    output_dir = args.output_dir

    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")

    if output_dir.exists():
        if args.clean:
            remove_tree(output_dir)
        elif any(output_dir.iterdir()):
            raise FileExistsError(
                f"Output directory {output_dir} is not empty. "
                "Use --clean to replace it."
            )

    rng = random.Random(args.seed)
    classes = ["Cat", "Dog"]

    print(f"Source: {source_dir}")
    print(f"Output: {output_dir}")
    print(
        "Ratios: "
        f"train={args.train_ratio:.2f}, val={args.val_ratio:.2f}, test={args.test_ratio:.2f}"
    )
    print(f"Seed: {args.seed}")
    if not PIL_AVAILABLE:
        print("Warning: Pillow is not installed; skipping corruption checks.")

    for class_name in classes:
        class_dir = find_class_dir(source_dir, class_name)
        class_key = class_name.lower()
        images, invalid_count = collect_valid_images(class_dir)
        rng.shuffle(images)

        train_items, val_items, test_items = split_items(
            images, args.train_ratio, args.val_ratio
        )

        copy_split(train_items, output_dir / "train" / class_key)
        copy_split(val_items, output_dir / "val" / class_key)
        copy_split(test_items, output_dir / "test" / class_key)

        print(
            f"{class_name}: valid={len(images)}, invalid={invalid_count}, "
            f"train={len(train_items)}, val={len(val_items)}, test={len(test_items)}"
        )

    print("\nFinal counts:")
    for split in ("train", "val", "test"):
        cat_count = count_files(output_dir / split / "cat")
        dog_count = count_files(output_dir / split / "dog")
        print(f"{split:<5} cat={cat_count:<6} dog={dog_count:<6} total={cat_count + dog_count}")


if __name__ == "__main__":
    main()
