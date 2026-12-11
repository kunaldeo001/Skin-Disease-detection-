"""
Created on Sat Feb 27 21:25:46 2021

@author: Divy

Image data augmentation utility for balancing skin disease image datasets.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def random_rotation(
    image_array: np.ndarray,
    max_angle: float = 25.0,
    rng: random.Random | None = None,
) -> np.ndarray:
    """Rotate an image array by a random angle within [-max_angle, max_angle] degrees."""
    generator = rng or random
    angle = generator.uniform(-max_angle, max_angle)
    rotated = Image.fromarray(image_array).rotate(
        angle, resample=Image.Resampling.BILINEAR
    )
    return np.asarray(rotated, dtype=np.uint8)


def random_noise(
    image_array: np.ndarray,
    std: float = 12.0,
    np_rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add zero-mean Gaussian noise (in 0-255 pixel scale) to a uint8 image array."""
    generator = np_rng or np.random.default_rng()
    noise = generator.normal(loc=0.0, scale=std, size=image_array.shape)
    noisy = np.clip(image_array.astype(np.float32) + noise, 0, 255)
    return noisy.astype(np.uint8)


def horizontal_flip(image_array: np.ndarray) -> np.ndarray:
    """Flip an image array horizontally."""
    return np.ascontiguousarray(image_array[:, ::-1])


def list_image_files(folder_path: Path) -> list[Path]:
    """Return sorted image file paths directly inside folder_path."""
    return sorted(
        path
        for path in folder_path.iterdir()
        if path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def apply_random_transforms(
    image_array: np.ndarray,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Apply a random non-empty sequence of distinct transformations to an image."""
    transforms: list[Callable[[np.ndarray], np.ndarray]] = [
        lambda img: random_rotation(img, rng=rng),
        lambda img: random_noise(img, np_rng=np_rng),
        horizontal_flip,
    ]
    count = rng.randint(1, len(transforms))
    chosen = rng.sample(transforms, k=count)

    transformed = image_array.copy()
    for transform in chosen:
        transformed = transform(transformed)
    return transformed


def _next_output_path(output_dir: Path, start_index: int) -> tuple[Path, int]:
    """Find the next non-colliding augmented image path starting at start_index."""
    index = start_index
    while True:
        candidate = output_dir / f"augmented_image_{index}.jpg"
        if not candidate.exists():
            return candidate, index + 1
        index += 1


def augment_folder(
    folder_path: Path,
    target_count: int = 500,
    output_dir: Path | None = None,
    seed: int | None = None,
) -> list[Path]:
    """Augment images in folder_path until at least target_count images exist."""
    if target_count < 0:
        raise ValueError(f"target_count must be non-negative, got {target_count}")
    if not folder_path.exists():
        raise FileNotFoundError(f"Input folder does not exist: {folder_path}")
    if not folder_path.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {folder_path}")

    images = list_image_files(folder_path)
    num_to_generate = max(0, target_count - len(images))
    if num_to_generate == 0:
        return []
    if not images:
        raise ValueError(f"No supported image files found in {folder_path}")

    destination = output_dir or folder_path
    destination.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    created_paths: list[Path] = []
    next_index = 1
    for _ in range(num_to_generate):
        source_path = rng.choice(images)
        with Image.open(source_path) as img:
            normalized = ImageOps.exif_transpose(img).convert("RGB")
            image_array = np.asarray(normalized, dtype=np.uint8)

        transformed = apply_random_transforms(image_array, rng=rng, np_rng=np_rng)
        out_path, next_index = _next_output_path(destination, next_index)
        Image.fromarray(transformed).save(out_path, format="JPEG", quality=95)
        created_paths.append(out_path)

    return created_paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for image augmentation."""
    parser = argparse.ArgumentParser(
        description="Augment image files in a folder up to a target file count."
    )
    parser.add_argument(
        "-f",
        "--folder",
        type=Path,
        default=Path("Downloads/Dataset/vascular lesions"),
        help="Path to the folder containing source images.",
    )
    parser.add_argument(
        "-n",
        "--target-count",
        type=int,
        default=500,
        help="Desired minimum number of images after augmentation (default: 500).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory (defaults to the input folder).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible augmentations.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for image data augmentation."""
    args = parse_args(argv)
    try:
        created = augment_folder(
            folder_path=args.folder,
            target_count=args.target_count,
            output_dir=args.output_dir,
            seed=args.seed,
        )
    except (FileNotFoundError, NotADirectoryError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Generated {len(created)} augmented image(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
