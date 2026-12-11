"""
Created on Sat Feb 27 23:07:51 2021

@author: Divy

Utility to randomly remove excess dataset files down to a target count.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_target_files(folder_path: Path, all_files: bool = False) -> list[Path]:
    """Return sorted regular non-hidden files directly inside folder_path."""
    return sorted(
        path
        for path in folder_path.iterdir()
        if path.is_file()
        and not path.name.startswith(".")
        and (all_files or path.suffix.lower() in SUPPORTED_EXTENSIONS)
    )


def remove_excess_files(
    folder_path: Path,
    target_count: int = 500,
    seed: int | None = None,
    dry_run: bool = False,
    all_files: bool = False,
) -> list[Path]:
    """Randomly delete files in folder_path until at most target_count remain."""
    if target_count < 0:
        raise ValueError(f"target_count must be non-negative, got {target_count}")
    if not folder_path.exists():
        raise FileNotFoundError(f"Input folder does not exist: {folder_path}")
    if not folder_path.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {folder_path}")

    files = list_target_files(folder_path, all_files=all_files)
    num_to_remove = max(0, len(files) - target_count)
    if num_to_remove == 0:
        return []

    rng = random.Random(seed)
    selected = rng.sample(files, k=num_to_remove)
    if not dry_run:
        for file_path in selected:
            file_path.unlink()

    return selected


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for excess data removal."""
    parser = argparse.ArgumentParser(
        description="Randomly remove excess files in a folder down to a target count."
    )
    parser.add_argument(
        "-f",
        "--folder",
        type=Path,
        default=Path("Downloads/Dataset/melanoma"),
        help="Path to the folder containing files to trim.",
    )
    parser.add_argument(
        "-n",
        "--target-count",
        type=int,
        default=500,
        help="Maximum number of files to keep (default: 500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible file selection.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report how many files would be removed without deleting them.",
    )
    parser.add_argument(
        "--all-files",
        action="store_true",
        help="Include non-image files (excluding hidden files) when counting/removing.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for excess file removal."""
    args = parse_args(argv)
    try:
        removed = remove_excess_files(
            folder_path=args.folder,
            target_count=args.target_count,
            seed=args.seed,
            dry_run=args.dry_run,
            all_files=args.all_files,
        )
    except (FileNotFoundError, NotADirectoryError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    action = "Would remove" if args.dry_run else "Removed"
    print(f"{action} {len(removed)} file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
