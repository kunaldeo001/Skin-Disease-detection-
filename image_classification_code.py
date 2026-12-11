"""
Created on Fri Feb 26 14:11:36 2021

@author: Divy

Train and export a TFLite image classification model for skin disease detection.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def train_and_export(
    data_dir: Path,
    export_dir: Path = Path("."),
    train_split: float = 0.8,
    dropout_rate: float = 0.1,
    quantize: bool = True,
) -> tuple[float, float]:
    """Train an image classifier from data_dir and export TFLite model artifacts."""
    if not 0.0 < train_split < 1.0:
        raise ValueError(f"train_split must be between 0 and 1, got {train_split}")
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError(f"dropout_rate must be in [0, 1), got {dropout_rate}")
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")
    if not data_dir.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {data_dir}")

    try:
        import tensorflow as tf
        from tflite_model_maker import (
            ExportFormat,
            ImageClassifierDataLoader,
            configs,
            image_classifier,
        )
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow 2.x and tflite_model_maker are required to train and export."
        ) from exc

    if not tf.__version__.startswith("2"):
        raise RuntimeError(f"TensorFlow 2.x is required, found {tf.__version__}")

    export_dir.mkdir(parents=True, exist_ok=True)

    data = ImageClassifierDataLoader.from_folder(str(data_dir))
    train_data, test_data = data.split(train_split)

    model = image_classifier.create(train_data, dropout_rate=dropout_rate)
    loss, accuracy = model.evaluate(test_data)

    export_target = str(export_dir)
    model.export(export_dir=export_target)
    model.export(export_dir=export_target, export_format=ExportFormat.LABEL)

    if quantize:
        config = configs.QuantizationConfig.create_full_integer_quantization(
            representative_data=test_data,
            is_integer_only=True,
        )
        model.export(
            export_dir=export_target,
            tflite_filename="model_quant.tflite",
            quantization_config=config,
        )

    return float(loss), float(accuracy)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for model training and TFLite export."""
    parser = argparse.ArgumentParser(
        description="Train and export a TFLite skin disease image classifier."
    )
    parser.add_argument(
        "-d",
        "--data-dir",
        type=Path,
        default=Path("Downloads/Dataset"),
        help="Path to the labeled image dataset folder.",
    )
    parser.add_argument(
        "-e",
        "--export-dir",
        type=Path,
        default=Path("."),
        help="Directory where model.tflite and labels.txt are exported.",
    )
    parser.add_argument(
        "--train-split",
        type=float,
        default=0.8,
        help="Fraction of data used for training (default: 0.8).",
    )
    parser.add_argument(
        "--dropout-rate",
        type=float,
        default=0.1,
        help="Dropout rate used during classifier training (default: 0.1).",
    )
    parser.add_argument(
        "--no-quantize",
        action="store_true",
        help="Skip exporting the full-integer quantized model_quant.tflite.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for training and exporting the classifier."""
    args = parse_args(argv)
    try:
        loss, accuracy = train_and_export(
            data_dir=args.data_dir,
            export_dir=args.export_dir,
            train_split=args.train_split,
            dropout_rate=args.dropout_rate,
            quantize=not args.no_quantize,
        )
    except (FileNotFoundError, NotADirectoryError, ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Evaluation loss={loss:.4f}, accuracy={accuracy:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
