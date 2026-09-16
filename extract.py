from pathlib import Path
import argparse

import numpy as np
from PIL import Image


def to_image_array(image: np.ndarray) -> np.ndarray:
    """Convert one image to an array format supported by PIL."""
    if image.ndim == 3 and image.shape[0] in (1, 3, 4):
        image = np.moveaxis(image, 0, -1)
    if image.ndim == 3 and image.shape[-1] == 1:
        image = image[..., 0]

    if image.dtype != np.uint8:
        image = image.astype(np.float32)
        if image.max() <= 1:
            image *= 255
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def extract_directory(input_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    for npz_path in sorted(input_dir.glob("*.npz")):
        with np.load(npz_path) as data:
            if "image" not in data:
                print(f"Skipping {npz_path.name}: no 'image' array")
                continue

            images = data["image"]
            labels = data["label"] if "label" in data else None
            dataset_dir = output_dir / npz_path.stem
            dataset_dir.mkdir(exist_ok=True)

            if images.ndim == 3:
                images = images[None, ...]

            for index, image in enumerate(images):
                label_suffix = f"_label{labels[index]}" if labels is not None else ""
                filename = f"{index:05d}{label_suffix}.png"
                Image.fromarray(to_image_array(image)).save(dataset_dir / filename)

            print(f"Extracted {len(images)} images from {npz_path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract images from all NPZ files in a directory."
    )
    parser.add_argument(
        "input_dir", nargs="?", type=Path, default=Path("data/diffusion_data")
    )
    parser.add_argument(
        "output_dir", nargs="?", type=Path, default=Path("extracted_images")
    )
    args = parser.parse_args()
    extract_directory(args.input_dir, args.output_dir)
