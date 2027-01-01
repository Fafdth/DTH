"""RP-281 training geometry and orientation controls, in queue order."""

from statistics import median

from PIL import Image

from lrfgvc.data import resized_shape

# (use full frame, enable the standard random horizontal flip)
RP_VIEWS = {
    "crop-flip": (False, True),
    "crop-upright": (False, False),
    "full-flip": (True, True),
    "full-upright": (True, False),
}


def crop_geometry(root, training_rows, short, size):
    """Measure the area visible after the baseline crop from training image headers."""
    retained = []
    for path, _, split in training_rows:
        if split != "train":
            raise ValueError("Crop geometry requires development training images")
        with Image.open(root / path) as image:
            w, h = resized_shape(*image.size, short)
        retained.append(size * size / (w * h))
    return {
        "images": len(retained),
        "short": short,
        "crop": size,
        "median_retained_pct": 100 * median(retained),
        "images_retaining_below_half": sum(value < 0.5 for value in retained),
    }
