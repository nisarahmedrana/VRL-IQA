"""Image I/O and reproducible native-resolution crops."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".jp2"}

def list_images(root):
    return sorted(p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)

def load_rgb(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)

def as_uint8(x):
    return np.rint(np.clip(x, 0, 1) * 255).astype(np.uint8)

def crop_rgb(image, size=331, rng=None):
    """No resizing. Edge-pad undersized images (documented fallback)."""
    if size < 1:
        raise ValueError("Crop size must be positive")
    h, w = image.shape[:2]
    ph, pw = max(0, size-h), max(0, size-w)
    if ph or pw:
        image = np.pad(image, ((ph//2, ph-ph//2), (pw//2, pw-pw//2), (0,0)), mode="edge")
    h, w = image.shape[:2]
    if rng is None:
        y, x = (h-size)//2, (w-size)//2
    else:
        y, x = rng.integers(h-size+1), rng.integers(w-size+1)
    return image[y:y+size, x:x+size].copy()
