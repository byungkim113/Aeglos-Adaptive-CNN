"""An optional host retry for isolated original photos. Requires the Accuracy preset."""
import time
import numpy as np
from PIL import Image, ImageOps

# Two logits added in Accuracy mode. Fixed before the new photo evaluation.
RETRY_MARGIN = 2 * 76303


def views(image):
    """Match the demo's center crop and use the middle half for a second view."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    w, h = rgb.size
    side = min(w, h)

    def resize(x, y, s):
        small = rgb.crop((x, y, x+s, y+s)).resize((32, 32), Image.Resampling.BOX)
        return np.ascontiguousarray(small, dtype=np.uint8)

    normal = resize((w-side)//2, (h-side)//2, side)
    half = round(side/2)
    zoom = resize(round((w-half)/2), round((h-half)/2), half) if side >= 64 else None
    return normal, zoom


def validate(row):
    if (row["magic"] != 0xA5 or row["overflow"] or row["exit"] != 4 or
            row["cycles"] != 282620 or row["margin"] < 0 or row["cls"] not in range(4)):
        raise RuntimeError("Expected a valid mirrored response from the 16-lane Accuracy build")


def resolve(first, second=None):
    validate(first)
    retried = first["margin"] < RETRY_MARGIN and second is not None
    if retried:
        validate(second)
    won = retried and second["margin"] > first["margin"]
    return dict(cls=second["cls"] if won else first["cls"], retried=retried, zoom_won=won,
                margin=second["margin"] if won else first["margin"],
                cycles=first["cycles"] + (second["cycles"] if retried else 0))


def classify(device, image):
    normal, zoom = views(image)
    start = time.perf_counter()
    first = device.classify(normal)
    validate(first)
    second = None
    if zoom is not None and first["margin"] < RETRY_MARGIN:
        second = device.classify(zoom)
    return dict(resolve(first, second), elapsed_ms=1000*(time.perf_counter()-start))


def run_images(device, folder, classes, core_hz):
    from pathlib import Path
    files = [f for f in sorted(Path(folder).rglob("*")) if f.is_file() and
             f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")]
    if not files:
        raise ValueError("No input images found")
    device.set_mode("accuracy")
    correct = labeled = retries = cycles = 0
    for path in files:
        with Image.open(path) as image:
            result = classify(device, image)
        retries += int(result["retried"])
        cycles += result["cycles"]
        guess = classes[result["cls"]]
        label = path.parent.name.lower()
        if label in classes:
            labeled += 1
            correct += int(label == guess)
        print(f"{path.name} {guess} retry={result['retried']} zoom_won={result['zoom_won']} "
              f"core={result['cycles']*1000/core_hz:.3f} ms elapsed={result['elapsed_ms']:.3f} ms")
    print(f"{len(files)} images, {retries} retries, mean core {cycles*1000/core_hz/len(files):.3f} ms")
    if labeled:
        print(f"{correct}/{labeled} correct")
