import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import piexif
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def exif_bytes(dt, make="Apple", model="iPhone 14"):
    exif_dict = {
        "0th": {piexif.ImageIFD.Make: make, piexif.ImageIFD.Model: model},
        "Exif": {piexif.ExifIFD.DateTimeOriginal: dt.strftime("%Y:%m:%d %H:%M:%S")},
    }
    return piexif.dump(exif_dict)


def _to_dms_rational(value):
    value = abs(value)
    degrees = int(value)
    minutes_float = (value - degrees) * 60
    minutes = int(minutes_float)
    seconds = round((minutes_float - minutes) * 60 * 100)
    return ((degrees, 1), (minutes, 1), (seconds, 100))


def gps_exif_bytes(dt, lat, lon, make="Apple", model="iPhone 14"):
    exif_dict = {
        "0th": {piexif.ImageIFD.Make: make, piexif.ImageIFD.Model: model},
        "Exif": {piexif.ExifIFD.DateTimeOriginal: dt.strftime("%Y:%m:%d %H:%M:%S")},
        "GPS": {
            piexif.GPSIFD.GPSLatitudeRef: "N" if lat >= 0 else "S",
            piexif.GPSIFD.GPSLatitude: _to_dms_rational(lat),
            piexif.GPSIFD.GPSLongitudeRef: "E" if lon >= 0 else "W",
            piexif.GPSIFD.GPSLongitude: _to_dms_rational(lon),
        },
    }
    return piexif.dump(exif_dict)


def sharp_image(seed, size=(800, 600)):
    rng = np.random.RandomState(seed)
    img = rng.randint(0, 255, (size[1], size[0], 3), dtype=np.uint8)
    img[::10, :, :] = 255
    img[:, ::10, :] = 0
    return Image.fromarray(img)


@pytest.fixture
def photo_dataset(tmp_path):
    """Build a small synthetic photo library covering every filter case:
    sharp originals, blurry shots, a burst, exact duplicates and
    screenshots. Returns (input_dir, expected_counts)."""
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    base_time = datetime(2025, 6, 1, 10, 0, 0)
    idx = 0

    n_sharp = 20
    for i in range(n_sharp):
        img = sharp_image(seed=i)
        dt = base_time + timedelta(days=i * 15)
        img.save(input_dir / f"photo_{idx:03d}.jpg", exif=exif_bytes(dt))
        idx += 1

    n_blurry = 5
    for i in range(n_blurry):
        img = sharp_image(seed=100 + i)
        arr = cv2.GaussianBlur(np.array(img), (25, 25), 15)
        dt = base_time + timedelta(days=i * 20, hours=3)
        Image.fromarray(arr).save(input_dir / f"blurry_{idx:03d}.jpg", exif=exif_bytes(dt))
        idx += 1

    n_burst = 6
    burst_arr = np.array(sharp_image(seed=999))
    burst_time = base_time + timedelta(days=200)
    for i in range(n_burst):
        arr = burst_arr.copy()
        arr[0:5, 0:5] = i * 40
        dt = burst_time + timedelta(seconds=i * 2)
        Image.fromarray(arr).save(input_dir / f"burst_{idx:03d}.jpg", exif=exif_bytes(dt))
        idx += 1

    n_dup = 3
    dup_img = sharp_image(seed=555)
    for i in range(n_dup):
        dt = base_time + timedelta(days=50)
        dup_img.save(input_dir / f"dup_{idx:03d}.jpg", exif=exif_bytes(dt))
        idx += 1

    n_screenshot = 2
    for i in range(n_screenshot):
        arr = np.random.RandomState(i).randint(200, 255, (2532, 1170, 3), dtype=np.uint8)
        Image.fromarray(arr).save(input_dir / f"Screenshot_{idx:03d}.jpg")
        idx += 1

    return {
        "dir": input_dir,
        "total": idx,
        "n_sharp": n_sharp,
        "n_blurry": n_blurry,
        "n_burst": n_burst,
        "n_dup": n_dup,
        "n_screenshot": n_screenshot,
    }
