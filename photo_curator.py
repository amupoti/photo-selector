#!/usr/bin/env python3
"""
photo_curator.py - Automatically curate a year's worth of photos down to
album-ready selection.

Pipeline (each stage only sees survivors of the previous one):
  1. Screenshot / document detection   (filename + resolution heuristics)
  2. Blur detection                    (Laplacian variance on grayscale)
  3. Semantic relevance/quality scoring (zero-shot CLIP, optional)
  4. Duplicate / burst detection        (perceptual hash + time window)
  5. Threshold selection                (even spread across the time range)

Within each output month folder, photos with GPS EXIF are further grouped
into subfolders by nearby-coordinate clustering, for every bucket, to
make manual review easier. Each folder name starts with the cluster's
earliest photo date (so folders keep sorting chronologically in a file
browser) and, since each cluster's centroid is reverse geocoded (via
OpenStreetMap Nominatim, with a local on-disk cache), a human-readable
place name, e.g. "2025-06-03_rubi"; a cluster that can't be geocoded
falls back to "<date>_location_NN". Use --no-geocode-locations to keep
plain dated/numbered folders and avoid the network lookups. Photos are
always COPIED, never moved. Output layout:

  <output>/keep/...
  <output>/removed/whatsapp/...
  <output>/removed/screenshot_or_document/...
  <output>/removed/blurry/...
  <output>/removed/low_relevance/...
  <output>/removed/duplicate/...
  <output>/removed/over_threshold/...
  <output>/report.csv

Usage:
  python3 photo_curator.py /path/to/photos /path/to/output --threshold 700

Run with --help for all options.
"""

import argparse
import csv
import json
import re
import shutil
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from typing import Optional, Tuple

import cv2
import imagehash
import numpy as np
import requests
from PIL import Image, ExifTags, ImageOps
from tqdm import tqdm

Image.MAX_IMAGE_PIXELS = None  # personal photos, avoid decompression-bomb false positives

EXIF_DATETIME_ORIGINAL = 36867
EXIF_DATETIME = 306
EXIF_EXIF_IFD = 0x8769
EXIF_GPS_IFD = 0x8825
GPS_LATITUDE_REF = 1
GPS_LATITUDE = 2
GPS_LONGITUDE_REF = 3
GPS_LONGITUDE = 4

SCREENSHOT_NAME_HINTS = (
    "screenshot", "screen shot", "screen-shot", "screencap", "scrnshot", "capture",
)

# Common phone/desktop screen resolutions (either orientation) used as a signal
# that an image is a screen capture rather than a camera photo.
KNOWN_SCREEN_RESOLUTIONS = {
    (1170, 2532), (1179, 2556), (1080, 2340), (1080, 2400), (1080, 1920),
    (1125, 2436), (1242, 2688), (828, 1792), (750, 1334), (640, 1136),
    (1440, 3200), (1440, 2960), (1440, 2560), (1284, 2778), (1290, 2796),
    (1620, 2160), (2048, 2732), (1668, 2388), (2560, 1600), (1920, 1080),
    (2560, 1440), (3840, 2160), (2880, 1800), (1512, 982), (1710, 1112),
}

POSITIVE_PROMPTS = [
    "a beautiful photo", "a candid photo of people", "a scenic landscape photo",
    "a memorable moment", "a photo of a celebration or event",
    "a well composed photo of a person", "a fun photo with friends or family",
]
NEGATIVE_PROMPTS = [
    "a screenshot of a phone or computer screen", "a photo of a document or receipt",
    "a blurry or out of focus photo", "a boring, random, uninteresting photo",
    "a photo of a whiteboard or text", "a dark or poorly lit photo",
    "a photo of the ground or a wall with nothing in it",
    "a close-up photo of raw food, groceries, or produce",
    "a photo of a kitchen sink, trash, or food scraps",
    "a photo of a printed document, form, table, or receipt with text",
    "a photo of a parked car or a parking garage", "a photo of a car",
    "a photo of fruit or vegetables", "a photo of a product, package, or label",
    "a photo of cardboard boxes", "a floor plan or diagram",
    "an empty room, terrace, or building under construction",
    "a photo of furniture or an appliance", "a photo of a plant or tree with nothing else",
]

# Used to boost well-framed photos of people above other content when ranking
# candidates (duplicate-cluster winner, threshold selection).
PEOPLE_PROMPTS = [
    "a well composed, nicely framed photo of one or more people",
    "a candid or posed portrait of a person, in focus and well framed",
    "a group photo of people smiling, nicely framed",
]
NON_PEOPLE_PROMPTS = [
    "a photo with no people in it", "a landscape or scenery with no people",
    "a photo of an object or a scene with nothing of interest",
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg"}

# WhatsApp names received/sent media like IMG-20250101-WA0026.jpg, whereas
# camera photos look like 20250106_124137.jpg.
WHATSAPP_NAME_RE = re.compile(r"^IMG-\d{8}-WA\d+", re.IGNORECASE)


@dataclass
class PhotoRecord:
    path: Path
    timestamp: datetime
    width: int = 0
    height: int = 0
    has_camera_exif: bool = False
    blur_score: float = 0.0
    blur_score_norm: float = 0.0
    relevance_score: Optional[float] = None
    relevance_score_norm: float = 0.0
    people_score: Optional[float] = None
    people_score_norm: float = 0.0
    phash: Optional[imagehash.ImageHash] = None
    combined_score: float = 0.0
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    location_label: str = ""
    status: str = "candidate"  # final bucket name
    reason: str = ""


def is_whatsapp_image(path: Path) -> bool:
    return bool(WHATSAPP_NAME_RE.match(path.name))


def iter_image_files(root: Path):
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            yield p


def read_exif_datetime(img: Image.Image) -> Optional[datetime]:
    try:
        exif = img.getexif()
        if not exif:
            return None
        raw = exif.get(EXIF_DATETIME)
        try:
            sub = exif.get_ifd(EXIF_EXIF_IFD)
            raw = sub.get(EXIF_DATETIME_ORIGINAL, raw)
        except Exception:
            pass
        if raw:
            return datetime.strptime(raw, "%Y:%m:%d %H:%M:%S")
    except Exception:
        return None
    return None


def has_camera_make_model(img: Image.Image) -> bool:
    try:
        exif = img.getexif()
        if not exif:
            return False
        tags = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
        make = str(tags.get("Make", "")).strip()
        model = str(tags.get("Model", "")).strip()
        return bool(make or model)
    except Exception:
        return False


def _dms_to_decimal(dms, ref: str) -> float:
    degrees, minutes, seconds = (float(v) for v in dms)
    decimal = degrees + minutes / 60.0 + seconds / 3600.0
    if ref in ("S", "W"):
        decimal = -decimal
    return decimal


def read_exif_gps(img: Image.Image) -> Optional[Tuple[float, float]]:
    try:
        exif = img.getexif()
        if not exif:
            return None
        gps = exif.get_ifd(EXIF_GPS_IFD)
        if not gps:
            return None
        lat_dms, lat_ref = gps.get(GPS_LATITUDE), gps.get(GPS_LATITUDE_REF)
        lon_dms, lon_ref = gps.get(GPS_LONGITUDE), gps.get(GPS_LONGITUDE_REF)
        if not (lat_dms and lat_ref and lon_dms and lon_ref):
            return None
        return _dms_to_decimal(lat_dms, lat_ref), _dms_to_decimal(lon_dms, lon_ref)
    except Exception:
        return None


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0  # Earth radius, km
    lat1, lon1, lat2, lon2 = (radians(v) for v in (lat1, lon1, lat2, lon2))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 2 * r * asin(sqrt(a))


NOMINATIM_URL = "https://nominatim.openstreetmap.org/reverse"
NOMINATIM_USER_AGENT = "photo_curator.py (personal photo curation script; https://github.com/)"
NOMINATIM_MIN_INTERVAL_SECONDS = 1.0  # Nominatim usage policy: max ~1 request/sec

# Persistent cache of coordinate -> place name, shared across runs, so
# revisiting the same places (different months, different years, reruns
# with different thresholds) doesn't re-query Nominatim for spots already
# looked up. Keyed on coordinates rounded to GEOCODE_CACHE_PRECISION
# decimal places (~1km grid) so nearby centroids share a cache entry.
GEOCODE_CACHE_PATH = Path(__file__).resolve().parent / ".geocode_cache.json"
GEOCODE_CACHE_PRECISION = 2

_last_nominatim_call = 0.0


def _geocode_cache_key(lat: float, lon: float) -> str:
    return f"{round(lat, GEOCODE_CACHE_PRECISION)},{round(lon, GEOCODE_CACHE_PRECISION)}"


def load_geocode_cache(path: Optional[Path] = None) -> dict:
    try:
        with open(path or GEOCODE_CACHE_PATH) as f:
            return json.load(f)
    except Exception:
        return {}


def save_geocode_cache(cache: dict, path: Optional[Path] = None) -> None:
    try:
        with open(path or GEOCODE_CACHE_PATH, "w") as f:
            json.dump(cache, f, indent=2, sort_keys=True)
    except Exception:
        pass


def reverse_geocode(lat: float, lon: float, timeout: float = 5.0) -> Optional[str]:
    """Look up a short human-readable place name (e.g. "Berlin", no
    country) for a coordinate via the free OpenStreetMap Nominatim API.
    Returns None on any failure (offline, timeout, no result, bad
    response) so callers can fall back to plain numbered labels without
    special-casing errors.

    Self-throttles to Nominatim's ~1 request/second usage policy; callers
    should cache results (see load_geocode_cache/save_geocode_cache) so
    this only runs for genuinely new coordinates."""
    global _last_nominatim_call
    wait = NOMINATIM_MIN_INTERVAL_SECONDS - (time.monotonic() - _last_nominatim_call)
    if wait > 0:
        time.sleep(wait)
    _last_nominatim_call = time.monotonic()
    try:
        resp = requests.get(
            NOMINATIM_URL,
            params={"lat": lat, "lon": lon, "format": "jsonv2", "zoom": 12, "addressdetails": 1},
            headers={"User-Agent": NOMINATIM_USER_AGENT},
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        address = data.get("address", {})
        place = (address.get("city") or address.get("town") or address.get("village")
                 or address.get("municipality") or address.get("county") or address.get("state")
                 or address.get("country"))
        if place:
            return place
        display_name = data.get("display_name")
        return display_name.split(",")[0].strip() if display_name else None
    except Exception:
        return None


def slugify_location_name(name: str) -> str:
    """Turn a place name like 'Rubí, España' into a filesystem-safe,
    ASCII slug like 'rubi_espana' for use in a folder name. Accented/
    diacritic letters are transliterated (í -> i, ñ -> n) rather than
    dropped, so non-English place names stay readable."""
    decomposed = unicodedata.normalize("NFKD", name)
    ascii_name = "".join(c for c in decomposed if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", "_", ascii_name.lower()).strip("_")


def assign_location_clusters(records, distance_km: float, geocode: bool = True):
    """Within each calendar month, group photos with GPS EXIF into
    location clusters (transitively chained: any two photos within
    `distance_km` of each other end up in the same cluster). Sets
    `location_label` on each record in place; photos without GPS data, or
    the only one in their month, are left unlabeled. `distance_km <= 0`
    disables clustering entirely.

    Every label starts with the cluster's earliest photo date
    (YYYY-MM-DD) so folders keep sorting chronologically in a file
    browser regardless of place name. When `geocode` is True (the
    default), each cluster's centroid is reverse geocoded and the label
    becomes "<date>_<place>" (e.g. "2025-06-03_rubi", no country); a
    failed/unavailable lookup falls back to "<date>_location_NN". Two
    clusters in the same month that resolve to the same label get "_2",
    "_3", ... suffixes to stay distinct."""
    if distance_km <= 0:
        return

    by_month = {}
    for r in records:
        by_month.setdefault(r.timestamp.strftime("%Y-%m"), []).append(r)

    cluster_groups = []  # (month_key, date_prefix, fallback_label, group) across all months
    for month_key, month_records in by_month.items():
        with_gps = [r for r in month_records if r.latitude is not None]
        if len(with_gps) < 2:
            continue
        with_gps.sort(key=lambda r: r.timestamp)
        n = len(with_gps)
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for i in range(n):
            for j in range(i):
                if haversine_km(with_gps[i].latitude, with_gps[i].longitude,
                                 with_gps[j].latitude, with_gps[j].longitude) <= distance_km:
                    union(i, j)

        groups = {}
        for i in range(n):
            groups.setdefault(find(i), []).append(with_gps[i])
        # order clusters chronologically so earlier visits sort first
        ordered = sorted(groups.values(), key=lambda g: min(r.timestamp for r in g))
        for idx, group in enumerate(ordered, start=1):
            date_prefix = min(r.timestamp for r in group).strftime("%Y-%m-%d")
            fallback_label = f"{date_prefix}_location_{idx:02d}"
            for r in group:
                r.location_label = fallback_label
            cluster_groups.append((month_key, date_prefix, fallback_label, group))

    if not (geocode and cluster_groups):
        return

    cache = load_geocode_cache()
    cache_dirty = False
    used_labels_by_month = {}

    def _unique_label(month_key, candidate):
        used = used_labels_by_month.setdefault(month_key, set())
        label = candidate
        n = 2
        while label in used:
            label = f"{candidate}_{n}"
            n += 1
        used.add(label)
        return label

    for month_key, _, fallback_label, _ in cluster_groups:
        used_labels_by_month.setdefault(month_key, set()).add(fallback_label)

    # Separate, visible pass: one throttled (~1/sec) Nominatim lookup per
    # not-yet-cached cluster centroid. Bails out after a few consecutive
    # live-lookup failures (offline, DNS down, rate-limited) instead of
    # silently burning a timeout per remaining cluster with no feedback.
    consecutive_failures = 0
    geocoding_disabled = False
    for month_key, date_prefix, fallback_label, group in tqdm(
            cluster_groups, desc="Reverse geocoding locations (Nominatim, ~1/sec)"):
        centroid_lat = sum(r.latitude for r in group) / len(group)
        centroid_lon = sum(r.longitude for r in group) / len(group)
        cache_key = _geocode_cache_key(centroid_lat, centroid_lon)

        if cache_key in cache:
            name = cache[cache_key]
        elif geocoding_disabled:
            name = None
        else:
            name = reverse_geocode(centroid_lat, centroid_lon)
            if name:
                consecutive_failures = 0
                cache[cache_key] = name
                cache_dirty = True
            else:
                consecutive_failures += 1
                if consecutive_failures >= 3:
                    geocoding_disabled = True
                    tqdm.write("Reverse geocoding failed repeatedly (offline or Nominatim unreachable); "
                               "skipping remaining lookups and keeping numbered location labels.")

        if name:
            slug = slugify_location_name(name)
            if slug:
                new_label = _unique_label(month_key, f"{date_prefix}_{slug}")
                for r in group:
                    r.location_label = new_label

    if cache_dirty:
        save_geocode_cache(cache)


def is_screenshot_by_filename(path: Path) -> bool:
    name = path.name.lower()
    return any(hint in name for hint in SCREENSHOT_NAME_HINTS)


def is_screenshot_by_resolution(width: int, height: int, has_exif: bool) -> bool:
    if not has_exif:
        dims = (width, height)
        dims_flipped = (height, width)
        if dims in KNOWN_SCREEN_RESOLUTIONS or dims_flipped in KNOWN_SCREEN_RESOLUTIONS:
            return True
    return False


def is_screenshot_or_document(path: Path, width: int, height: int, has_exif: bool) -> bool:
    # Combined heuristic, used as a hard filter only when CLIP is unavailable
    # to double-check (see main()). Kept as a single entry point for callers
    # that don't care about the distinction between the two signals.
    return is_screenshot_by_filename(path) or is_screenshot_by_resolution(width, height, has_exif)


def compute_blur_score(gray: np.ndarray) -> float:
    # Normalize width so the Laplacian variance is comparable across photos
    # of different resolutions.
    target_w = 1000
    h, w = gray.shape
    if w != target_w:
        scale = target_w / w
        gray = cv2.resize(gray, (target_w, max(1, int(h * scale))))
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def load_clip_model(device: str):
    try:
        import open_clip
        import torch
    except ImportError:
        return None
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32-quickgelu", pretrained="openai"
    )
    tokenizer = open_clip.get_tokenizer("ViT-B-32-quickgelu")
    model.eval().to(device)
    with torch.no_grad():
        relevance = model.encode_text(tokenizer(POSITIVE_PROMPTS + NEGATIVE_PROMPTS).to(device))
        people = model.encode_text(tokenizer(PEOPLE_PROMPTS).to(device))
        non_people = model.encode_text(tokenizer(NON_PEOPLE_PROMPTS).to(device))
        relevance = relevance / relevance.norm(dim=-1, keepdim=True)
        people = people / people.norm(dim=-1, keepdim=True)
        non_people = non_people / non_people.norm(dim=-1, keepdim=True)
    return {
        "model": model, "preprocess": preprocess, "torch": torch,
        "relevance": relevance, "n_positive": len(POSITIVE_PROMPTS),
        "logit_scale": model.logit_scale.exp().item(), "people": people, "non_people": non_people, "device": device,
    }


def score_relevance_batch(clip_ctx, pil_images):
    """Returns (relevance_scores, people_scores) for the batch.

    relevance is a 0-1 probability: CLIP's softmax over all positive and
    negative prompts together, summed over the positive ones. Unlike a
    mean-positive minus mean-negative similarity (which squeezes everything
    into a ~0.05-wide band), a photo that strongly matches even one specific
    negative prompt ("a photo of a parked car") is pushed close to 0.
    people_score is how strongly the photo reads as a well-framed photo of
    one or more people (used for ranking only)."""
    torch = clip_ctx["torch"]
    device = clip_ctx["device"]
    batch = torch.stack([clip_ctx["preprocess"](im) for im in pil_images]).to(device)
    with torch.no_grad():
        feats = clip_ctx["model"].encode_image(batch)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        probs = (clip_ctx["logit_scale"] * feats @ clip_ctx["relevance"].T).softmax(dim=-1)
        relevance = probs[:, :clip_ctx["n_positive"]].sum(dim=-1)
        people_sim = (feats @ clip_ctx["people"].T).mean(dim=1)
        non_people_sim = (feats @ clip_ctx["non_people"].T).mean(dim=1)
        people_score = people_sim - non_people_sim
    return relevance.cpu().numpy().tolist(), people_score.cpu().numpy().tolist()


def normalize(values):
    values = np.array(values, dtype=np.float64)
    if len(values) == 0:
        return values
    lo, hi = values.min(), values.max()
    if hi - lo < 1e-9:
        return np.full_like(values, 0.5)
    return (values - lo) / (hi - lo)


# A cluster at least this large, or spanning at least this long, is treated
# as a "big burst" rather than a handful of near-identical shots of the same
# static moment — see cluster_duplicates().
BIG_BURST_MIN_SIZE = 6
BIG_BURST_MIN_SPAN_SECONDS = 15.0


def cluster_duplicates(records, phash_distance: int, time_window_minutes: float, min_gap_seconds: float = 0.0):
    """Group visually-similar photos taken close together in time; keep the
    best-scoring photo of each group, mark the rest as duplicates.

    Photos less than `min_gap_seconds` apart are merged unconditionally
    (regardless of pHash distance) so the final selection doesn't end up with
    near-identical shots from the same instant just because they happened to
    look different enough to dodge the pHash threshold.

    A small/tight cluster (a handful of shots of one static moment) still
    keeps only its single best photo. A "big burst" — BIG_BURST_MIN_SIZE+
    photos or spanning BIG_BURST_MIN_SPAN_SECONDS+ — chains together shots
    that drift over time (e.g. a kid's changing expression over 30 seconds),
    so its second-best photo is also kept, provided it's far enough
    (pHash-wise) from the best one to represent a genuinely different moment
    rather than another near-identical take."""
    records = sorted(records, key=lambda r: r.timestamp)
    n = len(records)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    window_start = 0
    for i in range(n):
        while (records[i].timestamp - records[window_start].timestamp).total_seconds() > time_window_minutes * 60:
            window_start += 1
        for j in range(window_start, i):
            gap = (records[i].timestamp - records[j].timestamp).total_seconds()
            if records[i].phash - records[j].phash <= phash_distance or gap < min_gap_seconds:
                union(i, j)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(records[i])

    keepers, duplicates = [], []
    for group in groups.values():
        if len(group) == 1:
            keepers.append(group[0])
            continue
        best = max(group, key=lambda r: r.combined_score)
        winners = {id(best)}

        span_seconds = (max(r.timestamp for r in group) - min(r.timestamp for r in group)).total_seconds()
        is_big_burst = len(group) >= BIG_BURST_MIN_SIZE or span_seconds >= BIG_BURST_MIN_SPAN_SECONDS
        if is_big_burst:
            distinct = [r for r in group if r is not best and r.phash - best.phash > phash_distance]
            if distinct:
                second = max(distinct, key=lambda r: r.combined_score)
                winners.add(id(second))

        for r in group:
            (keepers if id(r) in winners else duplicates).append(r)
    return keepers, duplicates


def select_even_spread(records, threshold: int):
    """Pick `threshold` photos spread evenly across the time range, taking
    the best-scoring photo in each chronological bin."""
    records = sorted(records, key=lambda r: r.timestamp)
    n = len(records)
    if n <= threshold:
        return records, []

    bin_edges = np.linspace(0, n, threshold + 1).astype(int)
    kept, dropped = [], []
    for b in range(threshold):
        start, end = bin_edges[b], bin_edges[b + 1]
        bin_records = records[start:end]
        if not bin_records:
            continue
        best = max(bin_records, key=lambda r: r.combined_score)
        kept.append(best)
        dropped.extend(r for r in bin_records if r is not best)
    return kept, dropped


def copy_to(dest_root: Path, bucket: str, record: PhotoRecord):
    dest_dir = dest_root / bucket / record.timestamp.strftime("%Y-%m")
    if record.location_label:
        dest_dir = dest_dir / record.location_label
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / record.path.name
    if dest_path.exists():
        dest_path = dest_dir / f"{record.path.stem}__{record.path.parent.name}{record.path.suffix}"
    shutil.copy2(record.path, dest_path)


def write_report(output_dir: Path, records):
    with open(output_dir / "report.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "path", "status", "reason", "timestamp", "width", "height",
            "blur_score", "relevance_score", "people_score", "combined_score",
            "latitude", "longitude", "location_label",
        ])
        for r in sorted(records, key=lambda r: r.timestamp):
            writer.writerow([
                str(r.path), r.status, r.reason, r.timestamp.isoformat(),
                r.width, r.height, f"{r.blur_score:.1f}",
                "" if r.relevance_score is None else f"{r.relevance_score:.4f}",
                "" if r.people_score is None else f"{r.people_score:.4f}",
                f"{r.combined_score:.4f}",
                "" if r.latitude is None else f"{r.latitude:.6f}",
                "" if r.longitude is None else f"{r.longitude:.6f}",
                r.location_label,
            ])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input_dir", type=Path, help="Folder containing the source photos (searched recursively)")
    parser.add_argument("output_dir", type=Path, help="Folder to create keep/removed/report.csv in")
    parser.add_argument("--threshold", type=int, default=700,
                         help="Target number of photos to keep (default: 700). Use 0 to disable the cap "
                              "entirely and keep everything that survives screenshot/blur/relevance/duplicate "
                              "filtering, regardless of count.")
    parser.add_argument("--blur-threshold", type=float, default=120.0,
                         help="Laplacian variance below this is considered blurry (default: 120)")
    parser.add_argument("--dup-hash-distance", type=int, default=6,
                         help="Max perceptual-hash Hamming distance to treat photos as duplicates/burst (default: 6)")
    parser.add_argument("--burst-window-minutes", type=float, default=2.0,
                         help="Time window for burst/duplicate clustering (default: 2 minutes)")
    parser.add_argument("--min-gap-seconds", type=float, default=5.0,
                         help="Photos taken less than this many seconds apart are always merged into the "
                              "same burst (kept together), regardless of visual similarity, to keep the "
                              "final selection varied (default: 5; 0 disables)")
    parser.add_argument("--relevance-threshold", type=float, default=0.2,
                         help="CLIP relevance probability (0-1, share of the match going to the "
                              "'interesting photo' prompts) below this is dropped as low-relevance "
                              "(default: 0.2; ignored if CLIP is unavailable)")
    parser.add_argument("--skip-relevance", action="store_true",
                         help="Skip CLIP screenshot/relevance scoring even if available")
    parser.add_argument("--device", default=None, help="torch device for CLIP (default: auto-detect)")
    parser.add_argument("--location-cluster-km", type=float, default=1.0,
                         help="Within each output month folder, group photos with GPS EXIF within this "
                              "many km of each other into a location_NN subfolder, for every bucket "
                              "(default: 1.0; use 0 to disable). Photos without GPS data are left directly "
                              "in the month folder either way.")
    parser.add_argument("--no-geocode-locations", dest="geocode_locations", action="store_false",
                         help="Don't reverse-geocode location cluster centroids into place names "
                              "(via OpenStreetMap Nominatim); keep plain location_NN folder names "
                              "and skip the network lookups entirely.")
    parser.add_argument("--include-whatsapp", action="store_true",
                         help="Process WhatsApp images (IMG-YYYYMMDD-WAxxxx.jpg) like any other photo. By default "
                              "they are moved straight to removed/whatsapp/ (still listed in report.csv).")
    parser.add_argument("--dry-run", action="store_true", help="Compute and report only, do not copy files")
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        sys.exit(f"Input directory not found: {args.input_dir}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.output_dir = args.output_dir.parent / f"{args.output_dir.name}_{timestamp}"

    files = list(iter_image_files(args.input_dir))
    if not files:
        sys.exit(f"No .jpg/.jpeg files found under {args.input_dir}")
    print(f"Found {len(files)} photos under {args.input_dir}")

    # --- Load CLIP (if available) before Pass 1 -----------------------------
    # Loaded early so Pass 1 knows whether a resolution-only screenshot match
    # (no name hint, just "no EXIF + common screen resolution") can be
    # double-checked by CLIP instead of being hard-removed outright — that
    # heuristic alone false-positives on real photos that lost their EXIF
    # (edited/exported/downloaded via a messaging app) and happen to be a
    # common resolution like 1920x1080.
    clip_ctx = None
    if not args.skip_relevance:
        device = args.device
        if device is None:
            try:
                import torch
                device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
            except ImportError:
                device = "cpu"
        clip_ctx = load_clip_model(device)
        if clip_ctx is not None:
            print(f"CLIP loaded on device={clip_ctx['device']}.")
        else:
            print("CLIP not available: falling back to technical-only scoring "
                  "(no semantic screenshot/relevance filtering beyond filename+resolution heuristics).")
    else:
        print("CLIP skipped (--skip-relevance): falling back to technical-only scoring "
              "(no semantic screenshot/relevance filtering beyond filename+resolution heuristics).")

    # --- Pass 1: metadata, screenshot flag, blur score, phash -------------
    records = []
    screenshot_records = []
    whatsapp_records = []
    for path in tqdm(files, desc="Analyzing (exif/blur/hash)"):
        try:
            with Image.open(path) as img:
                img = img.convert("RGB")
                width, height = img.size
                ts = read_exif_datetime(img)
                if ts is None:
                    ts = datetime.fromtimestamp(path.stat().st_mtime)
                has_exif = has_camera_make_model(img)
                gps = read_exif_gps(img)

                # Filename hints ("screenshot", "capture", ...) are near-certain
                # and always removed outright. A resolution-only match (no
                # camera EXIF + a common screen resolution) is only removed
                # outright when CLIP isn't available to double-check it —
                # otherwise it's treated as a normal candidate and let CLIP's
                # semantic scoring decide (falls into low_relevance if it
                # really does look like a screenshot/document).
                is_screenshot = is_screenshot_by_filename(path)
                if not is_screenshot and clip_ctx is None:
                    is_screenshot = is_screenshot_by_resolution(width, height, has_exif)

                is_whatsapp = not args.include_whatsapp and is_whatsapp_image(path)
                if is_whatsapp or is_screenshot:
                    rec = PhotoRecord(path=path, timestamp=ts, width=width, height=height,
                                       has_camera_exif=has_exif, status="removed",
                                       reason="whatsapp" if is_whatsapp else "screenshot_or_document")
                    if gps:
                        rec.latitude, rec.longitude = gps
                    (whatsapp_records if is_whatsapp else screenshot_records).append(rec)
                    continue

                gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
                blur_score = compute_blur_score(gray)
                phash = imagehash.phash(img)

                rec = PhotoRecord(path=path, timestamp=ts, width=width, height=height,
                                   has_camera_exif=has_exif, blur_score=blur_score, phash=phash)
                if gps:
                    rec.latitude, rec.longitude = gps
                records.append(rec)
        except Exception as e:
            tqdm.write(f"  skipping unreadable file {path}: {e}")

    # --- Location clustering (per output month, for every bucket) -----------
    assign_location_clusters(records + screenshot_records + whatsapp_records, args.location_cluster_km,
                              geocode=args.geocode_locations)

    # --- Blur filter --------------------------------------------------------
    blurry = [r for r in records if r.blur_score < args.blur_threshold]
    for r in blurry:
        r.status, r.reason = "removed", "blurry"
    blurry_ids = {id(r) for r in blurry}
    candidates = [r for r in records if id(r) not in blurry_ids]
    print(f"WhatsApp: {len(whatsapp_records)}  |  Screenshots/documents: {len(screenshot_records)}  |  Blurry: {len(blurry)}  |  Remaining: {len(candidates)}")

    # --- Relevance scoring (optional CLIP; clip_ctx loaded before Pass 1) ---
    if clip_ctx is not None:
        print(f"Scoring relevance/aesthetics with CLIP on device={clip_ctx['device']}...")
        batch_size = 32
        for i in tqdm(range(0, len(candidates), batch_size), desc="CLIP scoring"):
            batch_records = candidates[i:i + batch_size]
            pil_images = []
            valid = []
            for r in batch_records:
                try:
                    # Apply the EXIF orientation tag, otherwise most phone
                    # portraits reach CLIP rotated 90 degrees.
                    with Image.open(r.path) as raw:
                        pil_images.append(ImageOps.exif_transpose(raw).convert("RGB"))
                    valid.append(r)
                except Exception as e:
                    tqdm.write(f"  skipping unreadable file {r.path}: {e}")
            if not pil_images:
                continue
            scores, people_scores = score_relevance_batch(clip_ctx, pil_images)
            for r, s, ps in zip(valid, scores, people_scores):
                r.relevance_score = s
                r.people_score = ps
            for im in pil_images:
                im.close()

    low_relevance = []
    if clip_ctx is not None:
        low_relevance = [r for r in candidates if r.relevance_score is not None and r.relevance_score < args.relevance_threshold]
        for r in low_relevance:
            r.status, r.reason = "removed", "low_relevance"
        low_relevance_ids = {id(r) for r in low_relevance}
        candidates = [r for r in candidates if id(r) not in low_relevance_ids]
    print(f"Low relevance/quality: {len(low_relevance)}  |  Remaining: {len(candidates)}")

    # --- Combined score for ranking (dedup + threshold selection) -----------
    # People/framing is weighted heavily so well-framed photos of people are
    # favored over other content when picking the best shot of a cluster/bin.
    blur_norm = normalize([r.blur_score for r in candidates])
    if clip_ctx is not None:
        rel_norm = normalize([r.relevance_score for r in candidates])
        people_norm = normalize([r.people_score for r in candidates])
        for r, bn, rn, pn in zip(candidates, blur_norm, rel_norm, people_norm):
            r.blur_score_norm, r.relevance_score_norm, r.people_score_norm = bn, rn, pn
            r.combined_score = 0.2 * bn + 0.2 * rn + 0.6 * pn
    else:
        for r, bn in zip(candidates, blur_norm):
            r.blur_score_norm = bn
            r.combined_score = bn

    # --- Duplicate / burst clustering ---------------------------------------
    keepers, duplicates = cluster_duplicates(
        candidates, args.dup_hash_distance, args.burst_window_minutes, args.min_gap_seconds
    )
    for r in duplicates:
        r.status, r.reason = "removed", "duplicate"
    print(f"Duplicates/burst shots: {len(duplicates)}  |  Remaining: {len(keepers)}")

    # --- Threshold selection (even spread across time) ----------------------
    if args.threshold > 0:
        kept, over_threshold = select_even_spread(keepers, args.threshold)
    else:
        kept, over_threshold = keepers, []
    for r in over_threshold:
        r.status, r.reason = "removed", "over_threshold"
    for r in kept:
        r.status, r.reason = "keep", "kept"
    target_desc = "no cap" if args.threshold <= 0 else f"target {args.threshold}"
    print(f"Over threshold ({target_desc}): {len(over_threshold)}  |  Final keep count: {len(kept)}")
    if kept:
        kept_sorted = sorted(kept, key=lambda r: r.timestamp)
        earliest, latest = kept_sorted[0], kept_sorted[-1]
        print(f"Kept date range: {earliest.timestamp.date()} to {latest.timestamp.date()}  |  "
              f"Latest kept photo: {latest.path.name} ({latest.timestamp.isoformat()}, "
              f"score={latest.combined_score:.4f})")

    all_records = kept + over_threshold + duplicates + low_relevance + blurry + screenshot_records + whatsapp_records

    if args.dry_run:
        print("Dry run: no files copied.")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for r in tqdm(all_records, desc="Copying files"):
            bucket = "keep" if r.status == "keep" else f"removed/{r.reason}"
            copy_to(args.output_dir, bucket, r)

    write_report(args.output_dir if not args.dry_run else args.input_dir, all_records)
    print(f"\nDone. {len(kept)} photos kept, {len(all_records) - len(kept)} removed.")
    print(f"Report written to {(args.output_dir if not args.dry_run else args.input_dir) / 'report.csv'}")


if __name__ == "__main__":
    main()
