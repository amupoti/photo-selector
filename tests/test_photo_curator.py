import csv
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

import photo_curator as pc
from conftest import gps_exif_bytes, sharp_image

SCRIPT = Path(pc.__file__)


@pytest.fixture(autouse=True)
def _isolate_geocode_cache(tmp_path, monkeypatch):
    """Every test gets its own empty geocode cache file, so tests never
    read/write the real on-disk cache next to the script or leak state
    between each other."""
    monkeypatch.setattr(pc, "GEOCODE_CACHE_PATH", tmp_path / ".geocode_cache_test.json")


# --- unit tests -------------------------------------------------------------

def test_blur_score_ranks_sharp_above_blurry():
    sharp = cv2.cvtColor(np.array(sharp_image(seed=1)), cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(sharp, (25, 25), 15)
    assert pc.compute_blur_score(sharp) > pc.compute_blur_score(blurred)


def test_screenshot_detected_by_filename():
    assert pc.is_screenshot_or_document(Path("Screenshot_2025.jpg"), 800, 600, has_exif=True)


def test_screenshot_detected_by_resolution_without_exif():
    assert pc.is_screenshot_or_document(Path("IMG_9321.jpg"), 1170, 2532, has_exif=False)


def test_camera_photo_not_flagged_as_screenshot():
    assert not pc.is_screenshot_or_document(Path("IMG_9321.jpg"), 4032, 3024, has_exif=True)


def test_normalize_handles_constant_input():
    result = pc.normalize([5.0, 5.0, 5.0])
    assert list(result) == [0.5, 0.5, 0.5]


def test_normalize_scales_to_unit_range():
    result = pc.normalize([0.0, 5.0, 10.0])
    assert result[0] == pytest.approx(0.0)
    assert result[1] == pytest.approx(0.5)
    assert result[2] == pytest.approx(1.0)


def _make_record(path, ts, phash_seed, score=0.0):
    img = sharp_image(seed=phash_seed)
    return pc.PhotoRecord(
        path=path, timestamp=ts, width=800, height=600,
        blur_score=100.0, combined_score=score,
        phash=pc.imagehash.phash(img),
    )


def test_cluster_duplicates_merges_near_identical_within_time_window(tmp_path):
    base = datetime(2025, 1, 1, 12, 0, 0)
    records = [
        _make_record(tmp_path / "a.jpg", base, phash_seed=1, score=0.1),
        _make_record(tmp_path / "b.jpg", base + timedelta(seconds=5), phash_seed=1, score=0.9),
        _make_record(tmp_path / "c.jpg", base + timedelta(days=100), phash_seed=2, score=0.5),
    ]
    keepers, duplicates = pc.cluster_duplicates(records, phash_distance=6, time_window_minutes=2)
    assert len(keepers) == 2
    assert len(duplicates) == 1
    # the higher-scoring photo of the duplicate pair must be the one kept
    assert duplicates[0].path.name == "a.jpg"


def test_cluster_duplicates_does_not_merge_across_time_window(tmp_path):
    base = datetime(2025, 1, 1, 12, 0, 0)
    records = [
        _make_record(tmp_path / "a.jpg", base, phash_seed=1, score=0.1),
        _make_record(tmp_path / "b.jpg", base + timedelta(hours=1), phash_seed=1, score=0.9),
    ]
    keepers, duplicates = pc.cluster_duplicates(records, phash_distance=6, time_window_minutes=2)
    assert len(keepers) == 2
    assert len(duplicates) == 0


def test_cluster_duplicates_min_gap_merges_regardless_of_phash(tmp_path):
    base = datetime(2025, 1, 1, 12, 0, 0)
    records = [
        _make_record(tmp_path / "a.jpg", base, phash_seed=1, score=0.1),
        # visually distinct (different phash_seed) but only 3s apart
        _make_record(tmp_path / "b.jpg", base + timedelta(seconds=3), phash_seed=2, score=0.9),
    ]
    keepers, duplicates = pc.cluster_duplicates(
        records, phash_distance=0, time_window_minutes=2, min_gap_seconds=5
    )
    assert len(keepers) == 1
    assert len(duplicates) == 1
    assert duplicates[0].path.name == "a.jpg"


def test_cluster_duplicates_min_gap_disabled_by_default(tmp_path):
    base = datetime(2025, 1, 1, 12, 0, 0)
    records = [
        _make_record(tmp_path / "a.jpg", base, phash_seed=1, score=0.1),
        _make_record(tmp_path / "b.jpg", base + timedelta(seconds=3), phash_seed=2, score=0.9),
    ]
    keepers, duplicates = pc.cluster_duplicates(records, phash_distance=0, time_window_minutes=2)
    assert len(keepers) == 2
    assert len(duplicates) == 0


def test_cluster_duplicates_big_burst_keeps_second_distinct_photo(tmp_path):
    """A big burst (>=BIG_BURST_MIN_SIZE shots, chained via min_gap_seconds
    the way rapid-fire shots of genuinely different moments are) should keep
    its second-best photo too, as long as that photo is visually distinct
    (phash-wise) from the best one — not just another near-identical take."""
    base = datetime(2025, 1, 1, 12, 0, 0)
    records = [
        _make_record(tmp_path / f"same_{i}.jpg", base + timedelta(seconds=2 * i), phash_seed=1, score=0.1 * (i + 1))
        for i in range(5)
    ]
    distinct = _make_record(tmp_path / "distinct.jpg", base + timedelta(seconds=10), phash_seed=2, score=0.9)
    records.append(distinct)

    keepers, duplicates = pc.cluster_duplicates(
        records, phash_distance=6, time_window_minutes=2, min_gap_seconds=5
    )
    keeper_names = {r.path.name for r in keepers}
    assert len(keepers) == 2
    assert len(duplicates) == 4
    assert "distinct.jpg" in keeper_names
    assert "same_4.jpg" in keeper_names  # highest-scoring of the near-identical shots


def test_cluster_duplicates_tight_cluster_still_keeps_only_one(tmp_path):
    """A small, tight cluster (below the big-burst thresholds) keeps only its
    single best photo even though it technically has room for a second."""
    base = datetime(2025, 1, 1, 12, 0, 0)
    records = [
        _make_record(tmp_path / "a.jpg", base, phash_seed=1, score=0.1),
        _make_record(tmp_path / "b.jpg", base + timedelta(seconds=2), phash_seed=2, score=0.9),
    ]
    keepers, duplicates = pc.cluster_duplicates(
        records, phash_distance=6, time_window_minutes=2, min_gap_seconds=5
    )
    assert len(keepers) == 1
    assert len(duplicates) == 1
    assert keepers[0].path.name == "b.jpg"


def test_select_even_spread_returns_all_when_under_threshold(tmp_path):
    base = datetime(2025, 1, 1)
    records = [_make_record(tmp_path / f"{i}.jpg", base + timedelta(days=i), phash_seed=i) for i in range(5)]
    kept, dropped = pc.select_even_spread(records, threshold=10)
    assert len(kept) == 5
    assert len(dropped) == 0


def test_select_even_spread_caps_at_threshold_and_spans_time_range(tmp_path):
    base = datetime(2025, 1, 1)
    records = [_make_record(tmp_path / f"{i}.jpg", base + timedelta(days=i), phash_seed=i) for i in range(100)]
    kept, dropped = pc.select_even_spread(records, threshold=10)
    assert len(kept) == 10
    assert len(dropped) == 90
    kept_sorted = sorted(kept, key=lambda r: r.timestamp)
    # first and last chronological bins must be represented
    assert kept_sorted[0].timestamp - base < timedelta(days=10)
    assert (base + timedelta(days=99)) - kept_sorted[-1].timestamp < timedelta(days=10)


def test_read_exif_gps_parses_coordinates(tmp_path):
    path = tmp_path / "gps.jpg"
    sharp_image(seed=1).save(path, exif=gps_exif_bytes(datetime(2025, 6, 1), lat=52.5200, lon=13.4050))
    with Image.open(path) as img:
        lat, lon = pc.read_exif_gps(img)
    assert lat == pytest.approx(52.5200, abs=1e-3)
    assert lon == pytest.approx(13.4050, abs=1e-3)


def test_read_exif_gps_returns_none_without_gps_data(tmp_path):
    path = tmp_path / "no_gps.jpg"
    sharp_image(seed=1).save(path)
    with Image.open(path) as img:
        assert pc.read_exif_gps(img) is None


def test_haversine_km_known_distance():
    # Berlin to Paris, great-circle distance is ~878 km.
    assert pc.haversine_km(52.5200, 13.4050, 48.8566, 2.3522) == pytest.approx(878, rel=0.02)


def _make_gps_record(path, ts, lat, lon):
    return pc.PhotoRecord(path=path, timestamp=ts, width=800, height=600, latitude=lat, longitude=lon)


def test_assign_location_clusters_groups_nearby_separates_far(tmp_path):
    base = datetime(2025, 6, 1, 10, 0, 0)
    records = [
        _make_gps_record(tmp_path / "a.jpg", base, 52.5200, 13.4050),
        _make_gps_record(tmp_path / "b.jpg", base + timedelta(hours=1), 52.5201, 13.4051),  # ~150m from a
        _make_gps_record(tmp_path / "c.jpg", base + timedelta(hours=2), 48.8566, 2.3522),  # Paris, far
    ]
    pc.assign_location_clusters(records, distance_km=1.0, geocode=False)
    labels = {r.path.name: r.location_label for r in records}
    assert labels["a.jpg"] == labels["b.jpg"] != ""
    assert labels["c.jpg"] not in ("", labels["a.jpg"])


def test_assign_location_clusters_scoped_per_month(tmp_path):
    records = [
        _make_gps_record(tmp_path / "a.jpg", datetime(2025, 1, 1), 52.5200, 13.4050),
        _make_gps_record(tmp_path / "b.jpg", datetime(2025, 1, 2), 52.5201, 13.4051),
        # same coordinates as a/b, but a different month, and the only GPS photo in that month
        _make_gps_record(tmp_path / "c.jpg", datetime(2025, 2, 1), 52.5200, 13.4050),
    ]
    pc.assign_location_clusters(records, distance_km=1.0, geocode=False)
    labels = {r.path.name: r.location_label for r in records}
    assert labels["a.jpg"] == labels["b.jpg"] == "2025-01-01_location_01"
    assert labels["c.jpg"] == ""  # lone GPS photo in its month is left unlabeled


def test_assign_location_clusters_disabled_when_distance_zero(tmp_path):
    records = [
        _make_gps_record(tmp_path / "a.jpg", datetime(2025, 1, 1), 52.5200, 13.4050),
        _make_gps_record(tmp_path / "b.jpg", datetime(2025, 1, 2), 52.5201, 13.4051),
    ]
    pc.assign_location_clusters(records, distance_km=0, geocode=False)
    assert all(r.location_label == "" for r in records)


def test_assign_location_clusters_skips_records_without_gps(tmp_path):
    records = [
        pc.PhotoRecord(path=tmp_path / "a.jpg", timestamp=datetime(2025, 1, 1), width=800, height=600),
        pc.PhotoRecord(path=tmp_path / "b.jpg", timestamp=datetime(2025, 1, 2), width=800, height=600),
    ]
    pc.assign_location_clusters(records, distance_km=1.0, geocode=False)
    assert all(r.location_label == "" for r in records)


def test_assign_location_clusters_appends_geocoded_place_name(tmp_path, monkeypatch):
    records = [
        _make_gps_record(tmp_path / "a.jpg", datetime(2025, 1, 1), 52.5200, 13.4050),
        _make_gps_record(tmp_path / "b.jpg", datetime(2025, 1, 2), 52.5201, 13.4051),
    ]
    monkeypatch.setattr(pc, "reverse_geocode", lambda lat, lon, timeout=5.0: "Berlin")
    pc.assign_location_clusters(records, distance_km=1.0, geocode=True)
    labels = {r.path.name: r.location_label for r in records}
    assert labels["a.jpg"] == labels["b.jpg"] == "2025-01-01_berlin"


def test_assign_location_clusters_dedupes_same_name_within_month(tmp_path, monkeypatch):
    records = [
        _make_gps_record(tmp_path / "a.jpg", datetime(2025, 1, 1, 10), 52.5200, 13.4050),
        _make_gps_record(tmp_path / "b.jpg", datetime(2025, 1, 1, 11), 52.5201, 13.4051),
        # same day, far enough from a/b to form its own cluster, but geocodes to the same name
        _make_gps_record(tmp_path / "c.jpg", datetime(2025, 1, 1, 12), 52.6000, 13.5000),
        _make_gps_record(tmp_path / "d.jpg", datetime(2025, 1, 1, 13), 52.6001, 13.5001),
    ]
    monkeypatch.setattr(pc, "reverse_geocode", lambda lat, lon, timeout=5.0: "Berlin")
    pc.assign_location_clusters(records, distance_km=1.0, geocode=True)
    labels = {r.path.name: r.location_label for r in records}
    assert labels["a.jpg"] == labels["b.jpg"] == "2025-01-01_berlin"
    assert labels["c.jpg"] == labels["d.jpg"] == "2025-01-01_berlin_2"


def test_assign_location_clusters_uses_cache_to_avoid_repeat_lookups(tmp_path, monkeypatch):
    calls = []

    def fake_reverse_geocode(lat, lon, timeout=5.0):
        calls.append((lat, lon))
        return "Berlin"

    records = [
        _make_gps_record(tmp_path / "a.jpg", datetime(2025, 1, 1), 52.5200, 13.4050),
        _make_gps_record(tmp_path / "b.jpg", datetime(2025, 1, 2), 52.5201, 13.4051),
        # same coordinates, different month -> separate cluster, but should hit the cache
        _make_gps_record(tmp_path / "c.jpg", datetime(2025, 2, 1), 52.5200, 13.4050),
        _make_gps_record(tmp_path / "d.jpg", datetime(2025, 2, 2), 52.5201, 13.4051),
    ]
    monkeypatch.setattr(pc, "reverse_geocode", fake_reverse_geocode)
    pc.assign_location_clusters(records, distance_km=1.0, geocode=True)
    labels = {r.path.name: r.location_label for r in records}
    assert labels["a.jpg"] == "2025-01-01_berlin"
    assert labels["c.jpg"] == "2025-02-01_berlin"  # different date prefix, same cached place name
    assert len(calls) == 1  # second cluster's centroid was served from the cache

    # cache also persists to disk for reuse across separate runs/processes
    expected_key = pc._geocode_cache_key((52.5200 + 52.5201) / 2, (13.4050 + 13.4051) / 2)
    assert pc.load_geocode_cache() == {expected_key: "Berlin"}


def test_assign_location_clusters_falls_back_when_geocode_fails(tmp_path, monkeypatch):
    records = [
        _make_gps_record(tmp_path / "a.jpg", datetime(2025, 1, 1), 52.5200, 13.4050),
        _make_gps_record(tmp_path / "b.jpg", datetime(2025, 1, 2), 52.5201, 13.4051),
    ]
    monkeypatch.setattr(pc, "reverse_geocode", lambda lat, lon, timeout=5.0: None)
    pc.assign_location_clusters(records, distance_km=1.0, geocode=True)
    labels = {r.path.name: r.location_label for r in records}
    assert labels["a.jpg"] == labels["b.jpg"] == "2025-01-01_location_01"


def test_slugify_location_name():
    assert pc.slugify_location_name("Berlin, Germany") == "berlin_germany"
    assert pc.slugify_location_name("São Paulo!!") == "sao_paulo"
    assert pc.slugify_location_name("Rubí, España") == "rubi_espana"


def test_reverse_geocode_parses_nominatim_response(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "address": {"city": "Berlin", "country": "Germany"},
                "display_name": "Berlin, Germany",
            }

    monkeypatch.setattr(pc.time, "sleep", lambda *_: None)
    monkeypatch.setattr(pc.requests, "get", lambda *a, **k: FakeResponse())
    assert pc.reverse_geocode(52.5200, 13.4050) == "Berlin"


def test_reverse_geocode_returns_none_on_failure(monkeypatch):
    def raise_error(*a, **k):
        raise ConnectionError("no network")

    monkeypatch.setattr(pc.time, "sleep", lambda *_: None)
    monkeypatch.setattr(pc.requests, "get", raise_error)
    assert pc.reverse_geocode(52.5200, 13.4050) is None


@pytest.mark.parametrize("name,expected", [
    ("IMG-20250101-WA0026.jpg", True),
    ("img-20250101-wa0026.jpeg", True),
    ("20250106_124137.jpg", False),
    ("IMG_20250106_124137.jpg", False),
    ("IMG-20250101-WA0026-edited.jpg", True),
])
def test_is_whatsapp_image(name, expected):
    assert pc.is_whatsapp_image(Path(name)) is expected


# --- CLI integration test ----------------------------------------------------

def _resolve_timestamped_output_dir(tmp_path, base_name="output"):
    matches = list(tmp_path.glob(f"{base_name}_*"))
    assert len(matches) == 1, f"expected exactly one timestamped output dir, found {matches}"
    return matches[0]


def test_cli_end_to_end_reconciles_counts(photo_dataset, tmp_path):
    output_dir = tmp_path / "output"
    threshold = 10
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(photo_dataset["dir"]), str(output_dir),
         "--threshold", str(threshold), "--skip-relevance", "--burst-window-minutes", "1"],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    output_dir = _resolve_timestamped_output_dir(tmp_path)

    keep_files = list((output_dir / "keep").rglob("*.jpg"))
    removed_root = output_dir / "removed"
    removed_counts = {
        d.name: len(list(d.rglob("*.jpg")))
        for d in removed_root.iterdir() if d.is_dir()
    }

    assert len(keep_files) == threshold
    assert removed_counts.get("screenshot_or_document") == photo_dataset["n_screenshot"]
    assert removed_counts.get("blurry") == photo_dataset["n_blurry"]
    assert removed_counts.get("duplicate", 0) > 0  # burst + exact dups collapsed
    assert sum(removed_counts.values()) + len(keep_files) == photo_dataset["total"]

    with open(output_dir / "report.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == photo_dataset["total"]
    assert sum(1 for r in rows if r["status"] == "keep") == threshold


def test_cli_creates_location_subfolders_for_gps_clusters(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    base = datetime(2025, 6, 1, 10, 0, 0)

    for i in range(3):  # cluster near Berlin
        dt = base + timedelta(hours=i)
        sharp_image(seed=i).save(
            input_dir / f"berlin_{i}.jpg",
            exif=gps_exif_bytes(dt, lat=52.5200 + i * 0.0001, lon=13.4050 + i * 0.0001),
        )
    for i in range(3):  # cluster near Paris, same month, far away
        dt = base + timedelta(days=5, hours=i)
        sharp_image(seed=10 + i).save(
            input_dir / f"paris_{i}.jpg",
            exif=gps_exif_bytes(dt, lat=48.8566 + i * 0.0001, lon=2.3522 + i * 0.0001),
        )

    output_dir = tmp_path / "output"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(input_dir), str(output_dir),
         "--threshold", "0", "--skip-relevance", "--dup-hash-distance", "0", "--min-gap-seconds", "0",
         "--no-geocode-locations"],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    output_dir = _resolve_timestamped_output_dir(tmp_path)
    month_dir = output_dir / "keep" / "2025-06"
    location_dirs = sorted(p.name for p in month_dir.iterdir() if p.is_dir())
    assert location_dirs == ["2025-06-01_location_01", "2025-06-06_location_02"]
    assert len(list((month_dir / "2025-06-01_location_01").glob("*.jpg"))) == 3
    assert len(list((month_dir / "2025-06-06_location_02").glob("*.jpg"))) == 3


def test_cli_dry_run_does_not_copy_files(photo_dataset, tmp_path):
    output_dir = tmp_path / "output"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(photo_dataset["dir"]), str(output_dir),
         "--threshold", "10", "--skip-relevance", "--dry-run"],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert not list(tmp_path.glob("output*"))
    assert (photo_dataset["dir"] / "report.csv").exists()


def _make_whatsapp_input(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    base = datetime(2025, 1, 6, 12, 0, 0)
    for i in range(2):
        dt = base + timedelta(hours=i)
        sharp_image(seed=i).save(input_dir / f"2025010{6 + i}_124137.jpg", exif=gps_exif_bytes(dt, 52.52, 13.40))
    for i in range(3):
        dt = base + timedelta(days=1, hours=i)
        sharp_image(seed=20 + i).save(input_dir / f"IMG-20250107-WA00{i:02d}.jpg", exif=gps_exif_bytes(dt, 52.52, 13.40))
    return input_dir


@pytest.mark.parametrize("extra_args,expected_whatsapp_removed", [([], 3), (["--include-whatsapp"], 0)])
def test_cli_whatsapp_images_removed_by_default(tmp_path, extra_args, expected_whatsapp_removed):
    input_dir = _make_whatsapp_input(tmp_path)
    output_dir = tmp_path / "output"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(input_dir), str(output_dir),
         "--threshold", "0", "--skip-relevance", "--no-geocode-locations", *extra_args],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    output_dir = _resolve_timestamped_output_dir(tmp_path)
    with open(output_dir / "report.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5
    assert sum(1 for r in rows if r["reason"] == "whatsapp") == expected_whatsapp_removed
    assert len(list(output_dir.rglob("*.jpg"))) == 5
    whatsapp_dir = output_dir / "removed" / "whatsapp"
    assert len(list(whatsapp_dir.rglob("*.jpg"))) == expected_whatsapp_removed
    keep_names = [p.name for p in (output_dir / "keep").rglob("*.jpg")]
    assert any("-WA" in n for n in keep_names) == bool(extra_args)


@pytest.mark.clip
def test_cli_with_clip_relevance_scoring(photo_dataset, tmp_path):
    pytest.importorskip("open_clip")
    pytest.importorskip("torch")
    output_dir = tmp_path / "output"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(photo_dataset["dir"]), str(output_dir),
         "--threshold", "10", "--burst-window-minutes", "1"],
        capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    output_dir = _resolve_timestamped_output_dir(tmp_path)
    assert (output_dir / "report.csv").exists()
    keep_files = list((output_dir / "keep").rglob("*.jpg"))
    assert len(keep_files) <= 10
