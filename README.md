# photo-selector

Automatically curate a year's worth of photos (~7,000) down to an
album-ready selection (default 700), by filtering out blurry shots,
duplicates/bursts, and screenshots/low-interest photos. Originals are
never touched — everything is **copied** into a `keep/` and `removed/`
folder.

## Setup

```bash
cd photo-selector
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The last two lines of `requirements.txt` (`open_clip_torch`, `torch`) are
optional. They enable semantic scoring — telling apart genuinely
interesting photos from screenshots, documents, and boring/dark shots.
Without them the script still runs, using only filename/resolution
heuristics for screenshots and sharpness for ranking.

First run with CLIP enabled downloads the model weights (~350MB) from
Hugging Face, then runs fully offline/locally after that.

## Usage

```bash
python3 photo_curator.py /path/to/2025_photos /path/to/output --threshold 700
```

Only `.jpg` / `.jpeg` files are processed (recursively). WhatsApp images
(named like `IMG-20250101-WA0026.jpg`) are removed by default — copied to
`removed/whatsapp/` and listed in `report.csv`, without being scored. Pass
`--include-whatsapp` to process them like any other photo.

A timestamp is appended to `output_dir` on every run (e.g. `/path/to/output_20250115_143022`), so re-running never overwrites a previous run's results.

Try it on a subset first, e.g. one month with a low threshold, and check
`report.csv` before running the full ~7k library:

```bash
python3 photo_curator.py /path/to/2025_photos/June ./test_run --threshold 50 --dry-run
```

`--dry-run` computes and reports everything without copying files, so you
can sanity-check counts before committing to a full run.

## Pipeline

Each stage only sees the survivors of the previous one:

1. **Screenshot / document detection** — filename hints (`screenshot`,
   `capture`, ...) are always removed outright. "No camera EXIF + a
   resolution matching a known phone/desktop screen" is only removed
   outright when CLIP is unavailable; when CLIP is available, that signal
   alone isn't enough (real photos can lose their EXIF when edited,
   exported, or downloaded via a messaging app) — those photos are instead
   passed through as normal candidates and left to CLIP's semantic scoring
   in step 3, landing in `removed/low_relevance/` instead if they really do
   look like a screenshot or document.
2. **Blur detection** — Laplacian variance of the grayscale image,
   normalized across resolutions.
3. **Semantic relevance/quality scoring** *(optional, needs CLIP)* —
   zero-shot comparison against "interesting photo" vs. "screenshot /
   document / blurry / boring / dark / raw food or produce / kitchen sink or
   trash / printed document or form / car or parking / product or label /
   boxes / floor plan / empty room or construction / furniture" text
   prompts. CLIP's softmax over all prompts gives a 0–1 relevance
   probability (the share going to the "interesting" prompts); photos below
   `--relevance-threshold` are removed. Photos are rotated upright from their
   EXIF orientation before scoring. A second zero-shot
   score checks for "well-framed photo of people" vs. "no people/nothing of
   interest" and is weighted heavily (60%) in the combined ranking score used
   below, so well-framed photos of people are favored over other content
   when picking the best shot of a burst or time bin.
4. **Duplicate / burst detection** — perceptual hash (pHash) clustering
   within a sliding time window; the best-scoring photo per cluster is
   kept, the rest are marked as duplicates. Photos taken less than
   `--min-gap-seconds` apart are always merged into the same cluster
   regardless of pHash distance, so consecutive shots from the same instant
   don't both survive just because they look different enough to dodge the
   pHash threshold.
5. **Threshold selection** — if more photos survive than `--threshold`,
   the surviving set is chronologically binned into exactly `threshold`
   bins and the best photo from each bin is kept, so the final album
   stays spread across the whole year instead of clumping.

## Output

```
<output>/keep/2025-01/...
<output>/keep/2025-02/...
<output>/removed/whatsapp/2025-01/...
<output>/removed/screenshot_or_document/2025-01/...
<output>/removed/blurry/2025-01/...
<output>/removed/low_relevance/2025-01/...
<output>/removed/duplicate/2025-01/...
<output>/removed/over_threshold/2025-01/...
<output>/report.csv
```

Within each bucket, photos are further split into per-month subfolders (based
on each photo's timestamp). Within each month, photos carrying GPS EXIF are
further grouped into `location_NN` subfolders — photos taken within
`--location-cluster-km` of each other (chained transitively) land in the
same subfolder, ordered chronologically (`location_01` is the earliest).
Photos without GPS data, or the lone GPS photo in a month, stay directly in
the month folder. This applies to every bucket, so e.g.
`keep/2025-06/location_01/`, `keep/2025-06/location_02/`, and
`removed/duplicate/2025-06/location_01/` group photos from the same outing
together — handy for a manual pass in Finder/Photos after the automatic run.

`report.csv` lists every source photo with its timestamp, dimensions,
blur/relevance/people/combined scores, GPS coordinates and location label,
and final status/reason — useful for auditing decisions or tuning
thresholds.

## Options

| Flag | Default | Meaning |
|---|---|---|
| `--threshold` | `700` | Target number of photos to keep (`0` disables the cap — keep everything that survives filtering) |
| `--blur-threshold` | `120` | Laplacian variance below this = blurry |
| `--dup-hash-distance` | `6` | Max pHash Hamming distance to treat as duplicate/burst |
| `--burst-window-minutes` | `2` | Time window for duplicate/burst clustering |
| `--min-gap-seconds` | `5` | Photos taken closer together than this are always merged as one burst, regardless of visual similarity (`0` disables) |
| `--relevance-threshold` | `0.2` | CLIP relevance probability (0–1) below this = low relevance (ignored without CLIP) |
| `--skip-relevance` | off | Skip CLIP scoring even if installed |
| `--device` | auto | `cpu` / `cuda` / `mps` for CLIP (auto-detects Apple Silicon GPU) |
| `--location-cluster-km` | `1.0` | Within each month, group GPS-tagged photos within this many km into `location_NN` subfolders (`0` disables) |
| `--include-whatsapp` | off | Process WhatsApp images (`IMG-YYYYMMDD-WAxxxx.jpg`) normally; by default they go straight to `removed/whatsapp/` |
| `--dry-run` | off | Compute and report only, don't copy files |

Run `python3 photo_curator.py --help` for the full list.

## Testing

A small test suite covers the core logic (blur scoring, screenshot
detection, duplicate/burst clustering, threshold selection) plus two CLI
end-to-end runs against a synthetic photo set, so changes to the script
can be verified without needing real photos.

```bash
pip install -r requirements-dev.txt
pytest                      # everything, including the CLIP test (downloads weights once)
pytest -m "not clip"        # skip the CLIP-dependent test (fast, fully offline after setup)
```

Run the fast suite (`pytest -m "not clip"`) after any change to
`photo_curator.py` before trusting it on your real library.

## Tuning tips

- **Too many/few kept as "blurry"**: adjust `--blur-threshold`. Higher =
  stricter (more removed as blurry).
- **Real bursts not merging, or unrelated photos merging**: adjust
  `--dup-hash-distance` (lower = stricter match) and
  `--burst-window-minutes` (how close in time photos must be to compare).
- **Near-identical consecutive shots both surviving** (e.g. two frames a few
  seconds apart in the same burst that look different enough to dodge
  `--dup-hash-distance`): raise `--min-gap-seconds` so photos within that
  many seconds of each other are always treated as one burst, for more
  variety across the final selection.
- **CLIP keeping/dropping the wrong photos**: adjust
  `--relevance-threshold` (0–1). Check `removed/low_relevance/` after a
  run — if photos you'd have kept show up there, lower it (e.g. `0.1`); if
  junk is slipping into `keep/`, raise it (e.g. `0.3`). Sort `report.csv`
  by `relevance_score` to see where the cut falls. If a recurring kind of
  junk keeps scoring high, add a description of it to `NEGATIVE_PROMPTS`
  in `photo_curator.py`.
- Without CLIP installed, step 3 is skipped entirely — only the filename/
  resolution screenshot heuristic and sharpness ranking apply.
- **Location subfolders too coarse/fine, or a whole day at one place isn't
  merging into one folder**: adjust `--location-cluster-km`. Higher = more
  photos merged into the same `location_NN` folder; `0` disables location
  subfolders entirely (photos stay directly under the month folder).

## License

[MIT](LICENSE)
