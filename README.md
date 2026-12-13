# dbanifaces

Loader and metrics for the **Danbooru Face Crops 128** dataset, a curated subset of Danbooru: 210,000 head-and-neck anime face crops at 128 px (train 149,994 / validation 29,999 / test 30,007) with hull masks, part segmentation, palettes, 65 tags with measured reliability, landmarks and provenance. The data is published separately (Hugging Face: [Parquet](https://huggingface.co/datasets/nikhilr01/danbooru-face-crops-128) with the full dataset card, and the memory-mappable [`.npy` release](https://huggingface.co/datasets/nikhilr01/danbooru-face-crops-128-npy) this package reads). This repository holds the Python package and the scripts that built the dataset. `LICENSES.md` is the licence audit, `thresholds.json` freezes every filter value.

```
pip install "dbanifaces[torch] @ git+https://github.com/nikhilr612/danbooru-face-crops"     # PyTorch DataLoader + metrics
pip install "dbanifaces[jax]   @ git+https://github.com/nikhilr612/danbooru-face-crops"     # JAX + Grain loader + metrics
```

The `jax` extra installs the CPU build of JAX. For a GPU, install the matching build yourself, for example `pip install "jax[cuda13]"` (see the JAX installation guide for your CUDA version); without it the Evaluator runs DINOv2-L on the CPU, which is orders of magnitude slower.

The base install needs only numpy and scipy. Everything else is an extra, and no backend is imported until you import it (`dbanifaces.torch`, `dbanifaces.jax`):

| Extra | Installs | For |
|---|---|---|
| `torch` | torch, safetensors, huggingface_hub | `dbanifaces.torch`: DataLoader, DINOv2 features, Evaluator |
| `jax` | jax, grain, safetensors, huggingface_hub | `dbanifaces.jax`: Grain loader, DINOv2 features, Evaluator |
| `hub` | huggingface_hub, safetensors | fetching data or weights without either backend (`dbanifaces.metrics` on features you computed yourself) |
| `data` | pandas, pyarrow | `meta.parquet` as a DataFrame |
| `seg` | anime-seg | palette adherence on generated images (needs a parse map; AnimeSeg has no stated licence, see `LICENSES.md`) |
| `build` | pandas, pyarrow, pillow, requests, huggingface_hub, datasets | the dataset build (`build/`) |
| `dev` | torch and jax extras, pytest, ruff, transformers | the tests |

## Loading

```python
import dbanifaces

ds = dbanifaces.load("train", fields=("image", "tags"))                       # splits: train, val, test; the official release from the Hub
ds = dbanifaces.load("train", fields=("image", "tags"), root="/data/faces")  # a local copy, or another Hub repo id
ds[0]                      # {"image": (128, 128, 3) uint8, "tags": (65,) int8}
ds.batch(np.arange(64))    # fancy-indexed batch (one sorted read)
ds.subset(10_000)          # nested stratified quick-eval subset (every prefix of a split is stratified)
dbanifaces.reliable_tags(("high",))    # tag columns with AUC >= 0.97
```

Without `root`, the `DBANIFACES_ROOT` environment variable is used if set (a local copy or a repo id), else the official release `dbanifaces.DEFAULT_REPO`. Given a Hub repo id, only the files for the split and fields you ask for are downloaded, then memory-mapped from the cache. The Hub release is read at a pinned tag (`dbanifaces.DEFAULT_REVISION`, currently `v1.2.0`, the release this package version was tested against), so a rerun never silently sees different data; pass `revision="main"` (or set `DBANIFACES_REVISION`) to follow the latest, or a tag or commit hash to pin another. Fields: `image`, `hull`, `parse`, `mouth_fill`, `landmarks`, `palette`, `palette_valid`, `tags`, `crop_box`, `group`, `bg_score`, `flags`, `post_id`, `rating`, `score`, `fav_count`, `created_year`, `popularity_pct`; strings and ragged data are in `meta.parquet` per split. `tags.json` gives tag names (columns are ordered by reliability), groups, AUC / precision / recall, tier and which tags are positive-only.

**PyTorch** (`dbanifaces.torch`): a `Dataset` that reads whole batches with one sorted index, and a `DataLoader` helper.

```python
from dbanifaces.torch import dataloader
for batch in dataloader(ds, batch_size=128, shuffle=True, num_workers=4, seed=0):   # dict of tensors; rating is uint8, 0 = g, 1 = s
    ...
```

**JAX + Grain** (`dbanifaces.jax`): a picklable random-access `Source` and a configured Grain `DataLoader` (shuffle with a seed, `num_epochs=None` to repeat, per-process sharding via `ShardByJaxProcess`, extra Grain operations for augmentation).

```python
from dbanifaces.jax import loader
for batch in loader(ds, batch_size=128, seed=0, num_epochs=None, worker_count=4):   # dict of numpy arrays
    ...
```

With `worker_count > 0`, Grain gives each worker every second (third, ...) record and batches inside the worker, so batch contents and order differ from `worker_count=0`; the shuffle is still seeded and reproducible.

### Derived fields: Fourier code, layout and sketch (release v1.1.0)

`derived/{split}/` holds per-face vectors computed from the released image and parse, in the same row order, loaded by name like any other field (`dbanifaces.load("val", fields=("layout",))`):

| Field | Shape | What |
|---|---|---|
| `fourier_code` | (N, 490) float32 | the parse as 21 closed contours (face, hair, clothes, skin slots, eyes, brows, nose, mouth), each `[Re c_-K..c_K, Im c_-K..c_K]` in pixels; slots and K in `derived/fourier_layout.json` |
| `fourier_presence` | (N, 21) uint8 | slot present |
| `palette_ext` | (N, 50) float32 | per region skin, hair, eyes, background, clothes: `[L1 a1 b1 s1 L2 a2 b2 s2 w2 area]` in OKLab; regions 0-3 at columns 0-2, 4-6, 8-9 equal the released `palette` |
| `palette_ext_valid` | (N, 5) uint8 | region colour measured |
| `layout` | (N, 652) float32 | everything the sketch renderer reads: the code and presence, the palette refitted without stroke pixels, shading direction / curvature / softness per region and iris, iris contour, lash band and highlight per eye, with 0/1 masks; blocks in `derived/layout_schema.json` |
| `sketch` | (N, 128, 128, 3) uint8 | the sketch rendered from `layout` alone (`layout.render`) |

`dbanifaces.layout` turns them into pictures, with numpy and scipy only: `layout.contours(code, presence, info)` gives each slot's contour, `layout.parse(code, presence, info)` paints a (128, 128) label map in the released parse's classes (its mean IoU against the released parse is about 0.96 on test), and `layout.render(row, info)` draws the (128, 128, 3) sketch from a layout row alone (`info = layout.info()` fetches the three small JSON files and the mean shapes). A generator that samples a layout row, or just the Fourier code, gets its parse map and sketch from these functions. The stored `sketch` is exactly what `layout.render` returns for each row.

## Examples

`examples/quickstart.py` (load, inspect, pick tags), and training-loop skeletons with the Evaluator on the validation reference, `examples/torch_loop.py` and `examples/jax_loop.py` (the generator is a placeholder; Grain workers re-import the script, hence its `__main__` guard).

## Metrics

Four distribution metrics, one per question, a single `headline` combining them, all on DINOv2 ViT-L/14 CLS features (1024-d), plus palette adherence for palette-conditioned models. They are deliberately few.

| Metric | Answers | Notes |
|---|---|---|
| `fd_dinov2` | does the sample distribution match the train distribution? | the headline number; float64; biased upwards at small N, so compare runs at the same N |
| `kid_dinov2` | the same, unbiased in N | read this at 1-2k samples inside a training loop; mean and std over 100 subsets of 1,000 |
| `density`, `coverage` | quality and diversity separately (Naeem et al. 2020) | k = 5 balls around 10,000 fixed real features; `coverage` is the one that drops when modes are missing |
| `memorised_frac` | does it copy training images? | share of samples closer to the train set than 99% of held-out real images are; about 0.01 for a generator that generalises |
| `headline` | one number to minimise | lower is better, about 0 for real data; FD excess over the real-data floor at your N plus a penalty for copying (below) |
| palette adherence | does the output follow the conditioning palette? | `dbanifaces.palette.score`; dE per region against the conditioning palette, read against `FLOOR` and `CHANCE` |

```python
from dbanifaces.torch import Evaluator          # or: from dbanifaces.jax import Evaluator
ev = Evaluator()                            # downloads the reference statistics (about 50 MB; the 300 MB train feature bank only on the first memorisation call)
for images in samples:                      # uint8 [B, H, W, 3], or float in [-1, 1]; 128 px (other sizes: Evaluator(size=...))
    ev.update(images)
ev.compute()    # {"n": ..., "fd_dinov2": ..., "kid_dinov2": ..., "kid_dinov2_std": ..., "density": ..., "coverage": ..., "memorised_frac": ...}
ev.reset()
```

Both backends load the same pinned safetensors and resize with the same fixed bicubic matrix, so they give the same features: JAX versus PyTorch agree to 1e-4 relative on the CLS vector or better (`tests/test_dino.py`). The `Evaluator` computes the metrics themselves in numpy float64 from the features, so there is no backend difference beyond the features. `dbanifaces.metrics` also takes features from any extractor: `Evaluator(featurize, Reference.load())`.

### The extractor (0.4.0)

The metrics run on a fine-tune of `facebook/dinov2-large` (Apache-2.0), `metric/dinov2l_ft_r6.safetensors` in the dataset release, fetched at the pinned release and SHA-256 checked. The original model reacts strongly to changes a viewer cannot see, and barely to some a viewer sees at once. Pixel noise of 1/255 moves its FD about as much as a visible blur, JPEG q90 more than a 64 px downscale, and a 10 degree hue rotation hardly at all. The fine-tune was trained on train rows 10,000 to 59,999 (val and test unused) for four things:
- stay close to the original's features on clean images;
- ignore invisible noise, slight JPEG and 1 to 4 px edge-replicated shifts;
- move under hue rotations;
- keep its response to blur, downscaling and visible compression.

FD of 2,000 validation images against the same images clean:

| change | visible? | original | fine-tune |
|---|---|---|---|
| a different draw of real images (reference point) | — | 76.0 | 64.8 |
| pixel noise 1 / 2 / 3 per 255 | no | 28.1 / 96.7 / 165.1 | 2.4 / 3.6 / 5.7 |
| JPEG q90 | no | 103.8 | 5.8 |
| shift 1 px, edge replicated | no | 7.3 | 3.3 |
| Gaussian blur 1 px | yes | 22.7 | 28.8 |
| 64 px and back | yes | 95.0 | 117.5 |
| JPEG q30 | yes | 182.8 | 184.1 |
| hue +10 / +20 / +45 degrees | yes | 0.8 / 2.6 / 11.0 | 101.1 / 563.9 / 1487 |

Known limits:
- Two kinds of change the fine-tune never trained on still score at 0.7 to 0.9 times the original. The grain of a generator's output scores about 0.7 of a 1 px blur, per image. WebP q80 scores 46.
- Hue sensitivity is about three times the target, which was a 10 degree rotation scoring like a 1 px blur.
- Borders and wrapped seams (a 1 px grey frame, a wrapped 1 px shift) stay strongly visible, at 200 to 300.

Scores are therefore not comparable with dbanifaces 0.3.0 (dataset v1.1.0). The `Evaluator` refuses a reference computed with other weights. `DinoV2(base=True)` and `Evaluator(reference, base=True)` give the original model, which, with `revision="v1.1.0"`, reproduces 0.3.0 scores. Against the original in float64 HF `transformers`, both backends agree to about 1e-4 with `base=True`.

JAX note: by default JAX reserves most of the GPU's memory; set `XLA_PYTHON_CLIENT_PREALLOCATE=false` if the training run shares the card.

### The headline number

`ev.compute()["headline"]` (needs the FD and memorisation metrics, so any `compute()` without a metric subset) is one number to minimise:

```
headline = log10(1 + max(0, FD - floor(N))) + u / tau
u        = max(0, memorised_frac - (0.01 + 3 SE)) / 0.99          SE = sqrt(0.01 * 0.99 / N)
```

`floor(N)` is the FD of real held-out images at the same N, measured at N = 1k, 2k, 5k, 10k, 20k and interpolated in log-log between them (7.9 at 10k and 4.2 at 20k for the default train reference), so a perfect generator scores about 0 at any N: 0 to 0.05 on real test images at N from 1k to 30k, against 0.81 for a barely visible blur. The floor is measured on real images that are neither in the reference nor from the test split (the validation rows for the train reference), so the test split was not used to fit anything. `u` is the share of samples copied beyond the calibrated 1% and its sampling noise. The penalty is additive because copying leaves FD at its floor, so a product would stay 0. `tau = 0.281` is solved so that a generator that copies the training set and one that outputs Gaussian noise score the same ("equally worthless"; uniform and pink noise give FD within 2% of Gaussian, so the choice hardly matters). Floors and tau are stored in the reference (`Reference.headline_params`, `scripts/make_headline.py`).

**Selecting versus reporting.** The default reference is built from the train split, so a model is being pushed toward train statistics. To keep a held-out number for the end, build the evaluator on the validation or test split's statistics: `Evaluator(Reference.load(split="val"))`. Select checkpoints and hyperparameters against `"val"`, and report the final model once against `"test"`; neither was seen in training or in fitting the floors. (The memorisation bank and threshold are always the train split's; FD, KID, density and coverage use the chosen split's first 10,000 rows. A val or test reference has a higher floor than the train one, 9.7 against 7.9 at 10k, because 30k reference images estimate the statistics less well than 150k. The headline accounts for it.) Do not tune against the test reference.

| 2,000 test images, | `fd_dinov2` | `memorised_frac` | `headline` |
|---|---|---|---|
| real | 35.9 | 0.007 | 0.00 |
| pixel noise 2/255 (invisible) | 37.7 | 0.007 | 0.44 |
| JPEG q90 (invisible) | 36.1 | 0.008 | 0.07 |
| 5% train copies mixed in | 35.8 | 0.057 | 0.14 |
| 20% train copies mixed in | 35.3 | 0.205 | 0.68 |
| all train copies | 35.2 | 1.000 | 3.53 |
| blur sigma 0.5 / 1 / 2 | 41.4 / 57.0 / 241 | 0.006 / 0.004 / 0.000 | 0.81 / 1.34 / 2.31 |
| JPEG q50 | 79.8 | 0.002 | 1.65 |
| hue rotated +10 degrees | 148 | 0.008 | 2.05 |
| flipped upside down | 631 | 0.000 | 2.78 |
| Gaussian noise | 3,527 | 0.000 | 3.54 |

It is a convention, not a measurement: `tau` encodes "copying is as bad as noise", and 20% copies scores like a mild blur. Read `memorised_frac` next to it. Compare headline values only at the same N, and use it to select models rather than as a training loss (it is built on DINOv2 features and will eventually be gamed). It has not been checked against human ratings.

### Reading the numbers

Measured on the **test** split (not used to build the reference), PyTorch backend, `scripts/floors.py`. The first rows of a split are a stratified sample, so `test[:N]` is the N-image real set.

Real images against the train reference, by sample size. Every metric except KID depends on N, so only compare scores at the same N:

| N | `fd_dinov2` | `kid_dinov2` | `density` | `coverage` | `memorised_frac` |
|---|---|---|---|---|---|
| 1,000 | 71.1 | -0.001 | 1.00 | 0.39 | 0.008 |
| 2,000 | 35.9 | -0.001 | 0.97 | 0.59 | 0.007 |
| 5,000 | 15.1 | 0.000 | 0.99 | 0.88 | 0.010 |
| 10,000 | 7.9 | 0.001 | 0.98 | 0.97 | 0.010 |

The real-data floor is what a perfect generator would score. KID has no floor to subtract (0 +- 0.004 over subsets); `memorised_frac` sits at its 1% calibration (the memorisation threshold, cosine 0.9427, was set on validation and holds on test).

Known problems applied to 2,000 test images (the real floor at N = 2,000 is FD 35.9, KID 0.000, coverage 0.59):

| problem | `fd_dinov2` | `kid_dinov2` | `density` | `coverage` | `memorised_frac` |
|---|---|---|---|---|---|
| Gaussian blur, sigma 0.5 px | 41.4 | 0.057 | 0.84 | 0.54 | 0.006 |
| blur, sigma 1 | 57.0 | 0.211 | 0.67 | 0.46 | 0.004 |
| blur, sigma 2 | 241 | 1.94 | 0.08 | 0.06 | 0.000 |
| 20% of images turned grey | 36.7 | 0.003 | 0.94 | 0.58 | 0.006 |
| flipped upside down | 631 | 4.83 | 0.10 | 0.01 | 0.000 |
| train images instead of generated | 35.2 | -0.003 | 1.14 | 0.72 | 1.000 |
| 20% train images mixed in | 35.3 | -0.002 | 1.04 | 0.64 | 0.205 |

(The brightest-half selection of 1,000 images, a mode drop: FD 85.7 against the N = 1,000 floor of 71.1, KID 0.097.) At this N, mild blur moves FD by about 5 but KID by eight times its noise, so **read KID at small N**; a 20% grey contamination is close to invisible to all of them, and copying is visible only to `memorised_frac` (FD, KID and coverage do not move, as expected).

Palette adherence: a real image scores 4.6 / 5.1 / 7.7 / 1.9 dE (skin / hair / eyes / background) against its own palette, the floor (`dbanifaces.palette.FLOOR`), and 11.0 / 24.1 / 16.0 / 15.6 against another image's palette, chance (`dbanifaces.palette.CHANCE`). Each region's own score is below 0.7x of its shuffled score on 300 validation images (`tests/test_palette.py`).

Cached features: `reference/dinov2l_{train,val,test}.npy` in the npy release hold the CLS features of every row (float16, row for row the same as the split's arrays; `Reference.features(split)`), so floors and your own analyses need no GPU.

Tests (`pytest`; set `DBANIFACES_ROOT` to a local npy release or its Hub repo id for the data tests): loaders (core, torch with workers, Grain with workers), JAX versus PyTorch versus `transformers` DINOv2 (original weights), both backends' fine-tuned features against the release's cached features, the metric formulas (FD against the `sqrtm` formula, KID, density/coverage, memorisation), palette extraction and adherence, and the two backends' Evaluators against each other.

## Build scripts (`build/`)

Run from the repository root with the dataset's working directories (`pilot/` metadata parquet files, `build_data/` intermediates). In order:

1. `pilot_meta.py`, `pilot_funnel.py` (metadata funnel, candidate pools), `full_ids.py`, `full_s_ids.py` (candidate batches; `s_exclude_tags.txt` is the rating-s exclusion list)
2. `full_run.py` (stage 1: fetch, face detection), `full_crop.py` (stage 2: refetch originals, cut the frame), `full_bg.py` (stage 3: parse and background score), `full_feats.py` (stage 4: embeddings and tagger output); `full_*queue.sh` chain them per batch
3. `full_text.py` (text rule), `full_select.py` (dedup, flags, caps, quota, split)
4. `full_assemble.py` (arrays), `tagspec.py` + `full_tags.py` (tags and flags), `full_rejects.py`, `full_hf.py` (Parquet)

The scripts were run as a pipeline on one machine and have not been re-run end to end from a clean checkout. They need `dghs-imgutils`, `anime_face_detector`, `anime_seg` (pin `transformers<5`), `timm`, `torch`, `onnxruntime`, `datasets`.

## Terms

Code: MIT (see `LICENSE`). Data: the images are the original artists' works, derived from the deepghs/danbooru2024-sfw snapshot of 2024-11-18, under that dataset's conditions; see the dataset card and `LICENSES.md`. Not re-checked against live Danbooru.
