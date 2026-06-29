# SGXL noalign snap1904 — reproducible submission

Bit-exact reproduction of `submission_sgxl_snap1904_BEST.zip`, the 1,000-image
StyleGAN-XL noalign fine-tune output uploaded to the CelebV-HQ leaderboard.

## What this is

- **Model**: StyleGAN-XL, fine-tuned from `ffhq256.pkl` on CelebV-HQ frames
  with **no FFHQ alignment** ("noalign" run, run dir `00004-stylegan3-t-noalign_dataset-...`).
- **Snapshot**: `snap_noalign_best_kimg001904.pkl` (kimg 1904, inline FID 5.1116
  on the noalign 35,666-frame reference; current best at that point).
- **Anchor ZIP**: `submission_sgxl_snap1904_BEST.zip` — 1,000 PNG, flat layout,
  `img_0000.png … img_0999.png`, 256×256 RGB.
- **Determinism**: per-image SHA256 manifest + aggregate SHA256 in the
  accompanying `*.meta.json`; **verify-twice** at production time confirmed
  two independent runs produced byte-identical output.

| key | value |
|---|---|
| snapshot pkl SHA256 | `88b5e5086e0803a2fe59a665cc20bb476a8cc97b5506256aae5cf7d437b76ced` |
| anchor ZIP aggregate SHA256 (run1) | `3aaa29e17856b56785cc392c3cb17e247a48c8294cb7787816dae4b5de14f5bd` |
| seeds | 0..999 (one image per seed) |
| truncation_psi | 1.0 (no truncation) |
| noise_mode | `const` (gen_utils.w_to_img default) |
| z RNG | `np.random.RandomState(seed).randn(1, G.z_dim)` (per-seed) |
| save | `PIL.Image.save(..., format='PNG', optimize=False)` |
| determinism flags | `torch.use_deterministic_algorithms(True, warn_only=True)`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8` |

## Files

| file | what it is |
|---|---|
| `generate_submission.py` | thin wrapper. Locks the anchor kwargs and calls `submit_sgxl.main.callback(...)`. |
| `submit_sgxl.py` | the original production script (one of the project scripts). Contains the actual generation + save + verify-twice logic. **Do not edit** — it is the reference implementation that produced the anchor. |
| `requirements.txt` | `pip freeze` from the Windows env that produced the anchor. **Contains Windows-only entries** (dlib local-path wheel, pywin32 fingerprints). Use for Windows reproduction only. |
| `environment.yml` | `conda env export` from the same Windows env. Same warning as above. |
| `Dockerfile` | Linux reproduction path. Installs torch from the cu118 wheel index and a minimal Linux-clean dep set (does NOT consume `requirements.txt`).  Clones the official SGXL repo (`autonomousvision/stylegan-xl`) at a pinned commit. |
| `LICENSE` | MIT, covers only the scripts in this repo. The SGXL code (`autonomousvision/stylegan-xl`) and the model weights inherit their upstream licenses (non-commercial). |

The weights pkl (`snap_noalign_best_kimg001904.pkl`, ~1.06 GB) is **not** in
the repo — it exceeds the GitHub 100 MB single-file limit and the 5 GB repo
soft cap. It is distributed as a **GitHub Release asset**:

- **Download**: https://github.com/Hyunchan99/AI518-Face-Generation-Challenge/releases/tag/weights-v1
- **File**: `snap_noalign_best_kimg001904.pkl`
- **SHA256**: `88b5e5086e0803a2fe59a665cc20bb476a8cc97b5506256aae5cf7d437b76ced`

After downloading, verify the hash and pass the local path via `--snapshot=...`
in the reproduction steps below. Example (PowerShell):

```powershell
gh release download weights-v1 -R Hyunchan99/AI518-Face-Generation-Challenge
(Get-FileHash snap_noalign_best_kimg001904.pkl -Algorithm SHA256).Hash
# expect: 88B5E5086E0803A2FE59A665CC20BB476A8CC97B5506256AAE5CF7D437B76CED
```

## Reproduction — Windows (original environment)

The anchor was produced on Windows 11 with miniconda env `stylegan2`,
torch 2.0.1+cu118, cuDNN 8700. To reproduce on the same machine:

```powershell
# 1) activate the env that has torch / SGXL deps installed
. C:\dgm\activate_sgxl.ps1

# 2) cuBLAS determinism flag (matches the anchor run)
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'

# 3) make the SGXL repo importable (legacy / dnnlib / torch_utils)
$env:SGXL_REPO = 'C:\dgm\stylegan-xl'   # or wherever you cloned it

# 4) run the wrapper from the repo root
cd D:\path\to\this\repo
python generate_submission.py `
    --snapshot=D:\path\to\snap_noalign_best_kimg001904.pkl `
    --out-root=.\out
```

Expected: `out/submission_sgxl_snap1904.zip` is produced, verify-twice
prints `OK aggregates match`, and the wrapper prints `ANCHOR MATCH OK`
with aggregate SHA256 `3aaa29e1...4f5bd`.

The SGXL repo is **not vendored** in this repository. Clone it separately:

```powershell
git clone https://github.com/autonomousvision/stylegan-xl.git C:\dgm\stylegan-xl
cd C:\dgm\stylegan-xl
git checkout 4241ff9cfeb69d617427107a75d69e9d1c2d92f2
```

(The pinned commit `4241ff9` is the one the anchor was produced against.
Without the pin, future upstream changes to the SGXL repo could subtly
shift the JIT-compiled CUDA ops or the gen_utils path.)

### Windows env-export caveat
`requirements.txt` and `environment.yml` were captured on Windows and
contain entries that will not install on Linux:

```
dlib @ file:///C:/bld/dlib-split_1753311238561/work
```

(plus possibly `pywin32`, `windows-curses`, etc.) Do **not** feed these
files to `pip install -r` on a Linux system — use the Dockerfile instead.

## Reproduction — Linux (Docker)

```bash
# 1) build the image (includes SGXL repo @ pinned commit)
docker build -t sgxl-noalign-1904 .

# 2) run the wrapper, mounting the weights and an output dir
docker run --rm --gpus all \
  -v /host/path/to/snap_noalign_best_kimg001904.pkl:/snap.pkl:ro \
  -v /host/path/to/out:/out \
  sgxl-noalign-1904 \
  python /workspace/generate_submission.py \
    --snapshot=/snap.pkl \
    --out-root=/out
```

The Dockerfile:
- builds on `nvidia/cuda:11.8.0-devel-ubuntu22.04` (not `-runtime-`; SGXL's
  custom CUDA ops are JIT-compiled at first use and need nvcc / g++).
- installs torch from the official `download.pytorch.org/whl/cu118` index
  (not from `requirements.txt`).
- clones `autonomousvision/stylegan-xl` at commit `4241ff9c` and exposes
  it via `SGXL_REPO=/opt/stylegan-xl`.

## Inputs in detail

- 1,000 seeds: `0, 1, 2, …, 999`.
- One latent z per seed: `z = np.random.RandomState(seed).randn(1, G.z_dim)`.
  A fresh `RandomState` is built for each seed; the global numpy/torch state
  is irrelevant to the z draw.
- `truncation_psi = 1.0` — the dlatent w is taken as-is, no interpolation
  toward `w_avg`.
- `noise_mode = 'const'` — synthesis layers use the buffered constant noise
  baked into the weights (no per-call random noise injection).
- Save: each image is `PIL.Image.fromarray(np_uint8_HWC, 'RGB')
  .save(path, format='PNG', optimize=False)`.
- Archive: `zipfile.ZipFile(..., 'w', ZIP_DEFLATED, compresslevel=6)`,
  flat layout, no subdirectories.

## What "ANCHOR MATCH" means

Running `generate_submission.py` will:
1. Generate 1,000 images (run 1).
2. Generate 1,000 images again (run 2, the verify pass).
3. Compute per-file SHA256 + aggregate SHA256 over both runs.
4. Assert `run1_aggregate == run2_aggregate` (verify-twice).
5. Write `submission_sgxl_snap1904.zip` and `.meta.json`.
6. Compare `run1_aggregate` against the locked anchor value
   `3aaa29e1...4f5bd`; print `ANCHOR MATCH OK` on success.

Anchor match has been validated on the original Windows machine
(see `dryrun.log`, produced by Task 4 of the repo setup).

## What's NOT covered here

- Training the model from scratch. The fine-tune was a >2-day run on a
  single RTX 3090; the repo only covers inference / submission.
- Leaderboard upload. The anchor ZIP was uploaded **manually** by the
  user; this repo does not contain leaderboard submission code, and
  leaderboard upload is intentionally outside the automated path.
- The CelebV-HQ frames pipeline (raw → frames → noalign_256 → dataset.zip).
  See the parent project's docs for that flow.
