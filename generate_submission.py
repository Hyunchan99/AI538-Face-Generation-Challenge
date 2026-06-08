"""generate_submission.py — Reproducible 1,000-image submission for SGXL noalign snap1904.

This is a THIN WRAPPER around submit_sgxl.py. The output-producing logic
(RNG seeding, w sampling, save format, deterministic flags) is **identical**
to submit_sgxl.py — this file only re-exports its main entry point with the
specific kwargs for the anchor submission.

Anchor (locked):
  - pkl:  snap_noalign_best_kimg001904.pkl  (SGXL noalign run 00004, kimg 1904)
  - ZIP:  submission_sgxl_snap1904_BEST.zip
  - num_imgs:        1000
  - seed-base:       0          (seeds 0..999)
  - truncation_psi:  1.0        (no truncation)
  - noise_mode:      const      (gen_utils.w_to_img default, not overridden)
  - resolution:      256x256 RGB PNG (optimize=False)
  - aggregate_sha256_run1: 3aaa29e17856b56785cc392c3cb17e247a48c8294cb7787816dae4b5de14f5bd

Reproducibility flags (set inside submit_sgxl.set_deterministic):
  - random.seed(0), np.random.seed(0), torch.manual_seed(0), torch.cuda.manual_seed_all(0)
  - torch.backends.cudnn.deterministic = True
  - torch.backends.cudnn.benchmark = False (implied)
  - torch.use_deterministic_algorithms(True, warn_only=True)
  - CUBLAS_WORKSPACE_CONFIG=:4096:8  (set by caller; required for cuBLAS determinism)

z RNG (per gen_utils.get_w_from_seed): np.random.RandomState(seed).randn(1, G.z_dim)
  - A fresh RandomState is constructed per-seed, so global numpy state is
    irrelevant to z sampling. Determinism is anchored by the seed argument only.

Usage:
    # Linux/Docker:
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    python generate_submission.py \
        --snapshot=/path/to/snap_noalign_best_kimg001904.pkl \
        --out-root=./out

    # Windows (matches the run that produced the anchor ZIP):
    $env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
    python generate_submission.py `
        --snapshot=D:\path\to\snap_noalign_best_kimg001904.pkl `
        --out-root=D:\out

After completion, ./out/submission_sgxl_snap1904.zip should be produced
with verify-twice OK and aggregate SHA256 matching the anchor.
"""
import os
import sys
import click

# submit_sgxl.py expects to find the SGXL repo on sys.path so that
# `legacy`, `dnnlib`, `torch_utils` resolve. Caller must `cd` to the SGXL
# repo root or set SGXL_REPO env var before running.
SGXL_REPO_ENV = os.environ.get('SGXL_REPO')
if SGXL_REPO_ENV and os.path.isdir(SGXL_REPO_ENV):
    sys.path.insert(0, SGXL_REPO_ENV)

# `submit_sgxl` itself prepends C:\dgm\stylegan-xl, which is fine on the
# original Windows workstation but not portable. Caller is responsible for
# ensuring the SGXL repo is reachable (see README "Linux/Docker reproduction").
from submit_sgxl import main as submit_sgxl_main  # noqa: E402


ANCHOR_KIMG          = 1904
ANCHOR_NUM_IMGS      = 1000
ANCHOR_SEED_BASE     = 0
ANCHOR_TRUNCATION_PSI = 1.0
ANCHOR_VERIFY_TWICE  = True
ANCHOR_AGGREGATE_SHA = '3aaa29e17856b56785cc392c3cb17e247a48c8294cb7787816dae4b5de14f5bd'


@click.command()
@click.option('--snapshot', required=True, type=str,
              help='Path to snap_noalign_best_kimg001904.pkl (the anchor pkl).')
@click.option('--out-root', required=True, type=str,
              help='Output directory. ZIP + meta.json will be written here.')
@click.option('--device', default='cuda', type=str)
def main(snapshot, out_root, device):
    """Reproduce submission_sgxl_snap1904_BEST.zip exactly.

    Internally invokes submit_sgxl.main with the anchor kwargs. The click
    standalone_mode=False trick lets us call a click command programmatically.
    """
    if 'CUBLAS_WORKSPACE_CONFIG' not in os.environ:
        print('[generate_submission] WARN: CUBLAS_WORKSPACE_CONFIG is not set; '
              'cuBLAS determinism is not guaranteed. Set it to ":4096:8" before '
              'invoking python. The original anchor ZIP was produced with this set.',
              flush=True)

    print(f'[generate_submission] anchor reproduction')
    print(f'  snapshot           : {snapshot}')
    print(f'  out_root           : {out_root}')
    print(f'  num_imgs           : {ANCHOR_NUM_IMGS}')
    print(f'  seed_base          : {ANCHOR_SEED_BASE} (seeds {ANCHOR_SEED_BASE}..{ANCHOR_SEED_BASE+ANCHOR_NUM_IMGS-1})')
    print(f'  truncation_psi     : {ANCHOR_TRUNCATION_PSI}')
    print(f'  verify_twice       : {ANCHOR_VERIFY_TWICE}')
    print(f'  expected aggregate : {ANCHOR_AGGREGATE_SHA}')
    print(f'  device             : {device}')

    submit_sgxl_main.callback(
        snapshot=snapshot,
        kimg=ANCHOR_KIMG,
        out_root=out_root,
        num_imgs=ANCHOR_NUM_IMGS,
        seed_base=ANCHOR_SEED_BASE,
        truncation_psi=ANCHOR_TRUNCATION_PSI,
        verify_twice=ANCHOR_VERIFY_TWICE,
        device=device,
    )

    # Post-run check: compare aggregate SHA256 to anchor.
    import json
    meta_path = os.path.join(out_root, f'submission_sgxl_snap{ANCHOR_KIMG}.meta.json')
    if os.path.exists(meta_path):
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        run1 = meta.get('aggregate_sha256_run1')
        if run1 == ANCHOR_AGGREGATE_SHA:
            print(f'\n[generate_submission] ANCHOR MATCH OK: {run1}')
        else:
            print(f'\n[generate_submission] !! ANCHOR MISMATCH !!')
            print(f'  produced: {run1}')
            print(f'  expected: {ANCHOR_AGGREGATE_SHA}')


if __name__ == '__main__':
    main()
