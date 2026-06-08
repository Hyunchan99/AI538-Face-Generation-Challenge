"""Deterministic generation + ZIP submission builder for SGXL snapshots.

Mirror of submit_r3gan.py adapted for StyleGAN-XL:
  - sys.path -> C:\\dgm\\stylegan-xl (legacy/dnnlib/training_utils resolve there)
  - Generator inference uses torch_utils.gen_utils.get_w_from_seed + w_to_img
    (SuperresGenerator's standard inference path; matches eval_sgxl_4metric.py
    so the submitted images come from the same code path as the measured ones)
  - Truncation psi defaults to 1.0 (no truncation), same as eval / leaderboard convention.
  - Outputs go under submissions_sgxl/.
  - Otherwise: same determinism setup, same per-image SHA256, same aggregate digest,
    same zip layout (flat img_0000.png .. img_0999.png, ZIP_DEFLATED level 6).

CLI:
  python submit_sgxl.py
    --snapshot=PATH_TO_SGXL_PKL --kimg=NNN [--out-root DIR]
    [--num-imgs=1000] [--seed-base=0]
    [--truncation-psi=1.0]
    [--verify-twice/--no-verify-twice]
"""
import os, sys, hashlib, json, time, random, zipfile, shutil
import numpy as np
import torch
import click
from PIL import Image

SGXL_REPO = r'C:\dgm\stylegan-xl'
sys.path.insert(0, SGXL_REPO)


def set_deterministic(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception as e:
        print(f'[det] use_deterministic_algorithms FAIL: {e}', flush=True)


def load_generator(pkl_path, device):
    import legacy, dnnlib
    print(f'[gen] loading {pkl_path}', flush=True)
    with dnnlib.util.open_url(pkl_path) as f:
        data = legacy.load_network_pkl(f)
    G = data['G_ema'].to(device).eval().requires_grad_(False)
    print(f'[gen] G z_dim={G.z_dim} c_dim={G.c_dim} img_res={G.img_resolution}', flush=True)
    return G


def gen_one_seed(G, seed, device, truncation_psi=1.0):
    from torch_utils import gen_utils
    w = gen_utils.get_w_from_seed(G, 1, device, truncation_psi,
                                   seed=seed, centroids_path=None,
                                   class_idx=None)
    img = gen_utils.w_to_img(G, w, to_np=True)
    if img.ndim == 4:
        img = img[0]
    return img  # uint8 HWC


def sha256_file(path, buf=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(buf), b''):
            h.update(chunk)
    return h.hexdigest()


def aggregate_digest(per_file):
    h = hashlib.sha256()
    for k in sorted(per_file.keys()):
        h.update(k.encode() + b':' + per_file[k].encode() + b'\n')
    return h.hexdigest()


def run_generation(snapshot, out_dir, num_imgs, seed_base, device, truncation_psi):
    set_deterministic(seed=0)
    os.makedirs(out_dir, exist_ok=True)
    G = load_generator(snapshot, device)
    t0 = time.time()
    for i in range(num_imgs):
        seed = seed_base + i
        out_path = os.path.join(out_dir, f'img_{i:04d}.png')
        img = gen_one_seed(G, seed, device, truncation_psi=truncation_psi)
        Image.fromarray(img, 'RGB').save(out_path, format='PNG', optimize=False)
        if (i + 1) % 200 == 0:
            print(f'[gen]   {i+1}/{num_imgs} ({(time.time()-t0):.1f}s)', flush=True)
    per_file = {}
    for i in range(num_imgs):
        name = f'img_{i:04d}.png'
        per_file[name] = sha256_file(os.path.join(out_dir, name))
    agg = aggregate_digest(per_file)
    return per_file, agg, time.time() - t0


def zip_flat(src_dir, zip_path):
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fn in sorted(os.listdir(src_dir)):
            if fn.endswith('.png'):
                zf.write(os.path.join(src_dir, fn), arcname=fn)
    return os.path.getsize(zip_path)


@click.command()
@click.option('--snapshot', required=True, type=str)
@click.option('--kimg', required=True, type=int)
@click.option('--out-root', default=r'D:\datasets\celebvhq\submissions_sgxl')
@click.option('--num-imgs', default=1000, type=int)
@click.option('--seed-base', default=0, type=int)
@click.option('--truncation-psi', default=1.0, type=float)
@click.option('--verify-twice/--no-verify-twice', default=True)
@click.option('--device', default='cuda')
def main(snapshot, kimg, out_root, num_imgs, seed_base, truncation_psi, verify_twice, device):
    print(f'=== submit_sgxl.py snap={kimg} ===', flush=True)
    print(f'  snapshot       : {snapshot}', flush=True)
    print(f'  num_imgs       : {num_imgs}', flush=True)
    print(f'  seed_base      : {seed_base}  (range {seed_base}..{seed_base+num_imgs-1})', flush=True)
    print(f'  truncation_psi : {truncation_psi}', flush=True)
    print(f'  verify_twice   : {verify_twice}', flush=True)
    print(f'  device         : {device}', flush=True)
    print(f'  CUBLAS_WORKSPACE_CONFIG = {os.environ.get("CUBLAS_WORKSPACE_CONFIG", "(unset!)")}', flush=True)

    os.makedirs(out_root, exist_ok=True)
    run1_dir = os.path.join(out_root, f'snap{kimg}')
    run2_dir = os.path.join(out_root, f'snap{kimg}_run2')

    print(f'\n--- run 1 ---', flush=True)
    if os.path.exists(run1_dir):
        shutil.rmtree(run1_dir)
    pf1, agg1, t1 = run_generation(snapshot, run1_dir, num_imgs, seed_base, device, truncation_psi)
    print(f'[gen] run1 aggregate SHA256 = {agg1}  ({t1:.1f}s)', flush=True)

    verified = None
    agg2 = None
    if verify_twice:
        print(f'\n--- run 2 (determinism verify) ---', flush=True)
        if os.path.exists(run2_dir):
            shutil.rmtree(run2_dir)
        pf2, agg2, t2 = run_generation(snapshot, run2_dir, num_imgs, seed_base, device, truncation_psi)
        print(f'[gen] run2 aggregate SHA256 = {agg2}  ({t2:.1f}s)', flush=True)
        verified = (agg1 == agg2)
        if not verified:
            mismatches = [k for k in pf1 if pf1[k] != pf2[k]]
            print(f'[VERIFY] FAIL  aggregates differ. {len(mismatches)} per-image mismatches.', flush=True)
            for k in mismatches[:10]:
                print(f'  {k}: run1={pf1[k][:16]}... run2={pf2[k][:16]}...', flush=True)
        else:
            print(f'[VERIFY] OK  aggregates match.', flush=True)
            shutil.rmtree(run2_dir)

    zip_path = os.path.join(out_root, f'submission_sgxl_snap{kimg}.zip')
    if os.path.exists(zip_path):
        os.remove(zip_path)
    zip_bytes = zip_flat(run1_dir, zip_path)
    print(f'[zip] {zip_path}  size={zip_bytes/1e6:.2f} MB', flush=True)

    meta = {
        'kimg': kimg,
        'snapshot': snapshot,
        'num_imgs': num_imgs,
        'seed_base': seed_base,
        'seed_range': [seed_base, seed_base + num_imgs - 1],
        'truncation_psi': truncation_psi,
        'image_resolution': 256,
        'image_format': 'PNG',
        'image_naming': 'img_NNNN.png (flat, 0000..0999)',
        'aggregate_sha256_run1': agg1,
        'verify_twice': verify_twice,
        'aggregate_sha256_run2': agg2,
        'deterministic_verified': verified,
        'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        'zip_path': zip_path,
        'zip_size_bytes': zip_bytes,
        'zip_size_mb': zip_bytes / 1e6,
        'per_image_sha256': pf1,
        'run1_dir': run1_dir,
        'track': 'sgxl',
    }
    meta_path = os.path.join(out_root, f'submission_sgxl_snap{kimg}.meta.json')
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    print(f'[meta] {meta_path}', flush=True)

    print(f'\n=== DONE snap={kimg} ===', flush=True)
    print(f'  zip   : {zip_path}  ({zip_bytes/1e6:.2f} MB)', flush=True)
    print(f'  meta  : {meta_path}', flush=True)
    print(f'  agg   : {agg1}', flush=True)
    print(f'  det   : {verified}', flush=True)


if __name__ == '__main__':
    main()
