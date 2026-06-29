"""Generate report figures for SGXL noalign submission.

fig1: samples_grid.png  — 6x6 grid of 36 generated samples (seeds 0..35) from
                          snap_noalign_best_kimg001904.pkl, psi=1.0, noise_mode='const'.
fig2: align_vs_noalign.png — 4 CelebV-HQ frames, left=FFHQ-aligned (dlib 68-pt),
                              right=raw bbox crop (frames 512 -> lanczos 256).

Both write under submission_repo\figs\.
"""
import os, sys, glob
import numpy as np
import torch
from PIL import Image

# --- SGXL path so legacy / dnnlib / torch_utils resolve ---
SGXL_REPO = r'C:\dgm\stylegan-xl'
sys.path.insert(0, SGXL_REPO)
import legacy, dnnlib
from torch_utils import gen_utils

PKL       = r'D:\datasets\celebvhq\runs_sgxl\preserved_snaps_noalign\snap_noalign_best_kimg001904.pkl'
FRAMES    = r'D:\datasets\celebvhq\frames'
PREDICTOR = r'D:\datasets\celebvhq\scripts\shape_predictor_68_face_landmarks.dat'
OUT       = r'D:\datasets\celebvhq\submission_repo\figs'
DEVICE    = 'cuda' if torch.cuda.is_available() else 'cpu'

# ===========================================================================
# fig 1: samples_grid.png
# ===========================================================================
def make_samples_grid():
    print(f'[fig1] loading {PKL}', flush=True)
    with dnnlib.util.open_url(PKL) as f:
        G = legacy.load_network_pkl(f)['G_ema'].to(DEVICE).eval().requires_grad_(False)
    print(f'[fig1] G z_dim={G.z_dim} img_res={G.img_resolution}', flush=True)

    imgs = []
    for seed in range(36):
        w = gen_utils.get_w_from_seed(G, 1, DEVICE, 1.0,
                                       seed=seed, centroids_path=None, class_idx=None)
        im = gen_utils.w_to_img(G, w, to_np=True)
        if im.ndim == 4:
            im = im[0]
        imgs.append(im)
        if (seed + 1) % 6 == 0:
            print(f'[fig1]   {seed+1}/36', flush=True)

    cell = 256
    grid = np.zeros((cell * 6, cell * 6, 3), dtype=np.uint8)
    for i, im in enumerate(imgs):
        r, c = i // 6, i % 6
        grid[r*cell:(r+1)*cell, c*cell:(c+1)*cell] = im

    out_path = os.path.join(OUT, 'samples_grid.png')
    Image.fromarray(grid, 'RGB').save(out_path, format='PNG', optimize=False)
    print(f'[fig1] saved {out_path}  ({grid.shape[1]}x{grid.shape[0]})', flush=True)

    # release G before fig2 (free GPU)
    del G
    torch.cuda.empty_cache()


# ===========================================================================
# fig 2: align_vs_noalign.png
# ===========================================================================
# FFHQ alignment helpers — adapted from D:\datasets\celebvhq\scripts\align_ffhq.py
# (same NVIDIA FFHQ logic; deterministic, no training)
import dlib

_det = None
_pred = None
def _get_models():
    global _det, _pred
    if _det is None:
        _det = dlib.get_frontal_face_detector()
        _pred = dlib.shape_predictor(PREDICTOR)
    return _det, _pred

def landmarks_of(img_np):
    det, pred = _get_models()
    dets = det(img_np, 1)
    if len(dets) == 0:
        return None
    d = max(dets, key=lambda r: (r.right() - r.left()) * (r.bottom() - r.top()))
    shape = pred(img_np, d)
    return np.array([[p.x, p.y] for p in shape.parts()], dtype=np.float32)

def align_face_to_size(img, lm, output_size=256, transform_size=1024):
    eye_left   = np.mean(lm[36:42], axis=0)
    eye_right  = np.mean(lm[42:48], axis=0)
    eye_avg    = (eye_left + eye_right) * 0.5
    eye_to_eye = eye_right - eye_left
    mouth_avg  = (lm[48] + lm[54]) * 0.5
    eye_to_mouth = mouth_avg - eye_avg
    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x)
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y = np.flipud(x) * [-1, 1]
    c = eye_avg + eye_to_mouth * 0.1
    quad = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])
    qsize = float(np.hypot(*x) * 2)

    shrink = int(np.floor(qsize / output_size * 0.5))
    if shrink > 1:
        rsize = (int(round(img.size[0] / shrink)), int(round(img.size[1] / shrink)))
        img = img.resize(rsize, Image.LANCZOS)
        quad /= shrink
        qsize /= shrink

    border = max(int(round(qsize * 0.1)), 3)
    crop = (int(np.floor(min(quad[:, 0]))),
            int(np.floor(min(quad[:, 1]))),
            int(np.ceil(max(quad[:, 0]))),
            int(np.ceil(max(quad[:, 1]))))
    crop = (max(crop[0] - border, 0), max(crop[1] - border, 0),
            min(crop[2] + border, img.size[0]), min(crop[3] + border, img.size[1]))
    if crop[2] - crop[0] < img.size[0] or crop[3] - crop[1] < img.size[1]:
        img = img.crop(crop)
        quad -= crop[0:2]

    img = img.transform((transform_size, transform_size), Image.QUAD,
                        (quad + 0.5).flatten(), Image.BILINEAR)
    if output_size < transform_size:
        img = img.resize((output_size, output_size), Image.LANCZOS)
    return img


def make_align_vs_noalign():
    # iterate clip dirs in order, pick first 4 frames where alignment succeeds
    clips = sorted(os.listdir(FRAMES))
    chosen = []  # list of (clip_id, frame_path, aligned_256, noalign_256)
    for c in clips:
        if len(chosen) >= 4:
            break
        cdir = os.path.join(FRAMES, c)
        if not os.path.isdir(cdir):
            continue
        fs = sorted(glob.glob(os.path.join(cdir, 'f*.png')))
        if not fs:
            continue
        frame_path = fs[0]
        try:
            src = Image.open(frame_path).convert('RGB')
            lm = landmarks_of(np.array(src))
            if lm is None:
                print(f'[fig2] skip {c}: no_face', flush=True)
                continue
            aligned = align_face_to_size(src, lm, output_size=256, transform_size=1024)
            noalign = src.resize((256, 256), Image.LANCZOS)
            chosen.append((c, frame_path, np.array(aligned), np.array(noalign)))
            print(f'[fig2] ok {c}: aligned + noalign ready ({len(chosen)}/4)', flush=True)
        except Exception as e:
            print(f'[fig2] skip {c}: {e}', flush=True)

    if not chosen:
        print('[fig2] FAIL: no usable frames', flush=True)
        return

    n = len(chosen)
    cell = 256
    gap = 8         # spacing between cells
    label_h = 32    # top label row
    title_h = 28    # column titles
    margin = 16
    W = margin * 2 + 2 * cell + gap
    H = margin * 2 + title_h + n * (cell + gap) - gap

    canvas = np.full((H, W, 3), 245, dtype=np.uint8)  # light gray
    # column titles
    try:
        from PIL import ImageDraw, ImageFont
        canvas_img = Image.fromarray(canvas, 'RGB')
        draw = ImageDraw.Draw(canvas_img)
        try:
            font = ImageFont.truetype('arial.ttf', 18)
            font_small = ImageFont.truetype('arial.ttf', 12)
        except Exception:
            font = ImageFont.load_default()
            font_small = ImageFont.load_default()
        draw.text((margin + cell // 2 - 50, margin), 'FFHQ-aligned', fill=(0, 0, 0), font=font)
        draw.text((margin + cell + gap + cell // 2 - 50, margin), 'noalign (bbox)', fill=(0, 0, 0), font=font)
        canvas = np.array(canvas_img)
    except Exception:
        pass

    for i, (cid, fp, a, n_img) in enumerate(chosen):
        y = margin + title_h + i * (cell + gap)
        x1 = margin
        x2 = margin + cell + gap
        canvas[y:y+cell, x1:x1+cell] = a
        canvas[y:y+cell, x2:x2+cell] = n_img

    out_path = os.path.join(OUT, 'align_vs_noalign.png')
    Image.fromarray(canvas, 'RGB').save(out_path, format='PNG', optimize=False)
    print(f'[fig2] saved {out_path}  ({W}x{H}, {n} rows)', flush=True)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    make_samples_grid()
    make_align_vs_noalign()
    print('DONE')
