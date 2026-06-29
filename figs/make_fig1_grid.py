"""Figure 1: 6x6 uncurated sample grid from snap1904 (seeds 0..35, in order)."""
import os
from PIL import Image

SRC = r'D:\datasets\celebvhq\submissions_noalign\snap1904'   # already-extracted PNGs (ZIP untouched)
OUT = r'D:\datasets\celebvhq\submission_repo\figs\samples_grid.png'

cell = 256
grid_n = 6
canvas = Image.new('RGB', (cell * grid_n, cell * grid_n))

for i in range(36):  # seeds 0..35, strict order, no cherry-pick
    p = os.path.join(SRC, f'img_{i:04d}.png')
    im = Image.open(p).convert('RGB')
    if im.size != (cell, cell):
        im = im.resize((cell, cell), Image.LANCZOS)
    r, c = i // grid_n, i % grid_n
    canvas.paste(im, (c * cell, r * cell))

canvas.save(OUT, format='PNG', optimize=False)
print(f'saved {OUT}  size={canvas.size[0]}x{canvas.size[1]}')
