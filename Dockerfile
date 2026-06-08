# Dockerfile — Linux reproduction of SGXL noalign snap1904 submission.
#
# Why -devel- and not -runtime-: StyleGAN-XL ships custom CUDA ops
# (upfirdn2d, bias_act, filtered_lrelu) that are JIT-compiled at first
# call via torch.utils.cpp_extension. That requires nvcc + g++, which
# are only present in the -devel- image.
FROM nvidia/cuda:11.8.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
# Required for deterministic cuBLAS on a single GPU (matches the anchor run).
ENV CUBLAS_WORKSPACE_CONFIG=:4096:8

# ----- OS deps -----
RUN apt-get update && apt-get install -y --no-install-recommends \
      git \
      python3.9 python3.9-dev python3.9-distutils python3-pip \
      build-essential ninja-build \
      libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.9 1 \
 && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.9 1 \
 && python -m pip install --no-cache-dir --upgrade pip==24.0 setuptools==70.0.0 wheel==0.43.0

# ----- torch (must come from the cu118 wheel index, NOT from PyPI) -----
# We pin the exact versions used to produce the anchor ZIP on Windows.
# Do not use requirements.txt for this — it contains Windows-only paths.
RUN pip install --no-cache-dir \
      --index-url https://download.pytorch.org/whl/cu118 \
      torch==2.0.1+cu118 torchvision==0.15.2+cu118

# ----- Python deps (minimal Linux-clean set) -----
# Pinned to versions captured in requirements.txt (Windows env) for parity,
# but excluding Windows-only entries (dlib local wheel, pywin32, etc.).
RUN pip install --no-cache-dir \
      click==8.1.8 \
      numpy==1.26.4 \
      pillow==11.3.0 \
      scipy==1.13.1 \
      timm==0.4.12 \
      tqdm==4.67.3 \
      psutil==7.2.2 \
      ninja==1.13.0 \
      pyspng==0.1.4 \
      imageio==2.37.2 \
      ftfy==6.1.1 \
      regex==2026.1.15 \
      requests==2.28.1

# ----- StyleGAN-XL repo (pinned to the exact commit used at anchor production) -----
ENV SGXL_COMMIT=4241ff9cfeb69d617427107a75d69e9d1c2d92f2
WORKDIR /opt
RUN git clone https://github.com/autonomousvision/stylegan-xl.git \
 && cd stylegan-xl \
 && git checkout ${SGXL_COMMIT}

# Optional: the stylegan-xl repo expects to be the sys.path root for `legacy`,
# `dnnlib`, `torch_utils` imports.
ENV SGXL_REPO=/opt/stylegan-xl

# ----- Our wrapper + adapted submit script -----
WORKDIR /workspace
COPY generate_submission.py submit_sgxl.py /workspace/

# Default invocation: caller must mount the anchor pkl + an output volume.
#   docker run --gpus all \
#     -v /host/path/snap_noalign_best_kimg001904.pkl:/snap.pkl:ro \
#     -v /host/path/out:/out \
#     <image> \
#     python /workspace/generate_submission.py \
#       --snapshot=/snap.pkl --out-root=/out
CMD ["python", "/workspace/generate_submission.py", "--help"]
