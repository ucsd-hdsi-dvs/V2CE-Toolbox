# V2CE: Video to Continuous Events Simulator (ICRA 2024) - inference and evaluation, no training.
#
#   docker build -t v2ce:demo .
#   python3 docker/fetch_data.py <data>        # weights + the authors' MVSEC test split (HTTP ranges)
#   docker run --rm --init --gpus all --shm-size=2g -v <data>:/data -v <out>:/out v2ce:demo
#
# <out> must be writable for uid 1001 (or add --user "$(id -u):$(id -g)").
FROM python:3.10-slim-bookworm

# The dependencies of torch come from PyPI first: the PyTorch index offers sources only for some.
RUN pip install --no-cache-dir "setuptools<70" wheel numpy==1.23.5 Pillow==9.4.0 filelock jinja2 \
        networkx==3.1 requests sympy==1.12 typing_extensions==4.12.2
RUN pip install --no-cache-dir torch==2.0.0+cu118 torchvision==0.15.1+cu118 \
        --index-url https://download.pytorch.org/whl/cu118
RUN pip install --no-cache-dir opencv-python-headless==4.8.0.76 pytorch_lightning==1.9.0 \
        torchmetrics==0.11.4 tensorboard==2.12.3 dotdict==0.1 einops==0.6.1 h5py==3.9.0 \
        kornia==0.7.0 matplotlib==3.7.2 numba==0.57.1 pandas==2.1.0 pathlib2==2.3.7.post1 \
        plotly==5.16.1 pytz==2022.7 PyYAML==6.0.1 scikit-learn==1.3.0 scikit-image==0.21.0 \
        scipy==1.10.1 tqdm==4.64.1

# cuDNN opens libnvrtc.so by its plain name, but the wheel ships it under a hashed one.
RUN mkdir /opt/nvrtc \
 && ln -s /usr/local/lib/python3.10/site-packages/torch/lib/libnvrtc-*.so.11.2 /opt/nvrtc/libnvrtc.so
ENV LD_LIBRARY_PATH=/opt/nvrtc

WORKDIR /opt/v2ce
COPY . .
# The dataset class reads the split list from this fixed path of the authors' machine.
RUN mkdir -p /tsukimi/datasets/MVSEC /data /out \
 && ln -s /opt/v2ce/train/scripts/data/data_paths_new.pkl /tsukimi/datasets/MVSEC/data_paths_new.pkl \
 && useradd --uid 1001 --create-home osrr && chown osrr:osrr /out
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/mpl NUMBA_CACHE_DIR=/tmp/numba
USER osrr
CMD ["bash", "docker/run_demo.sh"]
