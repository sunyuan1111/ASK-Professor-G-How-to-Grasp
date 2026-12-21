# Ask Professor G (IROS 2026): offline (cached LLM output) grasp pipeline, CPU only.
#
# Build (also fetches the few Git LFS assets the demo needs, about 3 MB):
#   docker build -t osrr/sunyuan1111__ask-professor-g-how-to-grasp:demo .
# Run (tests, cached pipeline, CEM figure protocol; ends with "[demo] RESULT: ..."):
#   docker run --rm osrr/sunyuan1111__ask-professor-g-how-to-grasp:demo
# Keep the images and JSON files:
#   mkdir -p out && chmod a+w out
#   docker run --rm -v "$PWD/out:/out" -e OUT_DIR=/out osrr/sunyuan1111__ask-professor-g-how-to-grasp:demo
# The online stages need your own LLM key and are not run here.
FROM python:3.11-slim-bookworm

# libglu1-mesa: without libGLU PyRender fails and the pipeline uses its orthographic fallback, with no console message.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libegl1 libgl1 libglu1-mesa libgles2 libgl1-mesa-dri libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Versions are pinned for repeatability only; an unpinned install also worked (2026-12, NumPy 2.4.6).
RUN pip install --no-cache-dir \
        numpy==1.26.4 scipy==1.13.1 pillow==10.4.0 PyYAML==6.0.2 \
        trimesh==4.4.9 networkx==3.3 pyrender==0.1.45 "pyglet<2" python-fcl==0.7.0.7 rtree==1.3.0 \
        pytest==8.3.3 requests==2.32.3 \
    && pip install --no-cache-dir --no-deps PyOpenGL==3.1.7

WORKDIR /app
COPY . /app
RUN python docker/fetch_lfs.py \
        data/grippers/wsg_50 data/grippers_config/wsg_50 data/objects/3D_Dollhouse_Lamp \
    && pip install --no-cache-dir --no-deps -e . \
    && useradd --create-home demo \
    && chown -R demo:demo /app/data/grippers/wsg_50 /app/data/objects/3D_Dollhouse_Lamp

ENV PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
USER demo
CMD ["python", "docker/run_demo.py"]
