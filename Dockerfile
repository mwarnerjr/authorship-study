# CI test-runner image only -- not a training/eval environment. Real
# training stays local against the ROCm-specific venv (see
# src/authorship/train/device.py); this image exists to run the
# self-contained pytest suite reproducibly on every push. CPU-only torch
# is fine here: get_device() already falls back to CPU cleanly, and the
# suite uses tiny synthetic fixtures with no GPU or network dependency.
FROM python:3.10-slim

WORKDIR /app

# CPU-only wheel from the default PyPI index -- pinned to the same
# minor version validated locally (torch==2.3.1+rocm5.7), just the CPU
# build. No special --index-url needed; that's only required for
# ROCm/CUDA-specific wheels.
RUN pip install --no-cache-dir torch==2.3.1

COPY pyproject.toml ./
COPY src/ src/

# dev: pytest. monitor: matplotlib (tests/test_monitor.py). baseline:
# scikit-learn (baseline/Delta/CV-dispatch tests). All three are needed
# for the full suite to pass.
RUN pip install --no-cache-dir -e ".[dev,monitor,baseline]"

COPY tests/ tests/

CMD ["pytest", "tests/", "-q"]
