FROM nvidia/cuda:12.5.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN echo 'alias c=clear' >> /etc/bash.bashrc

ARG USERNAME=ss3966
ARG USER_UID=1459679
ARG USER_GID=${USER_UID}

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake curl git gnupg ninja-build \
        pkg-config python3.10 python3.10-dev python3.10-venv \
        python3-pip sudo wget \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.10 /usr/local/bin/python \
 && ln -sf /usr/bin/python3.10 /usr/local/bin/python3

# Virtualenv outside any path that might be bind-mounted.
# This is the key fix: deps in /opt/venv are part of the image, not user home.
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:${PATH}
ENV VIRTUAL_ENV=/opt/venv

RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# --- Build-system deps (small, rarely changes) ---
RUN pip install --no-cache-dir \
        "scikit-build-core>=0.10" \
        "nanobind>=2.1"

# --- PyTorch: cu124 wheel for compatibility with driver 555.42.06 ---
# Default PyPI torch ships CUDA 12.6+ runtime which needs a newer driver.
RUN pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cu124 \
        "torch>=2.4"

# --- Other runtime deps from PyPI ---
RUN pip install --no-cache-dir \
        "numpy>=1.24" \
        "jax[cuda12]>=0.4.31"

# --- Test, benchmark, dev tooling ---
RUN pip install --no-cache-dir \
        "pytest>=8.0" "pytest-xdist>=3.5" "hypothesis>=6.100" \
        "pandas>=2.0" "matplotlib>=3.8" \
        "pre-commit>=3.7" "ruff>=0.5"

# Create user, then give it ownership of the venv so `pip install -e .`
# inside the container can write to it without sudo.
RUN groupadd --gid ${USER_GID} ${USERNAME} \
 && useradd --uid ${USER_UID} --gid ${USER_GID} -ms /bin/bash ${USERNAME} \
 && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers \
 && chown -R ${USER_UID}:${USER_GID} /opt/venv

USER ${USERNAME}
WORKDIR /home/${USERNAME}/SuperKernels

CMD pip install -e . --no-deps --force-reinstall && exec /bin/bash
