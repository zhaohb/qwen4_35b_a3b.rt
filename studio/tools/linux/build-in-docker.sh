#!/bin/sh
# Build the Linux packages of Q4RT Studio (AppImage + .deb) inside a container, so the build machine needs no Tauri system packages.
#
#   tools/linux/build-in-docker.sh [cache dir]        (default cache: ~/.cache/q4rt-studio-build)
#
# The image (tools/linux/Dockerfile, Ubuntu 24.04 + webkit2gtk-4.1/libsoup3/librsvg/appindicator dev packages) is built once.
# Rust (rustup) and Node live in the cache dir, not in the image. The repo is mounted read-write; the build runs as the calling user.
# Proxy: http_proxy / https_proxy / no_proxy are passed through to the image build and the container.
# Parallelism: CARGO_BUILD_JOBS (default 4).
# Output: app/desktop/src-tauri/target/release/bundle/{appimage,deb}/ and dist/ (renamed copies + install-linux.sh).
set -eu
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
cache="${1:-${HOME}/.cache/q4rt-studio-build}"
image="${Q4RT_BUILD_IMAGE:-q4rt-tauri-build:24.04}"
mkdir -p "${cache}/home"

if ! docker image inspect "${image}" >/dev/null 2>&1; then
  docker build --build-arg http_proxy="${http_proxy:-}" --build-arg https_proxy="${https_proxy:-}" -t "${image}" "${repo}/tools/linux"
fi

docker run --rm --user "$(id -u):$(id -g)" \
  -e HOME=/cache/home -e http_proxy="${http_proxy:-}" -e https_proxy="${https_proxy:-}" -e no_proxy="${no_proxy:-}" \
  -e HTTP_PROXY="${http_proxy:-}" -e HTTPS_PROXY="${https_proxy:-}" -e NO_PROXY="${no_proxy:-}" \
  -e CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}" -e APPIMAGE_EXTRACT_AND_RUN=1 -e NO_STRIP="${NO_STRIP:-}" \
  -v "${repo}:/src" -v "${cache}:/cache" -w /src "${image}" sh -euc '
    NODE_VERSION=v26.14.0
    NODE_DIR=/cache/node-$NODE_VERSION-linux-x64
    if [ ! -x "$NODE_DIR/bin/node" ]; then
      mkdir -p /cache/home/tools/dl_node
      f=/cache/home/tools/dl_node/node-$NODE_VERSION-linux-x64.tar.xz
      [ -f "$f" ] || curl -fsSL -o "$f" https://nodejs.org/dist/$NODE_VERSION/node-$NODE_VERSION-linux-x64.tar.xz
      echo "9d71dc178e15eb59247e7acfc863b1ad501d0c8feffbec81ff775d43cfb0e8f1  $f" | sha256sum -c -
      tar -xJf "$f" -C /cache
    fi
    if [ ! -x /cache/home/.cargo/bin/cargo ]; then
      curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable --no-modify-path
    fi
    export PATH="$NODE_DIR/bin:/cache/home/.cargo/bin:$PATH"
    node --version; cargo --version
    (cd app/host && npm ci --no-audit --no-fund)
    (cd app/desktop && npm ci --no-audit --no-fund)
    node app/desktop/scripts/stage-harness.mjs
    (cd app/desktop && npm run build)
    sh tools/linux/collect-dist.sh
  '
