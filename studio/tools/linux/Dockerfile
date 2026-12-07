# Build image for the Q4RT Studio Linux packages (Tauri 2: AppImage + deb). Ubuntu 24.04 = glibc 2.39 baseline.
FROM ubuntu:24.04
ARG http_proxy
ARG https_proxy
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential curl wget file ca-certificates git xz-utils pkg-config patchelf \
      libwebkit2gtk-4.1-dev libxdo-dev libssl-dev libayatana-appindicator3-dev librsvg2-dev libsoup-3.0-dev \
      xdg-utils desktop-file-utils squashfs-tools \
      xvfb xauth x11-utils x11-apps xdotool imagemagick fonts-noto-cjk dbus-x11 \
    && rm -rf /var/lib/apt/lists/*
