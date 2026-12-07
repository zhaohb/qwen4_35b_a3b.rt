#!/bin/sh
# Copy the Linux packages to dist/ with names without spaces, next to install-linux.sh.
set -eu
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
bundle="${repo}/app/desktop/src-tauri/target/release/bundle"
mkdir -p "${repo}/dist"
for f in "${bundle}"/appimage/*.AppImage "${bundle}"/deb/*.deb; do
  [ -f "$f" ] || continue
  name=$(basename "$f" | sed 's/ /-/g')
  cp -f "$f" "${repo}/dist/${name}"
  echo "dist/${name}"
done
chmod 755 "${repo}"/dist/*.AppImage 2>/dev/null || true
cp -f "${repo}/tools/linux/install-linux.sh" "${repo}/dist/install-linux.sh"
chmod 755 "${repo}/dist/install-linux.sh"
echo "dist/install-linux.sh"
