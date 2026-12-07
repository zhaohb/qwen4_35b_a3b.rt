#!/bin/sh
# Q4RT Studio - Linux one-click install (per user, no sudo).
#
#   ./install-linux.sh [path/to/Q4RT-Studio_x.y.z_amd64.AppImage]     install (or update) and start the app
#   ./install-linux.sh --uninstall                                     remove the app (your chats in ~/.local/share/Q4RTStudio stay)
#
# Without an argument the AppImage next to this script is used. What it does:
#   - copies the AppImage to ~/.local/bin/q4rt-studio.AppImage (chmod +x) and checks that it can be mounted;
#   - if it cannot (no /dev/fuse or no fusermount, e.g. in a container or a minimal install), it unpacks the AppImage to
#     ~/.local/share/q4rt-studio/app instead (and drops the AppImage copy), so the app starts without FUSE;
#   - writes ~/.local/bin/q4rt-studio (launcher), ~/.local/share/applications/q4rt-studio.desktop and the icon, so
#     "Q4RT Studio" is in the app grid / menu;
#   - starts the app.
set -eu

APP_ID=q4rt-studio
BIN_DIR="${HOME}/.local/bin"
DATA_HOME="${XDG_DATA_HOME:-${HOME}/.local/share}"
SHARE_DIR="${DATA_HOME}/${APP_ID}"
DESKTOP_FILE="${DATA_HOME}/applications/${APP_ID}.desktop"
ICON_DIR="${DATA_HOME}/icons/hicolor"
IMAGE="${BIN_DIR}/${APP_ID}.AppImage"
LAUNCHER="${BIN_DIR}/${APP_ID}"

say() { printf '%s\n' "$*"; }
fail() { printf 'install-linux: %s\n' "$*" >&2; command -v notify-send >/dev/null 2>&1 && notify-send "Q4RT Studio" "$*" || true; exit 1; }

if [ "${1:-}" = "--uninstall" ]; then
  rm -f "${IMAGE}" "${LAUNCHER}" "${DESKTOP_FILE}"
  rm -rf "${SHARE_DIR}"
  find "${ICON_DIR}" -name "${APP_ID}.png" -delete 2>/dev/null || true
  command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "${DATA_HOME}/applications" >/dev/null 2>&1 || true
  say "Q4RT Studio removed. Your data is still in ${DATA_HOME}/Q4RTStudio."
  exit 0
fi

[ "$(uname -m)" = "x86_64" ] || fail "this build is for x86_64 Linux only (this computer: $(uname -m))."

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
src="${1:-}"
if [ -z "${src}" ]; then
  for f in "${here}"/Q4RT*Studio*.AppImage "${here}"/q4rt-studio*.AppImage; do
    [ -f "$f" ] && src="$f" && break
  done
fi
[ -n "${src}" ] && [ -f "${src}" ] || fail "no Q4RT Studio AppImage found next to this script (pass its path as the first argument)."

mkdir -p "${BIN_DIR}" "${SHARE_DIR}" "${DATA_HOME}/applications"
say "Installing ${src} -> ${IMAGE}"
tmp="${IMAGE}.part.$$"
cp -f "${src}" "${tmp}"
chmod 755 "${tmp}"
mv -f "${tmp}" "${IMAGE}"

# Can this system mount the AppImage (FUSE)? Try it: `--appimage-mount` prints the mount point and stays until it is stopped.
can_mount() {
  [ -e /dev/fuse ] || return 1
  out="${SHARE_DIR}/mount-test.$$"
  "${IMAGE}" --appimage-mount > "${out}" 2>/dev/null &
  pid=$!
  ok=1; i=0
  while [ $i -lt 50 ]; do
    if grep -q '^/' "${out}" 2>/dev/null; then ok=0; break; fi
    kill -0 "${pid}" 2>/dev/null || break
    sleep 0.1; i=$((i + 1))
  done
  kill "${pid}" 2>/dev/null || true; wait "${pid}" 2>/dev/null || true
  rm -f "${out}"
  return ${ok}
}

# Unpack: always for the icon; the whole app when the AppImage cannot be mounted (no FUSE / no libfuse.so.2), or Q4RT_EXTRACT=1.
work="${SHARE_DIR}/unpack.$$"
rm -rf "${work}"; mkdir -p "${work}"
run_mode=appimage
if [ "${Q4RT_EXTRACT:-auto}" = "1" ] || { [ "${Q4RT_EXTRACT:-auto}" = "auto" ] && ! can_mount; }; then
  say "This system cannot mount AppImages (FUSE): unpacking the app to ${SHARE_DIR}/app instead (no FUSE needed)."
  (cd "${work}" && "${IMAGE}" --appimage-extract >/dev/null) || fail "could not unpack ${IMAGE}"
  rm -rf "${SHARE_DIR}/app"
  mv "${work}/squashfs-root" "${SHARE_DIR}/app"
  run_mode=extracted
  rm -f "${IMAGE}"   # the unpacked copy is what runs; no second 170 MB copy
  icon_root="${SHARE_DIR}/app"
else
  (cd "${work}" && "${IMAGE}" --appimage-extract 'usr/share/icons/*' >/dev/null 2>&1; "${IMAGE}" --appimage-extract '*.png' >/dev/null 2>&1) || true
  icon_root="${work}/squashfs-root"
fi

# Icon: the largest PNG the bundle carries.
installed_icon=0
for size in 512x512 256x256 256x256@2 128x128 64x64 32x32; do
  f=$(ls "${icon_root}"/usr/share/icons/hicolor/"${size}"/apps/*.png 2>/dev/null | head -n 1 || true)
  if [ -n "${f}" ]; then
    d="${ICON_DIR}/$(echo "${size}" | sed 's/@2//')/apps"
    mkdir -p "${d}"; cp -f "${f}" "${d}/${APP_ID}.png"; installed_icon=1
  fi
done
if [ "${installed_icon}" = 0 ] && [ -f "${icon_root}/.DirIcon" ]; then
  mkdir -p "${ICON_DIR}/128x128/apps"; cp -fL "${icon_root}/.DirIcon" "${ICON_DIR}/128x128/apps/${APP_ID}.png"
fi
rm -rf "${work}"

# Launcher: the AppImage, or the unpacked AppRun.
if [ "${run_mode}" = extracted ]; then
  target="${SHARE_DIR}/app/AppRun"
  cat > "${LAUNCHER}" <<EOF
#!/bin/sh
# Q4RT Studio launcher (unpacked AppImage, no FUSE needed). Written by install-linux.sh.
exec "${target}" "\$@"
EOF
else
  cat > "${LAUNCHER}" <<EOF
#!/bin/sh
# Q4RT Studio launcher. Written by install-linux.sh.
exec "${IMAGE}" "\$@"
EOF
fi
chmod 755 "${LAUNCHER}"

cat > "${DESKTOP_FILE}" <<EOF
[Desktop Entry]
Type=Application
Name=Q4RT Studio
GenericName=AI chat and agent
Comment=Chat and agent app for the q4rt inference server
Exec="${LAUNCHER}" %U
Icon=${APP_ID}
Terminal=false
Categories=Development;
StartupWMClass=q4rt-studio
EOF
chmod 644 "${DESKTOP_FILE}"
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "${DATA_HOME}/applications" >/dev/null 2>&1 || true
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -q -t "${ICON_DIR}" >/dev/null 2>&1 || true

say "Installed. Start it from the app grid (\"Q4RT Studio\") or with: ${LAUNCHER}"
[ "${Q4RT_NO_LAUNCH:-0}" = 1 ] && exit 0
say "Starting Q4RT Studio..."
if command -v setsid >/dev/null 2>&1; then setsid "${LAUNCHER}" >/dev/null 2>&1 < /dev/null &
else nohup "${LAUNCHER}" >/dev/null 2>&1 < /dev/null & fi
exit 0
