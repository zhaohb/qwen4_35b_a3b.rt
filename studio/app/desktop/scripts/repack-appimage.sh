#!/bin/sh
# Put the bundled Node runtime and Harness back to the bytes they were staged with, inside a finished AppImage (in place).
#
#   app/desktop/scripts/repack-appimage.sh <file.AppImage> [<src-tauri/resources>]
#
# Why (the same problem Strata's app/desktop/scripts/repack-appimage.sh solves; written new): Tauri hands the AppDir to linuxdeploy, which
# treats every ELF file under usr/lib as a library to fix up and rewrites its RPATH: the bundled `node`, the Harness's native modules and its
# static-PIE ripgrep (`rg`), which no longer starts after that (its .dynamic section is moved). This script unpacks the AppImage, copies
# resources/node and resources/harness over the AppDir byte for byte, packs it again with the same runtime and compression, and checks
# that the bundled node and rg run.
set -eu
IN=$(realpath "${1:?usage: repack-appimage.sh <file.AppImage> [resources dir]}")
RES=$(realpath "${2:-$(dirname "$0")/../src-tauri/resources}")
command -v unsquashfs >/dev/null && command -v mksquashfs >/dev/null || { echo "repack-appimage: unsquashfs/mksquashfs missing (squashfs-tools)" >&2; exit 1; }

# The squashfs starts where the runtime ELF ends: section headers offset + count * size (ELF64 little endian).
elf_end() {
  shoff=$(od -An -t u8 -j 40 -N 8 "$1" | tr -d ' ')
  shentsize=$(od -An -t u2 -j 58 -N 2 "$1" | tr -d ' ')
  shnum=$(od -An -t u2 -j 60 -N 2 "$1" | tr -d ' ')
  echo $((shoff + shentsize * shnum))
}
OFFSET=$(elf_end "$IN")
WORK=$(mktemp -d "${TMPDIR:-/tmp}/q4rt-repack.XXXXXX")
trap 'rm -rf "$WORK"' EXIT INT TERM

COMP=$(unsquashfs -s -o "$OFFSET" "$IN" | sed -n 's/^Compression \([a-z0-9]*\).*/\1/p' | head -n 1)
[ -n "$COMP" ] || { echo "repack-appimage: no squashfs found at offset $OFFSET of $IN" >&2; exit 1; }
unsquashfs -q -no-progress -o "$OFFSET" -d "$WORK/AppDir" "$IN" >/dev/null
LIB=$(find "$WORK/AppDir/usr/lib" -mindepth 1 -maxdepth 1 -type d -exec test -d '{}/harness' ';' -print | head -n 1)
[ -n "$LIB" ] || { echo "repack-appimage: no resource folder with harness/ under usr/lib" >&2; exit 1; }

changed=0
for part in node harness; do
  if ! diff -rq "$RES/$part" "$LIB/$part" >/dev/null 2>&1; then changed=$((changed + 1)); fi
  rm -rf "${LIB:?}/$part"
  cp -a "$RES/$part" "$LIB/$part"
done
echo "repack-appimage: restored node/ and harness/ ($changed folder(s) had been changed by the bundler)"

head -c "$OFFSET" "$IN" > "$WORK/runtime"
mksquashfs "$WORK/AppDir" "$WORK/fs.squashfs" -root-owned -noappend -comp "$COMP" -quiet >/dev/null
cat "$WORK/runtime" "$WORK/fs.squashfs" > "$WORK/out.AppImage"
chmod 755 "$WORK/out.AppImage"

# Checks on the repacked tree: the bundled node and rg start.
"$LIB/node/node" --version >/dev/null || { echo "repack-appimage: bundled node does not run" >&2; exit 1; }
rg=$(find "$LIB/harness" -path '*ripgrep-linux-x64/bin/rg' -type f | head -n 1)
if [ -n "$rg" ]; then "$rg" --version >/dev/null || { echo "repack-appimage: bundled rg does not run" >&2; exit 1; }; fi
mv -f "$WORK/out.AppImage" "$IN"
echo "repack-appimage: $IN ($(du -h "$IN" | cut -f1), $COMP)"
