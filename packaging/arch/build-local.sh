#!/usr/bin/env bash
# Build both Arch packages from the current commit of this checkout (not from the release tag).
#   packaging/arch/build-local.sh            -> packaging/arch/out/*.pkg.tar.* + SHA256SUMS
# The committed PKGBUILD is used unchanged except for its source line, which is pinned to HEAD.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(git -C "$here" rev-parse --show-toplevel)"
commit="$(git -C "$repo" rev-parse HEAD)"
if [ -n "$(git -C "$repo" status --porcelain --untracked-files=no)" ]; then
  echo "build-local: uncommitted changes are NOT in the package (building $commit)" >&2
fi
work="$here/.build"
rm -rf "$work"
mkdir -p "$work" "$here/out"
rm -f "$here"/out/*.pkg.tar.* "$here/out/SHA256SUMS"
sed "s|^source=.*|source=(\"omarchy-pilot::git+file://$repo#commit=$commit\")|" "$here/PKGBUILD" > "$work/PKGBUILD"
cp "$here/omarchy-pilot-node.install" "$work/"
(cd "$work" && PKGDEST="$here/out" BUILDDIR="$work/build" SRCDEST="$work/src" makepkg -f --noconfirm "$@")
(cd "$here/out" && sha256sum -- *.pkg.tar.* > SHA256SUMS && cat SHA256SUMS)
