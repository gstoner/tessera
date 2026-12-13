#!/usr/bin/env bash
# Build the patched librocdxg for ROCm 10.2 under WSL2 and assemble a ROCm root
# that uses it, without root access. Root cause and evidence:
# docs/audit/backend/rocm/ROCM_10_2_WSL2_ROOT_CAUSE.md (section 11).
#
# Stock ROCm 10.2 librocdxg (1.1.0, built in-tree from rocm-systems) breaks both
# fleet AMD boxes: on gfx1151 the merged AQL->PM4 fence wait compares against
# the wrong counter (TheRock #10097), and on a host with an iGPU it maps host
# memory only on the iGPU so every dGPU kernel faults. The fixes are on
# rocm-systems develop but not in 10.2; patches/ holds them backported onto
# therock-10.2, plus a port of develop's fence wait and stall re-arm.
#
# Do NOT build develop's librocdxg for the 10.2 runtime: HsaNodeProperties grew
# three fields on develop, so a 10.2 caller's buffer is overrun on every
# hsaKmtGetNodeProperties call.
#
# Usage: scripts/rocdxg/build_librocdxg_wsl.sh [WORK_DIR]
#   WORK_DIR          default ~/rocdxg-up
#   ROCM_STOCK        stock 10.2 root, default /opt/rocm/core-10.2
#   WIN_SDK_INCLUDE   Windows SDK Include/<ver> dir; default: newest under
#                     /mnt/c/Program Files (x86)/Windows Kits/10/Include
# Result: $WORK_DIR/root102fix, a symlink copy of $ROCM_STOCK whose
# lib/librocdxg.so.1.1.0 and bin/rocprofv3 are real files. Point ROCM_PATH at it.
set -euo pipefail

WORK=${1:-$HOME/rocdxg-up}
mkdir -p "$WORK"
WORK=$(cd "$WORK" && pwd -P)   # absolute: the script changes directory below
ROCM_STOCK=${ROCM_STOCK:-/opt/rocm/core-10.2}
TAG=therock-10.2
TAG_COMMIT=43fa692e568e65a1fb84f2d1c74415b042839f10   # the commit the annotated tag names
WKMI_MD5=53126f6263d5ca1381b84e8a637e6a1e   # shared/.../wkmi/lnx/lib/libwkmi.a.dvc at $TAG
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PATCHES=$HERE/patches

die() { echo "build_librocdxg_wsl: $*" >&2; exit 1; }

[ -d "$ROCM_STOCK/lib" ] || die "stock ROCm root not found: $ROCM_STOCK"
[ -f "$ROCM_STOCK/lib/librocdxg.so.1.1.0" ] || die "$ROCM_STOCK has no librocdxg.so.1.1.0 (not a 10.1/10.2 WSL install?)"
for tool in git cmake ninja curl md5sum c++; do
  command -v "$tool" >/dev/null || die "missing tool: $tool"
done
ls "$PATCHES"/*.patch >/dev/null 2>&1 || die "no patches in $PATCHES"

if [ -z "${WIN_SDK_INCLUDE:-}" ]; then
  kits="/mnt/c/Program Files (x86)/Windows Kits/10/Include"
  [ -d "$kits" ] || die "no Windows SDK at '$kits'; install it on the Windows host or set WIN_SDK_INCLUDE"
  WIN_SDK_INCLUDE="$kits/$(ls "$kits" | sort -V | tail -1)"
fi
[ -f "$WIN_SDK_INCLUDE/shared/d3dkmthk.h" ] || die "d3dkmthk.h not found under $WIN_SDK_INCLUDE/shared"

cd "$WORK"
echo "== work dir $WORK, SDK $WIN_SDK_INCLUDE, stock root $ROCM_STOCK"

# Windows SDK headers: copy locally (the /mnt/c path has spaces and is slow).
# The copy must be writable, or a rerun cannot delete it.
if [ -d winsdk ]; then chmod -R u+w winsdk && rm -rf winsdk; fi
mkdir winsdk && cp -r --no-preserve=mode "$WIN_SDK_INCLUDE/shared" winsdk/

# Sources: rocm-systems at the release tag, sparse to what librocdxg needs.
if [ ! -d rocm-systems/.git ]; then
  git clone -q --filter=blob:none --no-checkout https://github.com/ROCm/rocm-systems.git
fi
cd rocm-systems
git fetch -q origin "refs/tags/$TAG:refs/tags/$TAG"
[ "$(git rev-parse "$TAG^{commit}")" = "$TAG_COMMIT" ] || die "$TAG no longer points at $TAG_COMMIT"
git sparse-checkout set projects/rocr-runtime shared/amdgpu-windows-interop
git -c advice.detachedHead=false checkout -q -B tessera-rocdxg-10.2 "$TAG"
git -c user.name=tessera-rocdxg -c user.email=rocdxg@localhost am -q "$PATCHES"/*.patch \
  || { git am --abort || true; die "patches do not apply to $TAG"; }

# libwkmi.a is DVC-tracked; AMD's bucket serves it anonymously by md5.
wkmi=shared/amdgpu-windows-interop/wkmi/lnx/lib/libwkmi.a
curl -fsS -o "$wkmi" "https://therock-dvc.s3.amazonaws.com/rocm-systems/files/md5/${WKMI_MD5:0:2}/${WKMI_MD5:2}"
[ "$(md5sum "$wkmi" | cut -d' ' -f1)" = "$WKMI_MD5" ] || die "libwkmi.a md5 mismatch"
cd ..

rm -rf build-rocdxg
cmake -S rocm-systems/projects/rocr-runtime/libhsakmt -B build-rocdxg -G Ninja \
  -DWIN_SDK="$WORK/winsdk/shared" -DCMAKE_BUILD_TYPE=Release >cmake-rocdxg.log 2>&1 \
  || { tail -30 cmake-rocdxg.log; die "configure failed"; }
ninja -C build-rocdxg rocdxg >ninja-rocdxg.log 2>&1 \
  || { grep -m20 -E "error" ninja-rocdxg.log; die "build failed"; }
lib=build-rocdxg/librocdxg.so.1.1.0
[ -f "$lib" ] || die "build produced no $lib"

# The exported interface must match the library it replaces.
if ! diff <(nm -D --defined-only "$ROCM_STOCK/lib/librocdxg.so.1.1.0" | awk '{print $3}' | sort) \
          <(nm -D --defined-only "$lib" | awk '{print $3}' | sort) >/dev/null; then
  die "exported symbols differ from $ROCM_STOCK/lib/librocdxg.so.1.1.0"
fi

# ROCm root: symlinks to the stock install, with two real files.
#  - lib/librocdxg.so.1.1.0: ROCr dlopens <dir of libhsa>/librocdxg.so, so the
#    replacement must sit beside the (symlinked) libhsa-runtime64.
#  - bin/rocprofv3: the script resolves its ROCm dir from its own real path, and
#    librocprofiler-sdk dlopens librocdxg from there; a symlink would make the
#    profiled process load the STOCK librocdxg.
root=$WORK/root102fix
if [ -e "$root" ]; then
  [ -f "$root/.tessera-rocdxg-root" ] || die "$root exists and was not made by this script; move it away"
  mv "$root" "$root.old.$$"
fi
mkdir -p "$root/lib" "$root/bin"
# Hidden entries too: .info/version is the release marker that evidence
# recorders read from the selected toolkit.
for entry in "$ROCM_STOCK"/* "$ROCM_STOCK"/.[!.]*; do
  [ -e "$entry" ] || continue
  name=$(basename "$entry")
  case "$name" in lib|bin) ;; *) ln -s "$entry" "$root/$name" ;; esac
done
[ -f "$root/.info/version" ] || die "$root has no .info/version release marker"
for entry in "$ROCM_STOCK"/lib/* "$ROCM_STOCK"/lib/.[!.]*; do
  [ -e "$entry" ] || continue
  ln -s "$entry" "$root/lib/"
done
for entry in "$ROCM_STOCK"/bin/*; do ln -s "$entry" "$root/bin/"; done
rm "$root"/lib/librocdxg.so*
cp "$lib" "$root/lib/librocdxg.so.1.1.0"
ln -s librocdxg.so.1.1.0 "$root/lib/librocdxg.so.1"
ln -s librocdxg.so.1 "$root/lib/librocdxg.so"
rm "$root/bin/rocprofv3"
cp "$ROCM_STOCK/bin/rocprofv3" "$root/bin/rocprofv3"
{
  echo "stock=$ROCM_STOCK"
  echo "tag=$TAG $TAG_COMMIT"
  echo "patches=$(cd "$PATCHES" && ls *.patch | tr '\n' ' ')"
  echo "librocdxg_md5=$(md5sum "$root/lib/librocdxg.so.1.1.0" | cut -d' ' -f1)"
  echo "built=$(date -Is)"
} > "$root/.tessera-rocdxg-root"
[ -e "$root.old.$$" ] && echo "previous root kept at $root.old.$$ (delete it when satisfied)"

# Check: a HIP process using the new root must load the new librocdxg.
ROCM_PATH=$root LD_LIBRARY_PATH=$root/lib:$root/lib/llvm/lib python3 - "$root" <<'PY'
import ctypes, sys
root = sys.argv[1]
hip = ctypes.CDLL("libamdhip64.so")
rc = hip.hipInit(0)
count = ctypes.c_int()
hip.hipGetDeviceCount(ctypes.byref(count))
loaded = sorted({line.split()[-1] for line in open("/proc/self/maps") if "librocdxg" in line})
print("hipInit", rc, "devices", count.value, "librocdxg", loaded)
if rc != 0 or not loaded or not all(path.startswith(root) for path in loaded):
    sys.exit("build_librocdxg_wsl: HIP did not come up on the new librocdxg")
PY
echo "== done: export ROCM_PATH=$root (see $root/.tessera-rocdxg-root)"
