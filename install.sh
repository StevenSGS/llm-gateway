#!/bin/sh
# Install llm-gateway into a prefix. The program is a Python package, so both
# the launcher and the package directory are copied: a symlink would break the
# moment the clone moves.
set -eu

PROGRAM=llm-gateway
SRC_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
PREFIX="${PREFIX:-$HOME/.local}"

usage() {
  cat <<EOF
usage: ./install.sh [--prefix DIR] [--uninstall]

  --prefix DIR   install under DIR (default: $PREFIX)
                 launcher goes to DIR/bin/$PROGRAM, package to DIR/lib/$PROGRAM
  --uninstall    remove only what this installer created
  -h, --help     this message
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --prefix)
      [ $# -ge 2 ] || { echo "--prefix needs a directory" >&2; exit 2; }
      PREFIX=$2
      shift 2
      ;;
    --uninstall)
      rm -f "$PREFIX/bin/$PROGRAM"
      rm -rf "${PREFIX:?}/lib/$PROGRAM"
      printf 'removed %s and %s\n' "$PREFIX/bin/$PROGRAM" "$PREFIX/lib/$PROGRAM"
      exit 0
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

[ -f "$SRC_DIR/bin/$PROGRAM" ] || {
  echo "install.sh: cannot find bin/$PROGRAM next to this script" >&2
  exit 1
}

command -v python3 >/dev/null 2>&1 || {
  echo "install.sh: python3 is required" >&2
  exit 1
}

python3 - <<'PY' || { echo "install.sh: python3 must be 3.11 or newer" >&2; exit 1; }
import sys
raise SystemExit(0 if sys.version_info >= (3, 11) else 1)
PY

mkdir -p "$PREFIX/bin" "$PREFIX/lib"
install -m 755 "$SRC_DIR/bin/$PROGRAM" "$PREFIX/bin/$PROGRAM"

rm -rf "${PREFIX:?}/lib/$PROGRAM"
mkdir -p "$PREFIX/lib/$PROGRAM"
cp -R "$SRC_DIR/llmgw" "$PREFIX/lib/$PROGRAM/llmgw"
find "$PREFIX/lib/$PROGRAM" -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true

printf 'installed %s\n' "$PREFIX/bin/$PROGRAM"

case ":$PATH:" in
  *":$PREFIX/bin:"*) ;;
  *) printf 'note: %s is not on your PATH\n' "$PREFIX/bin" ;;
esac
