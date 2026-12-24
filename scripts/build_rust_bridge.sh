#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR/rust"

export PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1
cargo build --release -p atc-py

TARGET_DIR="$ROOT_DIR/rust/target/release"
DST="$ROOT_DIR/src/_atc_rust.so"
TMP_DST="$ROOT_DIR/src/_atc_rust.so.tmp.$$"
if [[ -f "$TARGET_DIR/lib_atc_rust.dylib" ]]; then
  cp "$TARGET_DIR/lib_atc_rust.dylib" "$TMP_DST"
  mv -f "$TMP_DST" "$DST"
elif [[ -f "$TARGET_DIR/lib_atc_rust.so" ]]; then
  cp "$TARGET_DIR/lib_atc_rust.so" "$TMP_DST"
  mv -f "$TMP_DST" "$DST"
else
  echo "ERROR: built PyO3 library not found in $TARGET_DIR" >&2
  exit 1
fi

echo "Installed Rust bridge at $ROOT_DIR/src/_atc_rust.so"
