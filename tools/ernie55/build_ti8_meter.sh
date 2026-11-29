#!/bin/bash
# Build tools/ernie55/ti8_meter.cpp -- the offline host meter for the tiered-int8 all-reduce wire's
# outlier classifier (packet TI8-CREST). Header-only: it needs just libr4d/r4d_ar_ti8_codec.h, no
# HIP, no core archive. usage: build_ti8_meter.sh OUT_BINARY
set -euo pipefail
OUT=${1:?usage: build_ti8_meter.sh OUT_BINARY}
SRC=$(cd "$(dirname "$0")/../.." && pwd)
c++ -std=c++17 -O2 -ffp-contract=off -I"$SRC/libr4d" -o "$OUT" "$SRC/tools/ernie55/ti8_meter.cpp"
echo "build_ti8_meter: built $OUT (run it with an optional rows/site argument, default 64)"
