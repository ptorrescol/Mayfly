#!/usr/bin/env bash
# Builds the engine for a release: build-release.sh OUTPUT [flags for rustc]
#
# The compiler does better if it knows which parts of the program run most.
# So the engine is built twice. The first version keeps count while it
# searches a few positions, and the second one is built with those counts
# (this is called profile-guided optimization). Both play the same moves
# as a normal build, only faster.
set -euo pipefail
cd "$(dirname "$0")/.."

output=$1
shift
export RUSTFLAGS="${RUSTFLAGS:-} $*"

# Git Bash on Windows needs `-W` for a path that other programs understand.
here=$(pwd -W 2>/dev/null || pwd)
counts=$here/target/counts
rm -rf "$counts"
exe=mayfly
[ -d /c/Windows ] && exe=mayfly.exe

plain_flags=$RUSTFLAGS
export RUSTFLAGS="$plain_flags -Cprofile-generate=$counts"
cargo build --release --target-dir target/counting
while read -r fen; do
    .github/search.sh "target/counting/release/$exe" 100000 "$fen"
done < .github/positions.txt > /dev/null

tools=$(rustc --print target-libdir)/../bin
"$tools/llvm-profdata" merge -o "$counts/all.profdata" "$counts"/*.profraw
export RUSTFLAGS="$plain_flags -Cprofile-use=$counts/all.profdata"
cargo build --release --target-dir target/fast
cp "target/fast/release/$exe" "$output"
