#!/usr/bin/env bash
# Builds the engine for a release: build-release.sh OUTPUT
#
# The program holds the engine twice: once for processors with AVX2, which
# came up around 2013, and once for all the others. `start.rs` picks one.
#
# The compiler does better if it knows which parts of the program run most.
# So each copy is built twice as well. The first version keeps count while
# it searches a few positions, and the second one is built with those counts
# (this is called profile-guided optimization). It all plays the same moves
# as a normal build, only faster.
set -euo pipefail
cd "$(dirname "$0")/.."

output=$1
# Git Bash on Windows needs `-W` for a path that other programs understand.
work=$(pwd -W 2>/dev/null || pwd)/target/release-parts
rm -rf "$work"
mkdir -p "$work"
tools=$(rustc --print target-libdir)/../bin
CARGO_PKG_VERSION=$(cargo pkgid | sed 's/.*[#@]//')
export CARGO_PKG_VERSION

# The same settings as in Cargo.toml.
build() {
    # shellcheck disable=SC2086
    rustc --edition 2024 -Copt-level=3 -Ccodegen-units=1 -Cpanic=abort ${RUSTFLAGS:-} "$@"
}
# library COPY KIND [flags for rustc]
library() {
    build --crate-type rlib --crate-name "$1" src/lib.rs -o "$work/$2/lib$1.rlib" "${@:3}"
}
# count COPY [flags for rustc]
count() {
    local part=$work/counting/lib$1.rlib exe=$work/counting/$1.exe
    library "$1" counting "${@:2}" --cfg counting "-Cprofile-generate=$work/counts"
    # A program with only this copy.
    build .github/start.rs -Clto=fat "-Cprofile-generate=$work/counts" -o "$exe" \
        --extern "newer=$part" --extern "older=$part"
    # With AVX-512, if this processor has it, and without.
    while read -r fen; do
        .github/search.sh "$exe" 100000 "$fen"
        HIDE_AVX512=1 .github/search.sh "$exe" 100000 "$fen"
    done < .github/positions.txt > /dev/null
}

newer=-Ctarget-cpu=x86-64-v3
mkdir "$work/counting" "$work/fast"
count newer "$newer"
count older
"$tools/llvm-profdata" merge -o "$work/counts.profdata" "$work"/counts/*.profraw

# The compiler warns that `processor::find` has changed since the counting.
# That's true, and does no harm.
library newer fast "$newer" "-Cprofile-use=$work/counts.profdata"
library older fast "-Cprofile-use=$work/counts.profdata"
build .github/start.rs -Clto=fat -Cstrip=symbols -o "$output" \
    --extern "newer=$work/fast/libnewer.rlib" --extern "older=$work/fast/libolder.rlib"
