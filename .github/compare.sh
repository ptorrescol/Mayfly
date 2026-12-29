#!/usr/bin/env bash
# Checks that every engine searches exactly like the first one, and shows
# how much faster it is: compare.sh ENGINE...
set -euo pipefail
cd "$(dirname "$0")/.."

declare -A time
for engine in "$@"; do time[$engine]=0; done
for round in 1 2 3 4 5; do
    while read -r fen; do
        expected=
        for engine in "$@"; do
            found=$(.github/search.sh "$engine" 500000 "$fen" | tr -d '\r')
            last=$(grep -o ' time [0-9]*' <<< "$found" | tail -1)
            time[$engine]=$((time[$engine] + ${last/ time /}))
            moves=$(sed -E 's/ (nps|time) [0-9]+//g' <<< "$found")
            expected=${expected:-$moves}
            if [ "$moves" != "$expected" ]; then
                echo "$engine searches differently: $fen"
                exit 1
            fi
        done
    done < .github/positions.txt
done
for engine in "$@"; do
    echo "$engine: $((100 * time[$1] / time[$engine]))% of the normal speed, same moves"
done
