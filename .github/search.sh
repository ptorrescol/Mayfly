#!/usr/bin/env bash
# Lets an engine search one position: search.sh ENGINE NODES FEN
printf '%s\n' "setoption name OwnBook value false" "position fen $3" "go nodes $2" | "$1"
