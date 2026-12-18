#!/usr/bin/env bash
# Fair benchmark, headless. Results: logs/explore_<name>_<set><i>.csv, then:  python bench_plot.py p  (or c)
#   p: 6 cube positions near the middle    c: 4 cube positions in the corners of the poke area
# Usage: ./bench.sh [p|c] [strategy configs...]   default: all three configs on both sets (~35 min)
cd "$(dirname "$0")"
MIDDLE=("0.80 0.10" "0.75 0.05" "0.85 0.15" "0.77 0.14" "0.84 0.06" "0.79 0.08")
CORNERS=("0.72 0.02" "0.88 0.02" "0.72 0.18" "0.88 0.18")
SETS=${1:-"p c"}; shift
CONFIGS=("$@"); [ ${#CONFIGS[@]} -eq 0 ] && CONFIGS=("serpentine" "greedy --search nearest" "greedy")
for set in $SETS; do
  if [ "$set" = c ]; then POS=("${CORNERS[@]}"); else POS=("${MIDDLE[@]}"); fi
  for i in "${!POS[@]}"; do
    for cfg in "${CONFIGS[@]}"; do
      ../env_isaaclab/bin/python explore.py --strategy $cfg --visualizer none --cube_xy ${POS[$i]} --tag _$set$i 2>&1 \
        | grep -E "^\[DONE\]|Traceback|Error"
    done
  done
done
