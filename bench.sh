#!/usr/bin/env bash
# Fair benchmark, headless. Results: logs/explore_<name>_<set><i>.csv, then:  python bench_plot.py p  (or c)
#   p: 6 cube positions near the middle    c: 4 cube positions in the corners of the poke area
#   m: 5 multi-cube tables (2-3 cubes, 40 cm area, 60 pokes), e.g.  ./bench.sh m greedy rl
# Usage: ./bench.sh [p|c] [strategy configs...]   default: all three configs on both sets (~35 min)
cd "$(dirname "$0")"
MIDDLE=("0.80 0.10" "0.75 0.05" "0.85 0.15" "0.77 0.14" "0.84 0.06" "0.79 0.08")
CORNERS=("0.72 0.02" "0.88 0.02" "0.72 0.18" "0.88 0.18")
MULTI=("0.67 -0.08 0.92 -0.04 0.82 0.17" "0.70 0.15 0.90 0.18 0.80 -0.05" "0.66 0.05 0.80 0.05 0.94 0.05"
       "0.75 -0.09 0.90 0.10 0.68 0.19" "0.72 0.00 0.88 0.16")
SETS=${1:-"p c"}; shift
CONFIGS=("$@"); [ ${#CONFIGS[@]} -eq 0 ] && CONFIGS=("serpentine" "greedy --search nearest" "greedy")
for set in $SETS; do
  if [ "$set" = c ]; then POS=("${CORNERS[@]}"); elif [ "$set" = m ]; then POS=("${MULTI[@]}"); else POS=("${MIDDLE[@]}"); fi
  for i in "${!POS[@]}"; do
    if [ "$set" = m ]; then WHERE="--cubes ${POS[$i]} --budget 60"; else WHERE="--cube_xy ${POS[$i]}"; fi
    for cfg in "${CONFIGS[@]}"; do
      ../env_isaaclab/bin/python explore.py --strategy $cfg --visualizer none $WHERE --tag _$set$i 2>&1 \
        | grep -E "^\[DONE\]|Traceback|Error"
    done
  done
done
