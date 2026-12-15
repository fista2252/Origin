#!/bin/sh
# 10 fresh zoos (new images, backbone, heads; held-out combos cycle over all 6 colour/shape transversals)
# Regression generator only, 3 seeds per zoo. Protocol frozen: same steps/arms as zoo 0.
for z in 1 2 3 4 5 6 7 8 9 10; do
  .venv/Scripts/python vision.py --zoo $z --head mlp --kinds reg --arms A2,B,C_shuf,C_rand,C_perm,D --seeds 3 --out results_rep/mlp_z$z > results_rep/mlp_z$z.out 2>&1
  .venv/Scripts/python vision.py --zoo $z --head linear --kinds reg --arms A2,B,C_perm --seeds 3 --out results_rep/lin_z$z > results_rep/lin_z$z.out 2>&1
done
echo replication done
