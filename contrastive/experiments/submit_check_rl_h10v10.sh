#!/bin/bash
#SBATCH --job-name=check_rl
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_check_rl_h10v10_%j.log
#
# 2026-11-12: sanity-check that the mentor's new RL_h10v10 checkpoint (REINFORCE
# edge selection, h10v10 -- see config.yaml: edge_mode=reinforce, scorer_arch=
# role_pair, k_top_horizontal=10, k_top_vertical=10, horizontal_window_measures=1,
# vertical_window=12) loads cleanly against the just-pulled ismir2026 branch
# (needed scorer_arch/reinforce.py, which landed mid-session via two more
# pulls -- first attempt failed with "unexpected keyword argument
# 'scorer_arch'" before that commit existed locally).

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

python3 -c "
import torch
from urpattern_eval import load_model, load_piece
import encoding_context_compare as ECC

ckpt = '$EVAL_ROOT/checkpoints/RL_h10v10/epoch67-step695000-val_loss2.1732.ckpt'
cfg = '$EVAL_ROOT/checkpoints/RL_h10v10/config.yaml'
m = load_model(ckpt, cfg)
print('model loaded OK, params:', sum(p.numel() for p in m.parameters()))

# minimal forward-pass sanity check on one real piece (not a full discovery run)
piece = load_piece(ECC.QUALIFYING_26[0])
w = ECC.make_win(piece, n_notes=5)
print('made', len(w), 'windows for', ECC.QUALIFYING_26[0])
embs = ECC.embed(m, None, piece, w[:3], 'per_window')
for e in embs:
    print('  window emb shape:', None if e is None else e.shape)
print('FORWARD PASS OK')
"

echo "ALL DONE"
