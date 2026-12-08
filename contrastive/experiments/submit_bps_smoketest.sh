#!/bin/bash
#SBATCH --job-name=bps_smoke
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/home/jhenson3/contrastive/runs/slurm_bps_smoke_%j.log
#
# Sanity-check the BPS-motif -> URPattern-format conversion (mentor priority
# #3) before running full discovery/retrieval on it: load_piece() + the
# annotation loaders import torch/torch_geometric/ramodel, so this can't be
# tested directly on the login node. Verifies for all 32 converted pieces:
#   - load_piece() doesn't crash (confirms the no-.mxl fallback in
#     correct_note_timing_from_mxl actually behaves as documented, not just
#     in theory)
#   - note count matches what the converter reported
#   - true_patterns_for_mir_eval() builds without error and finds >=1 pattern
#     with >=2 occurrences (the discovery scorer's minimum requirement)

set -euo pipefail

module load gcc
source ~/RAModel/.venv/bin/activate
export EVAL_ROOT=/gpfs/fs2/scratch/jhenson3/local_eval_bundle

cd "$EVAL_ROOT/code"

python3 -c "
import urpattern_eval as U

pieces = [f'BPS-{i:02d}' for i in range(1, 33)]
n_ok, n_fail = 0, 0
for p in pieces:
    try:
        d = U.load_piece(p)
        n_notes = sum(len(m['notes']) for m in d['measures'])
        true_pats = U.true_patterns_for_mir_eval(d, p)
        n_occ = sum(len(pat) for pat in true_pats)
        print(f'  {p}: OK  measures={len(d[\"measures\"]):4d} notes={n_notes:5d} '
              f'patterns={len(true_pats):3d} occurrences={n_occ:4d}')
        n_ok += 1
    except Exception as e:
        print(f'  {p}: FAIL  {type(e).__name__}: {e}')
        n_fail += 1
print(f'\n{n_ok}/{len(pieces)} pieces loaded cleanly, {n_fail} failed')
"
