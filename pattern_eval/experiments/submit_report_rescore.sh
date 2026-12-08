#!/bin/bash
#SBATCH --job-name=rep_rescore
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/report_2026_12/slurm_rescore_%j.log
#
# Mentor status report (2026-12-08): per-piece discovery scores for MoEmb
# frozen vs CL (default/timewin/allvoices) on URPattern-26, from the saved
# discovery_patterns.json files. No model is loaded.
set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export PYTHONUNBUFFERED=1
cd /gpfs/fs2/scratch/jhenson3/local_eval_bundle/code
R=results/discovery
python report_rescore.py --out results/report_rescore/urp_moemb.json --methods \
  moemb_frozen=$R/moemb/discovery_patterns.json moemb_cl=$R/moemb_cl/discovery_patterns.json \
  moemb_timewin=$R/moemb_timewin/discovery_patterns.json moemb_allvoices=$R/moemb_allvoices/discovery_patterns.json
echo ALL DONE
