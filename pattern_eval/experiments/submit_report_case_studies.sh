#!/bin/bash
#SBATCH --job-name=rep_cases
#SBATCH --partition=standard
#SBATCH --account=nsfmlw2026
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/jhenson3/analysis_out/pattern_recognition/report_2026_12/slurm_cases_%j.log
#
# Mentor status report (2026-12-08): per-motif breakdown + ground-truth-vs-
# discovered maps for every piece. No model is loaded (reads annotations and
# saved discovery_patterns.json only). Run AFTER submit_report_native_discover.sh.
set -euo pipefail
module load gcc
source ~/RAModel/.venv/bin/activate
export PYTHONUNBUFFERED=1
cd /gpfs/fs2/scratch/jhenson3/local_eval_bundle/code
OUT=results/report_case_studies
R=results
BPS=$(python3 -c "print(' '.join(f'BPS-{i:02d}' for i in range(1,33)))")
URP_M=("raw=$R/discovery/rl_h10v10/discovery_patterns.json"
       "wpch=$R/discovery/rl_h10v10_weighted_padcrop_hier/discovery_patterns.json")
BPS_M=("raw=$R/discovery_bps/rl_h10v10/discovery_patterns.json"
       "wpch=$R/discovery_bps/rl_h10v10_weighted_padcrop_hier/discovery_patterns.json")
[ -f $R/discovery_native/rl_h10v10/discovery_patterns.json ] && URP_M+=("raw_native=$R/discovery_native/rl_h10v10/discovery_patterns.json")
[ -f $R/discovery_bps_native/rl_h10v10/discovery_patterns.json ] && BPS_M+=("raw_native=$R/discovery_bps_native/rl_h10v10/discovery_patterns.json")
python report_case_studies.py --out $OUT/urp.json --methods "${URP_M[@]}"
python report_case_studies.py --out $OUT/bps.json --pieces $BPS --methods "${BPS_M[@]}"
python render_pattern_maps.py discovery --out-dir maps/report_urp --methods "${URP_M[@]}"
python render_pattern_maps.py discovery --out-dir maps/report_bps --pieces $BPS --methods "${BPS_M[@]}"
echo ALL DONE
