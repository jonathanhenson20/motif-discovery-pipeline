"""Every filesystem location the pipeline uses, in one place.

Defaults are the bluehive cluster layout, so nothing needs to be set there.
Anywhere else, override with environment variables, e.g.

    export MDP_EVAL_ROOT=~/local_eval_bundle     # dataset/, checkpoints/, moemb/
    export MDP_RUNS_DIR=~/contrastive/runs       # our contrastive fine-tunes
    export RAMODEL_DIR=~/RAModel

Code inside this repo is found relative to this file, never by absolute path.
Scripts start with a short bootstrap that puts the repo root on sys.path and
calls add_code_paths(), which makes every code folder importable the way the
old single flat working directory was.
"""
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))


def _env(names, default):
    for n in (names if isinstance(names, (list, tuple)) else [names]):
        v = os.environ.get(n)
        if v:
            return os.path.abspath(os.path.expanduser(v))
    return os.path.abspath(os.path.expanduser(default))


# ---- external roots (data, checkpoints, outputs) -------------------------
# Evaluation bundle: dataset/ (URPattern + cleaned BPS-Motif, same piece_dict
# layout), checkpoints/ (tismir, v24-v28, RL_h10v10, ...), moemb/ (MoEmb code
# + fold-0 checkpoints). EVAL_ROOT is the variable the old laptop bundle used.
EVAL_ROOT = _env(["MDP_EVAL_ROOT", "EVAL_ROOT"], "/scratch/jhenson3/local_eval_bundle")
CKPT_DIR = os.path.join(EVAL_ROOT, "checkpoints")
URPATTERN_BASE = _env("URPATTERN_BASE", os.path.join(EVAL_ROOT, "dataset/URPattern-Dataset/Annotated"))

DATA_ROOT = _env("MDP_DATA_ROOT", "/scratch/jhenson3/datasets")          # JSONL, memmaps, raw datasets
JSONL_DIR = os.path.join(DATA_ROOT, "processed_jsonl_files")
CL_HOME = _env("MDP_CL_HOME", "/home/jhenson3/contrastive")             # runs*/, weight tables
RUNS_DIR = _env("MDP_RUNS_DIR", os.path.join(CL_HOME, "runs"))           # contrastive fine-tunes
OLD_RUNS_DIR = _env("MDP_OLD_RUNS_DIR", "/scratch/jhenson3/contrastive_old_runs")
PRETRAIN_HOME = _env("MDP_PRETRAIN_HOME", "/home/jhenson3/runs")         # dpitch pretrain, barlow, simclr
PRETRAIN_SCRATCH = _env("MDP_PRETRAIN_SCRATCH", "/scratch/jhenson3/runs")  # tismir (4bar-2beat-rhythm-pitch-top20)
BASELINES_DIR = _env("MDP_BASELINES_DIR", "/scratch/jhenson3/baselines")  # M2BERT-main, m2bert_ckpt, MoEmb-main, moemb_ckpt
RAMODEL_DIR = _env(["RAMODEL_DIR", "MDP_RAMODEL_DIR"], "/home/jhenson3/RAModel")
ANALYSIS_OUT = _env("MDP_ANALYSIS_OUT", "/scratch/jhenson3/analysis_out")  # current analysis outputs
HOME_ANALYSIS_OUT = _env("MDP_HOME_ANALYSIS_OUT", "/scratch/jhenson3/home_analysis_out_migrated")  # old ~/analysis_out (moved off /home, 2026-11)
RESULTS_SUMMARY = _env("MDP_RESULTS_SUMMARY", "/home/jhenson3/results_summary")
LEGACY_TRANSFORMATIONS = _env("MDP_LEGACY_TRANSFORMATIONS", "~/transformations")  # old snippet/result folders
LEGACY_PREPROCESSING = _env("MDP_LEGACY_PREPROCESSING", "~/preprocessing")        # preprocessing outputs written next to the scripts
CONNOR_SCRATCH = _env("MDP_CONNOR_SCRATCH", "/scratch/clabian2")          # rhythm-transform datasets/tools (Connor)

# ---- code folders inside this repo -----------------------------------------
CODE_DIRS = [os.path.join(REPO, d) for d in (
    "contrastive",
    "contrastive/m2bert",
    "pattern_eval",
    "pattern_eval/baselines",
    "pattern_eval/experiments",
    "transforms/pitch",
    "transforms/rhythm/code",
    "transforms/combined/code",
    "preprocessing",
)]
PITCH_CODE = os.path.join(REPO, "transforms/pitch")
RHYTHM_CODE = os.path.join(REPO, "transforms/rhythm/code")
COMBINED_CODE = os.path.join(REPO, "transforms/combined/code")
PREPROCESS_CODE = os.path.join(REPO, "preprocessing")


def run_path(rel):
    """A file under a contrastive run folder: RUNS_DIR/rel if it exists, else
    OLD_RUNS_DIR/rel (older runs were moved there to free /home quota, 2026-11),
    else RUNS_DIR/rel (where a new run will write it)."""
    for root in (RUNS_DIR, OLD_RUNS_DIR):
        p = os.path.join(root, rel)
        if os.path.exists(p):
            return p
    return os.path.join(RUNS_DIR, rel)


def add_code_paths(extra=()):
    """Put the repo's code folders, RAModel, and any `extra` dirs on sys.path,
    right after the running script's own folder (sys.path[0]) and ahead of
    site-packages, in CODE_DIRS order. No duplicates."""
    pos = 1
    for d in [*CODE_DIRS, RAMODEL_DIR, *extra]:
        if d not in sys.path:
            sys.path.insert(pos, d)
            pos += 1


def describe():
    """Print every resolved location and whether it exists."""
    for k, v in sorted(globals().items()):
        if k.isupper() and isinstance(v, str):
            print(f"{k:24s} {'ok ' if os.path.exists(v) else 'MISSING'} {v}")


if __name__ == "__main__":
    describe()
