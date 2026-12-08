"""
fix_key_signatures.py

Updates existing JSONL files to use numeric key_signature (0-11) and mode fields.

For each dataset:
- BiMMuDa: converts metadata tonic+mode to numeric, applies to all measures
- MelodyHub: converts ABC notation key string to numeric per song

CMAD/BarberShop/URMP/POP909 key signatures are now extracted directly from
raw MIDI (or, for POP909, key_audio.txt) at preprocess time -- see
preprocess_cmad.py / preprocess_barbershop.py / preprocess_urmp.py /
preprocess_pop909cl.py -- so they no longer need a post-hoc fixup pass here.

Reads from and writes back to the same JSONL files.

Usage:
    python fix_key_signatures.py \
        --datasets_dir /scratch/jhenson3/datasets/processed_jsonl_files
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import os
import sys
import json
import argparse

sys.path.insert(0, _P.PREPROCESS_CODE)
from key_utils import key_to_number


def fix_bimmuda(song):
    """BiMMuDa: get key from metadata tonic + mode fields."""
    meta = song.get("metadata", {})
    tonic = meta.get("tonic", "").strip()
    mode  = meta.get("mode", "").strip().lower()

    if tonic and mode:
        if mode in ("major", "maj"):
            key_str = tonic
        elif mode in ("minor", "min"):
            key_str = tonic + "m"
        else:
            key_str = tonic
        key_num, key_mode = key_to_number(key_str)
    else:
        key_num, key_mode = None, None

    for measure in song.get("measures", []):
        measure["key_signature"] = key_num
        measure["mode"] = key_mode

    return song


def fix_melodyhub(song):
    meta    = song.get("metadata", {})
    key_str = str(meta.get("key_signature") or meta.get("key") or "").strip()
    key_num, key_mode = key_to_number(key_str) if key_str else (None, None)

    for measure in song.get("measures", []):
        measure["key_signature"] = key_num
        measure["mode"] = key_mode

    return song


DATASET_HANDLERS = {
    "bimmuda_processed.jsonl":     fix_bimmuda,
    "melodyhub_processed.jsonl":   fix_melodyhub,
}


def fix_file(input_path, handler):
    tmp_path = input_path + ".tmp"
    count = 0

    with open(input_path, encoding="utf-8") as in_f, \
         open(tmp_path, "w", encoding="utf-8") as out_f:
        for line in in_f:
            line = line.strip()
            if not line:
                continue
            try:
                song = json.loads(line)
                song = handler(song)
                out_f.write(json.dumps(song) + "\n")
                count += 1
            except Exception as e:
                print(f"  [WARN] Skipping line: {e}")

            if count % 10000 == 0 and count > 0:
                print(f"  {count} songs processed...")

    os.replace(tmp_path, input_path)
    return count


def process_all(datasets_dir):
    for filename, handler in DATASET_HANDLERS.items():
        path = os.path.join(datasets_dir, filename)
        if not os.path.exists(path):
            print(f"[SKIP] {filename} not found.")
            continue

        print(f"Fixing {filename}...")
        count = fix_file(path, handler)
        print(f"  Done — {count} songs updated.\n")

    print("All done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fix key_signature fields in existing JSONL files."
    )
    parser.add_argument("--datasets_dir", required=True,
                        help="Path to folder containing processed JSONL files.")
    args = parser.parse_args()
    process_all(args.datasets_dir)
