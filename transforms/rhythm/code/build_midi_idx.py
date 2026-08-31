from pathlib import Path
from collections import defaultdict
from ramodel.datasets.midi import Piece
import json
import numpy as np
from tqdm import tqdm
import partitura as pt
import re

from build_dataset import fix_track

from ori_parse import AnnotationParser

def locate_measure(piece, midx):
    if midx > len(piece.measures):
        return None
    return piece.measures[midx-1]

pad_len = {
    "Bach-CelloSuite1-3Courante": 2.5,
    "Beethoven-quartet14-1": 3,
    "Brahms-SQ1-3": 1.5,
    "Mozart-ClarinetQuintet-K581-3": 2,
    "Scriabin-op11no1": 4
}

def parse_note_id(note_id: str):
    m = re.fullmatch(r"p(\d+)n(\d+)", note_id)
    if not m:
        raise ValueError(f"Invalid note id: {note_id}")
    part_idx = int(m.group(1))
    note_idx = int(m.group(2))
    return part_idx, note_idx

def parse_slur(sl, voice_dict):
    start_note = sl.start_note
    end_note = sl.end_note

    start_info = parse_note_id(start_note.id)
    end_info = parse_note_id(end_note.id)

    new_pid = voice_dict[(start_info[0], start_note.staff)][1]

    start_id = f"p{new_pid}n{start_info[1]}"
    end_id = f"p{new_pid}n{end_info[1]}"

    return start_id, end_id

def build_map(info_dir):
    # Process original score and piece
    pickup_pad = 0
    if info_dir.stem in pad_len:
        pickup_pad = pad_len[info_dir.stem]

    with open(info_dir / f"{info_dir.stem}.json") as fin:
        piece_dict = json.load(fin)
    piece = Piece.from_dict(piece_dict)

    bin = [m.start for m in piece.measures]
    bin.append(piece.measures[-1].start + piece.measures[-1].dur)
    bin = np.array(bin)

    fout = open(info_dir / f"{info_dir.stem}_ann.tsv", 'w')

    # Process annotations
    anns = list(info_dir.glob(f"{d.name}_ann*.mxl"))

    fail_count = 0

    for aid, f_ann in enumerate(anns):
        # print(f_ann)
        ann_parser = AnnotationParser(str(f_ann))
        ann = ann_parser.ann

        for row in ann.itertuples(index=False):
            t_num = row.staff
            start = row.start + pickup_pad
            end = row.end + pickup_pad
            # print(t_num, start, end)

            midx = np.digitize(start, bin, right=False)
            measure = locate_measure(piece, midx)
            midi_list = []
            while measure.start <= end:
                # print(measure.start, measure.dur, measure.num)
                for note in measure.notes:
                    if note.part == t_num:
                        note_start = measure.start + note.start
                        if note_start >= start and note_start <= end:
                            # print(note, note_start)
                            midi_list.append(note.midi_idx)
                midx += 1
                measure = locate_measure(piece, midx)
                if measure is None:
                    break
            # print(start, end, midi_list)
            if len(midi_list) == 0:
                # print("Failed!")
                fail_count += 1
            midi_list = [str(x) for x in midi_list]
            out_str = f"{aid}\t{','.join(midi_list)}\n"
            # print(out_str)
            fout.write(out_str)
            # _ = input()
    fout.close()
    print(fail_count)


if __name__ == "__main__":
    ann = Path("../Annotated").resolve()
    piece_dirs = list(ann.glob("*"))

    json_list = []

    for d in piece_dirs:
        # if d.stem != "Tchaikovsky-Serenade-1-exp":
        #     continue
        print(d)
        build_map(d)