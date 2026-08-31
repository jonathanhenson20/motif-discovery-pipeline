from music21 import * # music21.__version__ = '8.1.0'
import pandas as pd
from pathlib import Path
import re

# RAW labels from annotations
VALID_LABELS = { 
    "REF", # Reference
    "REF.", # Reference
# ------ Pitch labels ------
    "PA",  # Pitch Alteration
    # "PT",   # Pitch Transposition (seems not used in raw labels?)
    "I",    # Inversion (pitch)
    "PR",   # Pitch Retrograde
    "NP",   # No relation in pitch (negative pitch label)
# ------ Rhythm labels ------
    "RT",   # Rhythm transposition (Augmentation and diminution)
    "RA",   # Rhythm Alteration
    "NR",   # No relation in rhythm (negative rhythm label)
# ------ Compound labels ------    
    "F",
    # "?",
}

'''
Raw labels are in the annotated musescore file. See annotation instructions for detailed explanation of labels.
Pitch and rhythm raw labels are further processed if possible. See In particular, for pitch, new labels are added to note:
    SP-PT: Same pitch or parallel transposition
    PA-TT: tonal transposition (as a special form of pitch alteration)

, and for rhythm, new labels are added/replaced to note:
    SR: Same rhythm
    RA-Off: Rhythm alteration in offset/release (replacing RA label if same onset rhythms)
'''


AMBI_LABEL = '?'

ANN_COLOR =  "#FF0000"
NO_COLOR = {None, "#000000"}


class AnnotationParser(object):
    def __init__(self, ann_path:Path):
        self.ann_score = self.get_ann_score(ann_path)
        self.pattern_df = get_patterns(self.ann_score)
        self.label_df = get_labels(self.ann_score)
        self.ann = extract_label(self.pattern_df, self.label_df)
        # self.ann = self.process_ann(self.ann)
        
    def get_ann_score(self, ann_path):
        ann_path = ann_path if isinstance(ann_path, Path) else Path(ann_path)
        self.score_id, self.ann_id = ann_path.stem.split("_ann")
        score = converter.parse(ann_path)
        return score

    def process_ann(self, ann_df: pd.DataFrame):
        ref = self.get_ref_entry()
        inferred_labels = []
        for i, p in ann_df.iterrows():
            inferred_labels.append(infer_labels(p, ref))
        
        ann_df['labels'] = inferred_labels
        return ann_df     
    
    def get_ref_entry(self):
        try:
            return self.ann[self.ann.raw_labels == {'REF'}].iloc[0]
        except:
            try:
                return self.ann[self.ann.raw_labels == {'REF.'}].iloc[0]
            except:
                # with pd.option_context(
                #     "display.max_rows", None,
                #     "display.max_columns", None,
                #     "display.width", None,
                #     "display.max_colwidth", None,
                # ):
                print(self.ann.raw_labels)
                raise Exception(f"Unable to identify reference for score: {self.score_id}, annotation: {self.ann_id}")

    def show_annotation(self, ann_index:int):
        ann_entry = self.ann.loc[ann_index]
        print('labels: {}'.format(ann_entry.labels))
        show_annotation(self.ann_score, ann_entry)
       
    
    def get_ann(self, ann_index:int):
        ann_entry = self.ann.loc[ann_index]
        ann_entry.notes


# def convert_notes_to_stream()


def get_patterns(score:stream.Score):
    patterns = []
    for partIdx, part in enumerate(score.parts):
        for s in part.flatten().getElementsByClass("Slur"):
            if (not s.style.color in NO_COLOR):
                offsets = get_span_offsets(s, score)
            else:
                continue
            nr = part.flatten().getElementsByOffset(offsets[0], offsets[1]).notesAndRests
            colors = {n.style.color for n in nr}
            ann_colors = colors - NO_COLOR
            
            filtered_nr = [n for n in nr if n.isRest or n.style.color in ann_colors]
            patterns.append((partIdx, offsets[0], offsets[1], filtered_nr))
    return pd.DataFrame(patterns, columns=["staff", "start", "end", "notes"])

def get_labels(score:stream.Score):
    """extracting all staff text in the score"""
    labels = list()
    for partIdx, part in enumerate(score.parts):
        texts = part.flatten().getElementsByClass("TextExpression")[:]
        for t in texts:
            t_offset = t.offset
            labels.append((partIdx, t_offset, t.content))                        
    
    return pd.DataFrame(labels, columns=["staff", "offset", "text"])


def note_amb(label):
    pattern = r'\{(.*?)\}'
    notes = re.findall(pattern, label)
    ambiguous = False

    pattern_inside = r'\{[^}]*\}'
    # Split the text at every occurrence of text inside curly braces
    outside_text_parts = re.split(pattern_inside, label)
    outside_text = ''.join(part.strip() for part in outside_text_parts)
    if AMBI_LABEL in outside_text:
        ambiguous = True
    return notes, ambiguous, outside_text    

def parse_labels(label:str):
    note, amb_label, label = note_amb(label)
    labels = label.split(",")
    labels = [l.strip() for l in labels]
    clean_labels = set()
    notes = []
    for l in labels:
        if l.upper() in VALID_LABELS:
            clean_labels.add(l.upper())
        elif len(l.strip()) == 0:
            continue
        else:
            print("Warning! Unparsable label: {}".format(label))

    notes = '\n'.join(notes)
    return clean_labels, notes, amb_label

def get_span_offsets(spanner: spanner.Spanner, score):
    es = spanner.getSpannedElements()[:]
    offsets = []
    for e in es:
        offsets.append(e.getOffsetInHierarchy(score))
    return offsets    

def show_annotation(ann_score, ann_entry:pd.Series):
    staff = ann_entry.staff
    offset_start = ann_entry.start
    offset_end = ann_entry.end
    m_offsets = list(ann_score.parts[staff].measureOffsetMap().keys())
    s = stream.Stream()
    offset_start = offset_start if offset_start in m_offsets else [m_o for m_o in m_offsets if m_o < offset_start][-1]
    # print("offsets:", offset_start, offset_end)
    # ann_score.parts[staff].flatten().getElementsByOffset(offset_start, offset_end).stream().show()
    for n in ann_entry.notes:
        offset = n.getOffsetBySite(ann_score.parts[staff].flatten())
        offset -= offset_start
        s.insert(offset, n)
    s.show()

def convert_notes_to_stream(ann_score, ann_entry:pd.Series):
    idx = str(ann_entry.name)
    for n in ann_entry.notes:
        n.groups.append(idx)
    staff = ann_entry.staff
    return ann_score.parts[staff].flatten().getElementsByGroup(idx).stream()

def extract_label(pattern_df, label_df):
    parsed = []
    for i, p in pattern_df.iterrows():
        filtered_label = label_df[(label_df.staff == p.staff) & (label_df.offset == p.start)]
        if len(filtered_label) > 1:
            print("Multiple text labels found: filtered_label")
        if len(filtered_label) == 0:
            label_text = ""
        else:
            label_text = filtered_label.text.iloc[0]
        parsed.append(parse_labels(label_text))

    parsed = pd.DataFrame(parsed, columns=['raw_labels', 'comment', 'is_ambiguous'])
    return pd.concat((pattern_df, parsed), axis=1)

def infer_labels(pattern_entry: pd.Series, ref_entry: pd.Series):

    r_set = {'RA','RT','NR','SR'}
    p_set = {'PA', 'PT', 'I', 'PR', 'NP', 'SP'}

    labels = pattern_entry.raw_labels
    if 'REF' in labels:
        return pattern_entry.raw_labels
    if 'REF.' in labels:
        return pattern_entry.raw_labels

    if 'F' in labels:
        """a fragment label has no further inference available"""
        return pattern_entry.raw_labels

    p_labels = labels.intersection(p_set)
    r_labels = labels.intersection(r_set)
        
    pattern = extract_relative_pdo(pattern_entry.notes)
    ref = extract_relative_pdo(ref_entry.notes)

    p_labels = process_pitch_labels(pattern, ref, p_labels)
    r_labels = process_rhythm_labels(pattern, ref, r_labels)
    return p_labels | r_labels

def process_pitch_labels(pattern, ref, p_labels):
    pattern_pitch = pattern['pitches']
    if 'I' in p_labels:
        pattern_pitch = [0-p for p in pattern_pitch]
    if 'PR' in p_labels:
        pattern_pitch.reverse()
        pattern_pitch = [pattern_pitch[0]-p for p in pattern_pitch]
    if not 'PA' in p_labels:
        if pattern_pitch == ref['pitches']: 
            p_labels.add('SP-PT') # same pitches or parallel transpositions
        else:
            p_labels.add('PA-TT')  # Tonal transpositions
    return p_labels        

def process_rhythm_labels(pattern, ref, r_labels:set):
    if 'NR' in r_labels:
        return r_labels

    if 'RT' in r_labels and len(r_labels.intersection({'RA', 'RA-Off'})) == 0:
        try:
            assert pattern['durs'] == ref['durs'], 'Warning: Unmatched RT.'
        except:
            r_labels.add('RA')                

    if 'RA' in r_labels:
        offset_diff_p = pattern['offsets'][1]-pattern['offsets'][0]
        offset_diff_r = ref['offsets'][1]-ref['offsets'][0]
        r_mult = offset_diff_r / offset_diff_p
        pattern_offset = [o * r_mult for o in pattern['offsets']]
        if pattern_offset == ref['offsets']:
            r_labels.remove('RA')
            r_labels.add('RA-Off') # replace 'RA' with a 'RA-Off' to specify offset difference only
    
    if len(r_labels) == 0:
        r_labels.add('SR') # add same rhythm

    return r_labels

def extract_relative_pdo(notes:list):
    pitches = []
    durs = []
    offsets = []
    for n in notes:
        if n.isRest:
            continue
        pitches.append(n.pitch.midi)
        durs.append(n.duration.quarterLength)
        offsets.append(n.offset)

    start_p = pitches[0]
    start_d = durs[0]
    # "normalize" pitches and durations
    pitches = [p-start_p for p in pitches]
    durs = [dur / start_d for dur in durs]
    offsets = [o-offsets[0] for o in offsets]
    
    return {'start_p': start_p,
            'pitches': pitches, 
            'start_d': start_d,
            'durs': durs,
            'offsets': offsets}


def map_model_label(dataset_labels: set):
    '''
    One way of organizing pitch/rhythm labels into classes.
    '''
    PA_SET = set('PA', "PA-TT")
    IR_SET = set("I", "PR")
    SP_SET = set("SP", "SP-PT")
    RA_SET = set("RA")
    RO_SET = set("RA-Off")
    SR_SET = set("SR", "RT")
    p_label = None
    r_label = None
    if "F" in dataset_labels or "REF" in dataset_labels or "REF." in dataset_labels:
        return p_label, r_label
    if len(PA_SET & dataset_labels) > 0:
        p_label = 2
    elif len(IR_SET & dataset_labels) > 0:
        p_label = 1
    elif len(SP_SET & dataset_labels) > 0:
        p_label = 0

    if len(RA_SET & dataset_labels) > 0:
        r_label = 2
    elif len(RO_SET & dataset_labels) > 0:
        r_label = 1
    elif len(SR_SET & dataset_labels) > 0:
        r_label = 0

    return p_label, r_label
    
        