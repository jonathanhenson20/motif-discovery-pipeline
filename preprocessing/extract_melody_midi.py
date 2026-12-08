import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import miditoolkit, os

input_dir  = _os.path.join(_P.DATA_ROOT, 'POP909-CL-Dataset/POP909_processed/')
output_dir = _os.path.join(_P.DATA_ROOT, 'pop909_melody_midi/')
os.makedirs(output_dir, exist_ok=True)

for fname in sorted(os.listdir(input_dir)):
    if not fname.endswith('.mid'):
        continue
    midi = miditoolkit.MidiFile(os.path.join(input_dir, fname))
    melody_midi = miditoolkit.MidiFile()
    melody_midi.ticks_per_beat = midi.ticks_per_beat
    melody_midi.time_signature_changes = midi.time_signature_changes
    melody_midi.key_signature_changes = midi.key_signature_changes
    melody_midi.tempo_changes = midi.tempo_changes
    melody_midi.instruments.append(midi.instruments[0])
    melody_midi.dump(os.path.join(output_dir, fname))

print('Done:', len(os.listdir(output_dir)), 'files')
