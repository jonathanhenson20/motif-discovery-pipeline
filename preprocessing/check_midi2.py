import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import miditoolkit, os

midi_dir = _os.path.join(_P.DATA_ROOT, 'BarberShop/midi/')
for fname in sorted(os.listdir(midi_dir))[:5]:
    midi = miditoolkit.MidiFile(os.path.join(midi_dir, fname))
    print(fname, ':', [(i.name, i.program) for i in midi.instruments])
