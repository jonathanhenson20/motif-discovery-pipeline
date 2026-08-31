import miditoolkit, os

midi_dir = '/scratch/jhenson3/datasets/BarberShop/midi/'
for fname in sorted(os.listdir(midi_dir))[:5]:
    midi = miditoolkit.MidiFile(os.path.join(midi_dir, fname))
    print(fname, ':', [(i.name, i.program) for i in midi.instruments])
