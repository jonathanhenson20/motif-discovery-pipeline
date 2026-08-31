import miditoolkit, os

midi_dir = '/scratch/jhenson3/datasets/POP909-CL-Dataset/POP909_processed/'
for fname in sorted(os.listdir(midi_dir))[:5]:
    midi = miditoolkit.MidiFile(os.path.join(midi_dir, fname))
    print(fname)
    for i, inst in enumerate(midi.instruments):
        print('  Track', i, 'name:', inst.name, 'notes:', len(inst.notes))
    print()
