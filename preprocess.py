
import os
import pickle
import numpy as np
from music21 import converter, instrument, note, chord

DATASET_PATH = "dataset"
OUTPUT_PATH = "notes.pkl"

def extract_notes():
    notes = []

    for file in os.listdir(DATASET_PATH):
        if file.endswith(".mid") or file.endswith(".midi"):
            try:
                midi = converter.parse(os.path.join(DATASET_PATH, file))
                parts = instrument.partitionByInstrument(midi)

                if parts:
                    elements = parts.parts[0].recurse()
                else:
                    elements = midi.flat.notes

                for element in elements:
                    if isinstance(element, note.Note):
                        notes.append(str(element.pitch))
                    elif isinstance(element, chord.Chord):
                        notes.append(".".join(str(n) for n in element.normalOrder))

                print("Processed:", file)

            except Exception as error:
                print("Error:", file, error)

    if len(notes) < 20:
        raise ValueError("Not enough notes! Add MIDI files to dataset folder.")

    with open(OUTPUT_PATH, "wb") as file:
        pickle.dump(notes, file)

    print("Notes extracted successfully!")
    print("Total notes:", len(notes))

if __name__ == "__main__":
    extract_notes()
