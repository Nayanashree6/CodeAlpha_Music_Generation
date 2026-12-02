
import os
import pickle
import numpy as np
import tensorflow as tf
from music21 import stream, note, chord

SEQUENCE_LENGTH = 50

model = tf.keras.models.load_model("music_model.keras")

with open("vocabulary.pkl", "rb") as file:
    vocabulary = pickle.load(file)

with open("notes.pkl", "rb") as file:
    notes = pickle.load(file)

note_to_int = {n: i for i, n in enumerate(vocabulary)}

start = np.random.randint(0, len(notes) - SEQUENCE_LENGTH)

pattern = [
    note_to_int[n]
    for n in notes[start:start + SEQUENCE_LENGTH]
]

generated = []

for _ in range(100):
    prediction_input = np.array(pattern).reshape(
        1, SEQUENCE_LENGTH
    )

    prediction = model.predict(
        prediction_input, verbose=0
    )[0]

    index = np.random.choice(
        len(prediction), p=prediction
    )

    generated.append(vocabulary[index])

    pattern.append(index)
    pattern = pattern[1:]

music = stream.Stream()

for item in generated:
    try:
        if "." in item:
            pitches = [
                int(n) for n in item.split(".")
            ]
            music.append(
                chord.Chord(pitches, quarterLength=0.5)
            )
        else:
            music.append(
                note.Note(item, quarterLength=0.5)
            )
    except Exception:
        continue

os.makedirs("output", exist_ok=True)

music.write(
    "midi",
    fp="output/generated_music.mid"
)

print("Music generated successfully!")
print("Saved in output/generated_music.mid")
