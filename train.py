
import pickle
import numpy as np
import tensorflow as tf

SEQUENCE_LENGTH = 50

with open("notes.pkl", "rb") as file:
    notes = pickle.load(file)

vocabulary = sorted(set(notes))
note_to_int = {n: i for i, n in enumerate(vocabulary)}

network_input = []
network_output = []

for i in range(len(notes) - SEQUENCE_LENGTH):
    sequence = notes[i:i + SEQUENCE_LENGTH]
    target = notes[i + SEQUENCE_LENGTH]

    network_input.append([note_to_int[n] for n in sequence])
    network_output.append(note_to_int[target])

X = np.array(network_input)
y = np.array(network_output)

y = tf.keras.utils.to_categorical(
    y, num_classes=len(vocabulary)
)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(SEQUENCE_LENGTH,)),
    tf.keras.layers.Embedding(len(vocabulary), 64),
    tf.keras.layers.LSTM(128, return_sequences=True),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.LSTM(128),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(len(vocabulary), activation="softmax")
])

model.compile(
    loss="categorical_crossentropy",
    optimizer="adam"
)

model.fit(
    X, y,
    epochs=30,
    batch_size=64
)

model.save("music_model.keras")

with open("vocabulary.pkl", "wb") as file:
    pickle.dump(vocabulary, file)

print("AI music model trained successfully!")
