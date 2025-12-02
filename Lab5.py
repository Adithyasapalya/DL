# -------------------------------------------------------
# Step 1: Import Libraries
# -------------------------------------------------------
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Flatten, Dense

documents = [
    "I love deep learning",
    "Deep learning is amazing",
    "I enjoy machine learning",
    "Natural language processing is fun",
    "I dislike bugs in code",
    "Debugging code can be hard",
    "I hate syntax errors",
    "Errors make me frustrated"
]

labels = [1, 1, 1, 1, 0, 0, 0, 0]

tokenizer = Tokenizer(num_words=50)   
tokenizer.fit_on_texts(documents)

sequences = tokenizer.texts_to_sequences(documents)

print("Word Index:", tokenizer.word_index)  
print("Sequences:", sequences)              

X = pad_sequences(sequences, maxlen=6)   
y = np.array(labels)
print("Padded Sequences:\n", X)

model = Sequential()
model.add(Embedding(input_dim=50, 
            output_dim=8, input_length=6))


model.add(Flatten())   
model.add(Dense(10, activation='relu'))
model.add(Dense(1, activation='sigmoid'))   

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.fit(X, y, epochs=20, verbose=1)

embeddings = model.layers[0].get_weights()[0]
print("\nWord Embeddings Shape:", embeddings.shape)

test_text = ["I love coding"]
test_seq = tokenizer.texts_to_sequences(test_text)
test_pad = pad_sequences(test_seq, maxlen=6)

prediction = model.predict(test_pad)
print("Prediction:", prediction)
print("Class:", "Positive" if prediction > 0.5 else "Negative")
