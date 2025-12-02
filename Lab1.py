import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Dense, Flatten

# ---------------------------
# Step 1: Sample Document Corpus
# ---------------------------
corpus = [
    "I love deep learning",
    "Deep learning models can learn word embeddings",
    "Word embeddings capture semantic meaning of words",
    "Neural networks are powerful for NLP tasks",
]

# ---------------------------
# Step 2: Tokenize Corpus
# ---------------------------
tokenizer = Tokenizer()
tokenizer.fit_on_texts(corpus)
word_index = tokenizer.word_index
print("Vocabulary:", word_index)

# Convert text to sequences
sequences = tokenizer.texts_to_sequences(corpus)
padded_sequences = pad_sequences(sequences, padding='post')

print("\nSequences:\n", sequences)
print("\nPadded Sequences:\n", padded_sequences)

# ---------------------------
# Step 3: Build Neural Network with Embedding
# ---------------------------
vocab_size = len(word_index) + 1   # +1 for padding
embedding_dim = 8                  # dimension of word embedding
max_length = padded_sequences.shape[1]

model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_length),
    Flatten(),
    Dense(10, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy')

# ---------------------------
# Step 4: Dummy Labels (just for training demonstration)
# ---------------------------
labels = np.array([1, 0, 1, 0])   # example binary labels for corpus

# ---------------------------
# Step 5: Train Model
# ---------------------------
model.fit(padded_sequences, labels, epochs=20, verbose=0)

# ---------------------------
# Step 6: Extract Learned Word Embeddings
# ---------------------------
embeddings = model.layers[0].get_weights()[0]
print("\nWord Embeddings Shape:", embeddings.shape)

# Show embedding of a word
word = "deep"
word_id = word_index[word]
print(f"Embedding for word '{word}':\n", embeddings[word_id])

word = "learning"
word_id = word_index[word]
print(f"Embedding for word '{word}':\n", embeddings[word_id])
