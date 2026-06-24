import re
import numpy as np

with open("text.txt", "r", encoding="utf-8") as f:
    text = f.read()
def fixed_chunk(text, size=300, overlap=50):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        chunk = words[start:start + size]
        chunks.append(" ".join(chunk))
        if start + size >= len(words):
            break
        start += (size - overlap)
    return chunks

def sentence_chunk(text):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    i = 0
    while i < len(sentences):
        chunk = sentences[i:i + 5]
        chunks.append(" ".join(chunk))
        if i + 5 >= len(sentences):
            break
        i += 4
    return chunks

def sliding_window_chunk(text, window=400, step=100):
    words = text.split()
    chunks = []
    for start in range(0, len(words), step):
        chunk = words[start:start + window]
        if len(chunk) == 0:
            continue
        chunks.append(" ".join(chunk))
        if start + window >= len(words):
            break
    return chunks

def print_stats(name, chunks):
    lengths = [len(chunk.split()) for chunk in chunks]
    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)
    print("Number of Chunks :", len(chunks))
    print("Mean Length      :", round(np.mean(lengths), 2))
    print("Minimum Length   :", np.min(lengths))
    print("Maximum Length   :", np.max(lengths))

fixed_chunks = fixed_chunk(text)
sentence_chunks = sentence_chunk(text)
sliding_chunks = sliding_window_chunk(text)

print_stats("Fixed-size Chunking", fixed_chunks)
print_stats("Sentence-based Chunking", sentence_chunks)
print_stats("Sliding Window Chunking", sliding_chunks)