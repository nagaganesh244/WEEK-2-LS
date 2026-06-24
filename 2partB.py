import re
import numpy as np
from sentence_transformers import SentenceTransformer

with open("text.txt", "r", encoding="utf-8") as f:
    text = f.read()

def fixed_chunk(text, size=300, overlap=50):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        chunks.append(
            " ".join(words[start:start + size])
        )
        if start + size >= len(words):
            break
        start += (size - overlap)
    return chunks
def sentence_chunk(text):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    i = 0
    while i < len(sentences):
        chunks.append(
            " ".join(sentences[i:i + 5])
        )
        if i + 5 >= len(sentences):
            break
        i += 4
    return chunks


def sliding_window_chunk(text, window=400, step=100):
    words = text.split()
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(
            " ".join(words[start:start + window])
        )
        if start + window >= len(words):
            break
    return chunks

fixed_chunks = fixed_chunk(text)
sentence_chunks = sentence_chunk(text)
sliding_chunks = sliding_window_chunk(text)

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

def create_embeddings(chunks):
    return model.encode(
        chunks,
        convert_to_numpy=True
    )

def retrieve(query, chunks, embeddings, k=3):
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )[0]
    similarities = embeddings @ query_embedding
    top_indices = similarities.argsort()[-k:][::-1]
    return [chunks[i] for i in top_indices]

benchmark = [
    {
        "question": "What is emotional intelligence?",
        "answer": "ability to recognize and manage emotions"
    },
    {
        "question": "Why is self-awareness important?",
        "answer": "understand your own emotions"
    },
    {
        "question": "What are the components of emotional intelligence?",
        "answer": "self-awareness"
    },
    {
        "question": "How does empathy help leaders?",
        "answer": "understand the feelings of others"
    },
    {
        "question": "Why is emotional intelligence useful in teams?",
        "answer": "improves communication"
    }
]

def evaluate(chunks):
    embeddings = create_embeddings(chunks)
    hits = 0
    for qa in benchmark:
        retrieved = retrieve(
            qa["question"],
            chunks,
            embeddings,
            k=3
        )
        found = False
        for chunk in retrieved:
            if qa["answer"].lower() in chunk.lower():
                found = True
                break
        if found:
            hits += 1
    return hits

fixed_hits = evaluate(fixed_chunks)
sentence_hits = evaluate(sentence_chunks)
sliding_hits = evaluate(sliding_chunks)

print("\nStrategy Comparison")
print("=" * 65)
print(
    f"{'Strategy':<20}"
    f"{'Chunks':<10}"
    f"{'Mean Len':<12}"
    f"{'Hit Rate'}"
)

for name, chunks, hits in [

    ("Fixed-size",
     fixed_chunks,
     fixed_hits),
    ("Sentence-based",
     sentence_chunks,
     sentence_hits),
    ("Sliding-window",
     sliding_chunks,
     sliding_hits)

]:
    mean_len = round(
        np.mean(
            [len(c.split()) for c in chunks]
        )
    )
    print(
        f"{name:<20}"
        f"{len(chunks):<10}"
        f"{mean_len:<12}"
        f"{hits}/5"
    )