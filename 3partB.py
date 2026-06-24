import numpy as np
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer

with open("text.txt", "r", encoding="utf-8") as f:
    document = f.read()
def fixed_chunk(text, size=300, overlap=50):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        chunk = words[start:start + size]
        chunks.append(" ".join(chunk))
        if start + size >= len(words):
            break
        start += size - overlap
    return chunks
chunks = fixed_chunk(document)

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)
chunk_embeddings = model.encode(
    chunks,
    convert_to_numpy=True
)

def retrieve(query):
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )[0]
    similarities = chunk_embeddings @ query_embedding
    best_idx = np.argmax(similarities)
    return (
        chunks[best_idx],
        similarities[best_idx]
    )
SIMILARITY_THRESHOLD = 0.45
def rag_answer(query):
    chunk, score = retrieve(query)
    if score < SIMILARITY_THRESHOLD:
        answer = (
            "The document does not contain enough information "
            "to answer this question."
        )
    else:
        answer = chunk[:300]
    return chunk, score, answer
queries = [
    (
        "What is emotional intelligence?",
        "Answerable"
    ),
    (
        "Why is self-awareness important?",
        "Answerable"
    ),
    (
        "How does empathy help leadership?",
        "Answerable"
    ),

    (
        "Who won the FIFA World Cup 2022?",
        "Out-of-Scope"
    ),

    (
        "What is the capital of India?",
        "Out-of-Scope"
    ),

    (
        "How does quantum computing work?",
        "Out-of-Scope"
    )
]

scores = []
colors = []
labels = []
print("\nHALLUCINATION STRESS TEST\n")
for query, category in queries:
    chunk, score, answer = rag_answer(query)
    print("QUERY:")
    print(query)
    print("\nTOP CHUNK (100 words):")
    words = chunk.split()
    print(" ".join(words[:100]))
    print("\nCOSINE SCORE:")
    print(round(float(score), 4))
    print("\nFINAL ANSWER:")
    print(answer)
    scores.append(score)
    labels.append(query[:25])
    if category == "Answerable":
        colors.append("green")
    else:
        colors.append("red")

plt.figure(figsize=(10,5))
plt.bar(
    labels,
    scores,
    color=colors
)
plt.xticks(rotation=30)
plt.ylabel("Cosine Similarity")
plt.xlabel("Queries")
plt.title("Hallucination Stress Test")
plt.tight_layout()
plt.show()