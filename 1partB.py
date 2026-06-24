from sentence_transformers import SentenceTransformer
import numpy as np

def chunk_text(text: str, chunk_size: int = 200, overlap: int = 40) -> list[str]:
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for i in range(0, len(words), step):
        chunk = words[i:i + chunk_size]
        if not chunk:
            break
        chunks.append(" ".join(chunk))
        if i + chunk_size >= len(words):
            break
    return chunks

with open("text.txt", "r", encoding="utf-8") as file:
    text = file.read()

chunks = chunk_text(text)
print("Total Chunks:", len(chunks))

model = SentenceTransformer("all-MiniLM-L6-v2")
chunk_embeddings = model.encode(chunks)
print("Embedding Shape:", chunk_embeddings.shape)

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def retrieve(query: str, top_k: int = 3):
    query_embedding = model.encode(query)
    scores = []
    for i, embedding in enumerate(chunk_embeddings):
        score = cosine_similarity(query_embedding, embedding)
        scores.append(
            (chunks[i], score)
        )
    scores.sort(
        key=lambda x: x[1],
        reverse=True
    )
    return scores[:top_k]

queries = [
    "Why is leadership important?",
    "Can managers be trained to become leaders?",
    "What is emotional intelligence?"
]

for query in queries:

    print("\n" + "=" * 80)
    print("QUERY:", query)
    print("=" * 80)

    results = retrieve(query, top_k=3)

    for rank, (chunk, score) in enumerate(results, start=1):

        print(f"\nRank {rank}")
        print(f"Cosine Score: {score:.4f}")
        print(chunk[:200])
        