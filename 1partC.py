from transformers import pipeline
from sentence_transformers import SentenceTransformer
import numpy as np

def chunk_text(text, chunk_size=200, overlap=40):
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

embed_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)
chunk_embeddings = embed_model.encode(chunks)

def cosine_similarity(a, b):
    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

def retrieve(query, top_k=3):
    query_embedding = embed_model.encode(query)
    scores = []
    for i, embedding in enumerate(chunk_embeddings):
        score = cosine_similarity(
            query_embedding,
            embedding
        )
        scores.append(
            (chunks[i], score)
        )
    scores.sort(
        key=lambda x: x[1],
        reverse=True
    )
    return scores[:top_k]

generator = pipeline(
    "text-generation",
    model="google/flan-t5-base"
)

def rag_answer(query):
    results = retrieve(query, top_k=3)
    best_score = results[0][1]
    if best_score < 0.45:
        return "I don't know"
    context = "\n\n".join(
        chunk for chunk, score in results
    )
    context = context[:1000]
    prompt = f"""
Answer the question using ONLY the context below.

If the answer is not in the context,
say "I don't know".

Context:
{context}

Question:
{query}

Answer:
"""
    response = generator(
        prompt,
        max_new_tokens=60,
        max_length=None
    )

    return response[0]["generated_text"].strip()

queries = [
    "What are the five elements of emotional intelligence?",
    "Who won the FIFA World Cup 2022?"
]

for query in queries:
    print("Question:", query)
    answer = rag_answer(query)
    print("Answer:", answer)