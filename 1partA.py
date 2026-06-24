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

print("Total number of chunks:", len(chunks))