import math
import requests
from pathlib import Path

DATA_FOLDER = Path("data/academy_docs")
TOP_K = 3
EMBED_MODEL = "nomic-embed-text"
GEN_MODEL = "llama3"

def load_documents():
    documents = []

    for file_path in DATA_FOLDER.glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")
        documents.append(
            {
                "source": file_path.name,
                "text": text,
            }
        )

    return documents


def chunk_documents(documents):
    chunks = []

    for document in documents:
        paragraphs = document["text"].split("\n\n")

        for index, paragraph in enumerate(paragraphs, start=1):
            paragraph = paragraph.strip()

            if not paragraph:
                continue

            chunks.append(
                {
                    "chunk_id": f'{document["source"]}_chunk_{index}',
                    "source": document["source"],
                    "text": paragraph,
                }
            )

    return chunks

def get_embedding(text):
    response = requests.post(
        "http://127.0.0.1:11434/api/embed",
        json={
            "model": EMBED_MODEL,
            "input": text,
        },
        timeout=120,
    )

    response.raise_for_status()
    data = response.json()
    return data["embeddings"][0]

def cosine_similarity(vector1, vector2):
    dot_product = 0
    norm1 = 0
    norm2 = 0

    for a, b in zip(vector1, vector2):
        dot_product += a * b
        norm1 += a * a
        norm2 += b * b

    if norm1 == 0 or norm2 == 0:
        return 0

    return dot_product / (math.sqrt(norm1) * math.sqrt(norm2))

def keyword_bonus(query, chunk_text):
    query_lower = query.lower()
    chunk_lower = chunk_text.lower()

    bonus = 0

    if "builder track" in query_lower and "builder track" in chunk_lower:
        bonus += 0.05

    if "starter track" in query_lower and "starter track" in chunk_lower:
        bonus += 0.05

    if "retrieval engineering lab" in query_lower and "retrieval engineering lab" in chunk_lower:
        bonus += 0.05

    return bonus


def build_vector_store(chunks):
    vector_store = []

    for chunk in chunks:
        embedding = get_embedding(chunk["text"])
        vector_store.append(
            {
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "text": chunk["text"],
                "embedding": embedding,
            }
        )

    return vector_store


def retrieve_chunks_semantically(query, vector_store):
    query_embedding = get_embedding(query)
    scored_chunks = []

    for item in vector_store:
        semantic_score = cosine_similarity(query_embedding, item["embedding"])
        bonus = keyword_bonus(query, item["text"])
        final_score = semantic_score + bonus
        scored_chunks.append((final_score, semantic_score, bonus, item))

    scored_chunks.sort(reverse=True, key=lambda item: item[0])

    return scored_chunks[:TOP_K]


def build_prompt(query, top_chunks):
    context = ""

    for score, semantic_score, bonus, chunk in top_chunks:
        context += f'Source: {chunk["chunk_id"]}\n'
        context += f'Similarity Score: {score:.4f}\n'
        context += chunk["text"] + "\n\n"

    prompt = f"""
You are a helpful assistant.
Answer the user's question using only the context below.
If the answer is not in the context, say "I do not know based on the provided documents."
Keep the answer clear and short.
At the end, copy the exact full source chunk ids you used exactly as written in the context.

Context:
{context}

Question:
{query}

Answer:
"""

    return prompt


def generate_answer(prompt):
    response = requests.post(
        "http://127.0.0.1:11434/api/generate",
        json={
            "model": GEN_MODEL,
            "prompt": prompt,
            "stream": False,
        },
        timeout=120,
    )

    response.raise_for_status()
    data = response.json()
    return data["response"]


def main():
    documents = load_documents()
    chunks = chunk_documents(documents)
    vector_store = build_vector_store(chunks)

    print(f"Loaded {len(documents)} documents.")
    print(f"Created {len(chunks)} chunks.")
    print(f"Built vector store with {len(vector_store)} embeddings.\n")

    # for chunk in chunks:
    #     print(chunk["chunk_id"])
    #     print(chunk["text"])
    #     print()

    # sample_text = chunks[0]["text"]
    # embedding = get_embedding(sample_text)

    # print("Sample chunk:")
    # print(sample_text)
    # print()
    # print("Embedding length:")
    # print(len(embedding))
    # print()
    # print("First 10 values:")
    # print(embedding[:10])

    # query = "Which track is best for someone with basic Python?"
    # query_embedding = get_embedding(query)

    # first_chunk = chunks[0]
    # first_chunk_embedding = get_embedding(first_chunk["text"])

    # score = cosine_similarity(query_embedding, first_chunk_embedding)

    # print("Query:")
    # print(query)
    # print()
    # print("Chunk:")
    # print(first_chunk["text"])
    # print()
    # print("Cosine similarity:")
    # print(score)

    query = input("Ask a question: ")
    top_chunks = retrieve_chunks_semantically(query, vector_store)

    print("\nTop semantic chunks:\n")
    for score, semantic_score, bonus, chunk in top_chunks:
        print(chunk["chunk_id"])
        print(f"Score: {score:.4f}")
        print(f"Semantic Score: {semantic_score:.4f}")
        print(f"Bonus: {bonus:.4f}")
        print(chunk["text"])
        print()

    if not top_chunks:
        print("No relevant information was found in the documents.")
        return

    prompt = build_prompt(query, top_chunks)
    answer = generate_answer(prompt)

    print("Generated Answer:\n")
    print(answer)

if __name__ == "__main__":
    main()
