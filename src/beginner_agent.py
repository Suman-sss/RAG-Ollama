from pathlib import Path
import requests
import re

DATA_FOLDER = Path("data/academy_docs")

TOP_K = 3

STOP_WORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "what",
    "which",
    "for",
    "to",
    "of",
    "and",
    "in",
    "on",
    "but",
    "who",
    "with",
    "someone",
}


def load_documents():
    documents = []

    for file_path in DATA_FOLDER.glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")
        documents.append({
            "source": file_path.name,
            "text": text,
        })

    return documents


def chunk_documents(documents):
    chunks = []

    for document in documents:
        paragraphs = document["text"].split("\n\n")  # Split by double newlines

        for index, paragraph in enumerate(paragraphs, start=1):
            paragraph = paragraph.strip()

            if not paragraph:
                continue

            chunks.append(
                {
                    "chunk_id": f"{document["source"]}_chunk_{index}",
                    "source": document["source"],
                    "text": paragraph,
                }
            )
    return chunks


def tokenize(text):
    words = re.findall(r"\b\w+\b", text.lower())
    filtered_words = []

    for word in words:
        if word not in STOP_WORDS:
            filtered_words.append(word)

    return filtered_words


def retrieve_chunks(query, chunks):
    query_words = set(tokenize(query))
    scored_chunks = []

    for chunk in chunks:
        chunk_words = set(tokenize(chunk["text"]))
        score = len(query_words.intersection(chunk_words))
        scored_chunks.append((score, chunk))

    scored_chunks.sort(key=lambda item: item[0], reverse=True)

    top_chunks = []
    for score, chunk in scored_chunks[:TOP_K]:
        if score > 0:
            top_chunks.append(chunk)

    return top_chunks

def build_prompt(query, top_chunks):
    context = ""

    for chunk in top_chunks:
        context += f'Source: {chunk["chunk_id"]}\n'
        context += chunk["text"] + "\n\n"

    prompt = f"""
    You are a helpful assistant.
    Answer the user's question using only the context below.
    If the answer is not in the context, say "I do not know based on the provided documents."
    Keep the answer clear and short.
    At the end, mention the source chunk ids you used.


    Context: {context}
    Question: {query}
    Answer:
        """
    return prompt.strip()


def generate_answer(prompt):
    print("\nSending prompt to Ollama...\n")
    print(prompt)
    print("\nEnd of prompt.\n")

    response = requests.post(
        "http://127.0.0.1:11434/api/generate",
        json={
            "model": "llama3",
            "prompt": prompt,
            "stream": False,
        },
        timeout=120,
    )

    print("Received HTTP response.\n")

    response.raise_for_status()
    data = response.json()
    print(data)

    return data["response"].strip()


def main():
    documents = load_documents()
    chunks = chunk_documents(documents)
    print(f"Loaded {len(documents)} documents.")
    print(f"Created {len(chunks)} chunks.")

    # for chunk in chunks:
    #     print(chunk["chunk_id"])
    #     print(chunk["text"])
    #     print()

    query = input("Ask a question: ")
    top_chunks = retrieve_chunks(query, chunks)
    print("\nTop matching chunks:")
    for chunk in top_chunks:
        print(chunk["chunk_id"])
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