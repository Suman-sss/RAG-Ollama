import math
import re
from pathlib import Path

import requests

DATA_FOLDER = Path("data/engineering_kb")
TOP_K = 3
EMBED_MODEL = "nomic-embed-text"
GEN_MODEL = "llama3"
MEMORY_TURNS = 3
MIN_SIMILARITY_SCORE = 0.45

SOURCE_TO_TOPIC = {
    "onboarding_guide.txt": "onboarding",
    "git_workflow.txt": "git",
    "pr_guidelines.txt": "pull_requests",
    "api_guidelines.txt": "api",
    "incident_response.txt": "incident",
    "security_access.txt": "security",
}


def tokenize(text):
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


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
                    "topic": SOURCE_TO_TOPIC[document["source"]],
                    "text": paragraph,
                }
            )

    return chunks


def get_embedding(text):
    text = text.strip()

    if not text:
        return None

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

    embeddings = data.get("embeddings", [])
    if not embeddings:
        return None

    return embeddings[0]


def generate_text(prompt):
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


def keyword_overlap_score(query, text):
    query_words = set(tokenize(query))
    text_words = set(tokenize(text))

    if not query_words:
        return 0.0

    return len(query_words.intersection(text_words)) / len(query_words)


def build_vector_store(chunks):
    vector_store = []

    for chunk in chunks:
        embedding = get_embedding(chunk["text"])
        vector_store.append(
            {
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "topic": chunk["topic"],
                "text": chunk["text"],
                "embedding": embedding,
            }
        )

    return vector_store


def format_memory(memory):
    if not memory:
        return "No previous conversation."

    lines = []
    for turn in memory[-MEMORY_TURNS:]:
        lines.append(f'User: {turn["user"]}')
        lines.append(f'Assistant: {turn["assistant"]}')

    return "\n".join(lines)


def rewrite_query(user_query, memory):
    memory_text = format_memory(memory)

    prompt = f"""
You are helping a retrieval system.
Rewrite the user's latest question into a short standalone search query.
Use conversation history only if it is clearly needed.
Do not change the topic.
Do not add new assumptions.
Do not answer the question.
Return only the rewritten search query with no explanation and no quotes.

Conversation history:
{memory_text}

Latest user question:
{user_query}

Rewritten search query:
"""

    rewritten_query = generate_text(prompt).strip()
    rewritten_query = rewritten_query.replace('"', "").strip()
    return rewritten_query


def classify_topic(user_query, memory):
    memory_text = format_memory(memory)

    prompt = f"""
You are classifying engineering support questions.
Choose exactly one topic from this list:

- onboarding
- git
- pull_requests
- api
- incident
- security
- unknown

Use conversation history only if clearly relevant.
Return only the topic label.

Conversation history:
{memory_text}

User question:
{user_query}

Topic:
"""

    topic = generate_text(prompt).strip().lower()
    topic = topic.replace('"', "").replace("'", "").strip()

    valid_topics = {
        "onboarding",
        "git",
        "pull_requests",
        "api",
        "incident",
        "security",
        "unknown",
    }

    if topic not in valid_topics:
        return "unknown"

    return topic


def filter_vector_store_by_topic(vector_store, topic):
    if topic == "unknown":
        return vector_store

    filtered_items = []

    for item in vector_store:
        if item["topic"] == topic:
            filtered_items.append(item)

    if not filtered_items:
        return vector_store

    return filtered_items


def retrieve_chunks(query, vector_store):
    query_embedding = get_embedding(query)

    if query_embedding is None:
        return []

    scored_chunks = []

    for item in vector_store:
        if item["embedding"] is None:
            continue

        semantic_score = cosine_similarity(query_embedding, item["embedding"])
        lexical_score = keyword_overlap_score(query, item["text"])
        final_score = (0.75 * semantic_score) + (0.25 * lexical_score)
        scored_chunks.append((final_score, item))

    scored_chunks.sort(reverse=True, key=lambda item: item[0])

    return scored_chunks[:TOP_K]


def retrieve_with_multiple_queries(user_query, rewritten_query, vector_store):
    original_results = retrieve_chunks(user_query, vector_store)
    rewritten_results = retrieve_chunks(rewritten_query, vector_store)

    fused_scores = {}
    chunk_lookup = {}

    for rank, (score, chunk) in enumerate(original_results, start=1):
        chunk_id = chunk["chunk_id"]
        chunk_lookup[chunk_id] = chunk
        fused_scores[chunk_id] = fused_scores.get(chunk_id, 0) + 1 / (10 + rank)

    for rank, (score, chunk) in enumerate(rewritten_results, start=1):
        chunk_id = chunk["chunk_id"]
        chunk_lookup[chunk_id] = chunk
        fused_scores[chunk_id] = fused_scores.get(chunk_id, 0) + 1 / (10 + rank)

    merged_results = []
    for chunk_id, fused_score in fused_scores.items():
        merged_results.append((fused_score, chunk_lookup[chunk_id]))

    merged_results.sort(reverse=True, key=lambda item: item[0])
    return merged_results[:TOP_K]


def has_strong_evidence(user_query, rewritten_query, retrieved_chunks):
    if not retrieved_chunks:
        return False

    top_score = retrieved_chunks[0][0]

    if top_score < 0.12:
        return False

    if not is_retrieval_coherent(user_query, rewritten_query, retrieved_chunks):
        return False

    return True


def build_answer_prompt(user_query, rewritten_query, retrieved_chunks, memory):
    memory_text = format_memory(memory)

    context = ""
    for score, chunk in retrieved_chunks:
        context += f'Source: {chunk["chunk_id"]}\n'
        context += f'Score: {score:.4f}\n'
        context += chunk["text"] + "\n\n"

    prompt = f"""
You are an internal engineering knowledge assistant.
Answer the user's question using only the retrieved context below.
If the answer is not supported by the context, say:
"I do not know based on the available engineering knowledge base."

Use the conversation history only when it matches the retrieved context.
Keep the answer clear and concise.
Do not mention score values.
Do not mention information that is not in the retrieved context.
Respond in exactly this format:
Answer: <short grounded answer>
Sources: <comma-separated exact chunk ids>

Conversation history:
{memory_text}

Rewritten retrieval query:
{rewritten_query}

Retrieved context:
{context}

User question:
{user_query}

Answer:
"""

    return prompt


def build_grounding_check_prompt(answer, retrieved_chunks):
    context = ""
    for score, chunk in retrieved_chunks:
        context += f'Source: {chunk["chunk_id"]}\n'
        context += chunk["text"] + "\n\n"

    prompt = f"""
You are checking whether an answer is fully supported by the provided context.
If the answer is supported, respond with only:
SUPPORTED

If the answer contains unsupported claims or goes beyond the context, respond with only:
UNSUPPORTED

Context:
{context}

Answer:
{answer}

Result:
"""

    return prompt


def is_answer_grounded(answer, retrieved_chunks):
    prompt = build_grounding_check_prompt(answer, retrieved_chunks)
    result = generate_text(prompt).strip().upper()
    return result == "SUPPORTED"


def normalize_answer(answer):
    answer = answer.strip()

    if not answer:
        return "I do not know based on the available engineering knowledge base."

    answer = answer.replace("Source chunk IDs:", "Sources:")
    answer = answer.replace("Source chunk ids used:", "Sources:")
    answer = answer.replace("Exact source chunk IDs used:", "Sources:")
    answer = answer.replace("Exact full source chunk ids used:", "Sources:")
    answer = answer.replace("Source IDs used:", "Sources:")
    answer = answer.replace("Source IDs used", "Sources")
    answer = answer.replace("Source:", "Sources:")
    answer = answer.replace("txt_chunk_", "")

    return answer


def answer_or_refuse(user_query, rewritten_query, retrieved_chunks, memory):
    trace = {
        "ambiguous_without_memory": False,
        "evidence_passed": False,
        "grounding_passed": False,
        "reason": "",
        "draft_answer": "",
    }

    if is_ambiguous_query(user_query) and not memory:
        trace["ambiguous_without_memory"] = True
        trace["reason"] = "Query was ambiguous and there was no prior memory."
        return (
            "Your question is ambiguous. Please mention the specific topic, such as PUT vs PATCH, pull requests, or Git workflow.",
            trace,
        )

    if not has_strong_evidence(user_query, rewritten_query, retrieved_chunks):
        trace["reason"] = "Retrieved evidence was not strong enough."
        return (
            "I do not know based on the available engineering knowledge base.",
            trace,
        )

    trace["evidence_passed"] = True

    prompt = build_answer_prompt(user_query, rewritten_query, retrieved_chunks, memory)
    answer = normalize_answer(generate_text(prompt))
    trace["draft_answer"] = answer

    if not is_answer_grounded(answer, retrieved_chunks):
        trace["reason"] = "Generated answer failed grounding check."
        return (
            "I do not know based on the available engineering knowledge base.",
            trace,
        )

    trace["grounding_passed"] = True
    trace["reason"] = "Answer passed all checks."
    return answer, trace


def is_ambiguous_query(user_query):
    ambiguous_phrases = [
        "what about",
        "and that",
        "this one",
        "that one",
        "those",
        "it",
        "partial updates",
    ]

    query_lower = user_query.lower().strip()

    for phrase in ambiguous_phrases:
        if query_lower == phrase or query_lower.startswith(phrase):
            return True

    return False


def is_retrieval_coherent(user_query, rewritten_query, retrieved_chunks):
    if not retrieved_chunks:
        return False

    user_words = set(user_query.lower().split())
    rewritten_words = set(rewritten_query.lower().split())

    for _, chunk in retrieved_chunks:
        chunk_words = set(chunk["text"].lower().split())

        if user_words.intersection(chunk_words):
            return True

        if rewritten_words.intersection(chunk_words):
            return True

    return False


def main():
    documents = load_documents()
    chunks = chunk_documents(documents)
    vector_store = build_vector_store(chunks)
    memory = []

    print(f"Loaded {len(documents)} documents.")
    print(f"Created {len(chunks)} chunks.")
    print(f"Built vector store with {len(vector_store)} embeddings.\n")

    print("Engineering Knowledge Agent is ready.")
    print("Type 'exit' to quit.\n")

    while True:
        user_query = input("Ask a question: ").strip()

        if user_query.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        predicted_topic = classify_topic(user_query, memory)
        filtered_vector_store = filter_vector_store_by_topic(vector_store, predicted_topic)
        rewritten_query = rewrite_query(user_query, memory)

        if not rewritten_query:
            rewritten_query = user_query

        retrieved_chunks = retrieve_with_multiple_queries(user_query, rewritten_query, filtered_vector_store)

        print(f"\nPredicted topic: {predicted_topic}")
        print(f"\nRewritten query: {rewritten_query}\n")
        print("Top retrieved chunks:\n")

        for score, chunk in retrieved_chunks:
            print(chunk["chunk_id"])
            print(f"Score: {score:.4f}")
            print(chunk["text"])
            print()

        answer, trace = answer_or_refuse(user_query, rewritten_query, retrieved_chunks, memory)

        print("Decision trace:")
        print(f"- Ambiguous without memory: {trace['ambiguous_without_memory']}")
        print(f"- Evidence passed: {trace['evidence_passed']}")
        print(f"- Grounding passed: {trace['grounding_passed']}")
        print(f"- Reason: {trace['reason']}")
        if trace["draft_answer"]:
            print(f"- Draft answer: {trace['draft_answer']}")
        print()

        print("Agent response:\n")
        print(answer)
        print()

        memory.append(
            {
                "user": user_query,
                "assistant": answer,
            }
        )


if __name__ == "__main__":
    main()
