# RAG Learning Journey: Beginner to Advanced Agent

This repository is a practical learning project for understanding:

- Generative AI
- Retrieval-Augmented Generation (RAG)
- Semantic search with embeddings
- Agentic RAG systems with memory, routing, and guardrails

The project is built in 3 levels so the learning path is clear:

1. Beginner
2. Intermediate
3. Advanced

Everything here is designed as a hands-on progression, where each level builds on the previous one.

## Project Goal

The main goal of this repository is to learn how modern GenAI and RAG systems are built from scratch.

Instead of starting with heavy frameworks, this project focuses on understanding the core ideas clearly:

- how documents are loaded
- how text is chunked
- how retrieval works
- how prompts are built
- how a local LLM generates answers
- how guardrails reduce hallucinations
- how a real agent makes decisions step by step

## Project Structure

- [`src/beginner_agent.py`](src/beginner_agent.py)
- [`src/intermediate_agent.py`](src/intermediate_agent.py)
- [`src/advanced_agent.py`](src/advanced_agent.py)
- [`data/academy_docs`](data/academy_docs)
- [`data/engineering_kb`](data/engineering_kb)

## Level 1: Beginner RAG Assistant

The beginner project teaches the most basic RAG pipeline.

### What it does

- loads documents from a local folder
- splits documents into paragraph chunks
- retrieves relevant chunks using simple keyword overlap
- builds a prompt using retrieved context
- sends the prompt to a local LLM through Ollama
- returns a grounded answer
- avoids generation when no evidence is found

### What this teaches

- what RAG means
- document ingestion
- chunking
- simple retrieval
- prompt augmentation
- grounded answer generation
- why hallucinations happen when retrieval is weak

### File

- [`src/beginner_agent.py`](src/beginner_agent.py)

### Knowledge Base

- [`data/academy_docs`](data/academy_docs)

## Level 2: Intermediate Semantic RAG Assistant

The intermediate project improves retrieval from exact-word matching to meaning-based retrieval.

### What it does

- loads and chunks documents
- generates embeddings using `nomic-embed-text`
- stores chunk embeddings in a simple vector store
- retrieves semantically similar chunks using cosine similarity
- adds a small exact-match signal for better ranking
- generates grounded answers from retrieved evidence

### What this teaches

- what embeddings are
- how semantic search works
- why cosine similarity is used
- why exact-match signals still matter
- why hybrid retrieval is often better than only dense retrieval

### File

- [`src/intermediate_agent.py`](src/intermediate_agent.py)

### Knowledge Base

- [`data/academy_docs`](data/academy_docs)

## Level 3: Advanced Agentic RAG System

The advanced project turns the RAG assistant into a real multi-step agent.

### Use Case

An internal engineering knowledge agent that answers questions about:

- API guidelines
- pull request guidelines
- Git workflow
- onboarding
- incident response
- security and access

### What it does

- loads and chunks the engineering knowledge base
- builds a vector store with embeddings
- classifies the user question into a topic
- filters retrieval by topic metadata
- rewrites the user query for better retrieval
- uses conversation memory for follow-up questions
- retrieves relevant evidence
- checks whether the evidence is strong enough
- generates a grounded answer
- runs a grounding check on the final answer
- refuses unsupported or out-of-scope questions
- prints a decision trace for debugging

### What this teaches

- what makes a system agentic
- memory in multi-turn systems
- query rewriting
- topic routing
- metadata-based filtering
- evidence guardrails
- grounding checks
- refusal behavior
- debugging AI systems using decision traces

### File

- [`src/advanced_agent.py`](src/advanced_agent.py)

### Knowledge Base

- [`data/engineering_kb`](data/engineering_kb)

## Models Used

This project uses free local models through Ollama.

- `llama3` for generation
- `nomic-embed-text` for embeddings

## Requirements

Make sure you have:

- Python 3 installed
- Ollama installed
- the required Ollama models pulled locally

## Ollama Setup

Pull the required models:

```bash
ollama pull llama3
ollama pull nomic-embed-text
```

If needed, start the Ollama server:

```bash
ollama serve
```

## How to Run

### Beginner

```bash
python src/beginner_agent.py
```

### Intermediate

```bash
python src/intermediate_agent.py
```

### Advanced

```bash
python src/advanced_agent.py
```

## Example Questions

### Beginner / Intermediate

- `Which track is best for someone with basic Python but no machine learning background?`
- `What is the weekly time commitment for Builder Track?`
- `What is the refund policy?`

### Advanced

- `When should I use PATCH?`
- `What about full updates?`
- `What should a pull request include?`
- `What about testing?`
- `How often should incident updates be posted?`
- `How does Kubernetes autoscaling work?`

## Important Concepts Covered

- GenAI
- RAG
- document ingestion
- chunking
- keyword retrieval
- semantic retrieval
- embeddings
- cosine similarity
- hybrid retrieval ideas
- prompt engineering
- guardrails
- grounding
- agent memory
- topic routing
- refusal logic

## Edge Cases Handled

This project includes examples of handling:

- no relevant retrieval results
- weak evidence
- vague follow-up questions
- out-of-scope questions
- multi-turn conversational follow-ups
- grounded answer validation

## What Makes the Advanced Version a Real Agent

The advanced version is not just a one-shot chatbot.

It performs multiple decision steps:

1. classify the question
2. route to the right topic area
3. rewrite the query
4. retrieve evidence
5. validate evidence
6. answer only if grounded
7. refuse when evidence is weak
8. use memory for follow-up questions

That is why the advanced version can be described as an agentic RAG system.

## Interview-Friendly Summary

You can describe this project like this:

- Built a beginner RAG assistant using keyword retrieval and local LLM generation
- Upgraded it into a semantic RAG system using embeddings and cosine similarity
- Built an advanced agentic RAG system with topic routing, memory, query rewriting, guardrails, and grounding checks

## Future Improvements

Possible next improvements for this repository:

- BM25 retrieval
- reranking
- better citation formatting
- evaluation scripts
- structured output validation
- more robust prompt injection defenses
- UI or web app frontend

## Why This Repository Is Useful

This repository is useful for:

- learning RAG from scratch
- understanding the difference between RAG and agents
- practicing local GenAI development without paid APIs
- preparing strong interview project explanations
