# CiteWise: Agentic RAG Research Assistant

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://nikita-citewise.streamlit.app/)
[![Portfolio](https://img.shields.io/badge/Portfolio-Nikita_Ranshur-38BDF8?style=for-the-badge)](https://nikitaranshur98-stack.github.io/)

An AI research assistant that answers questions from **your own PDFs and live sources**, attaches a citation to every claim, and **verifies each claim against its source**. It remembers your conversations and lets you search your past research.

![Document question](docs/Screenshot%20-%20document.png)

## Features

| Feature | How it works |
|---|---|
| **Agent routing** | A LangChain agent searches your uploaded documents first, then falls back to Wikipedia, arXiv, or the web |
| **Structured answers** | Every answer is a validated Pydantic object: summary, claims, sources, confidence |
| **Claim verification** | A second LLM pass marks each claim supported, partial, or unsupported, judging only against the retrieved evidence |
| **Saved chat history** | Conversations are stored in SQLite and can be reopened with their verification badges |
| **Follow-up questions** | A follow-up is rewritten into a standalone question using the last 3 turns, then researched and verified like any other question |
| **Search past research** | Past answers are embedded in a separate Chroma collection, so you can find them by meaning |

## Architecture

```mermaid
flowchart TD
    U[User question] --> C[Condense follow-up using recent history]
    C --> A[LangChain agent]
    A --> D[document_search: Chroma vector store]
    A --> W[web_search]
    A --> R[arxiv_search]
    A --> K[wikipedia_search]
    D --> E[Evidence]
    W --> E
    R --> E
    K --> E
    E --> B[Structured Briefing: claims and sources]
    B --> V[Verifier LLM pass]
    V --> UI[Streamlit UI with verification badges]
    V --> S[(SQLite: chat history)]
    V --> H[(Chroma: past-research index)]
```

Documents and past answers live in **separate Chroma collections**, so an old AI answer can never be retrieved as source evidence for a new question.

## Tech stack

Python 3.12, LangChain 1.x, Google Gemini (chat and embeddings), Chroma, SQLite, Pydantic, Streamlit.

## Evaluation

All tests use one 19-page paper (the original RAG paper). Treat the numbers as directional.

**Retrieval (12 questions per set, top 5 results)**

| Test | Method | Hit@1 | Hit@5 | MRR |
|---|---|---|---|---|
| Page match | Vector only | 92% | 100% | 0.958 |
| Chunk match (harder) | Vector only | 75% | 100% | 0.875 |
| Chunk match (harder) | Hybrid (BM25 + vector) | 75% | 100% | 0.875 |

Hybrid search gave no measured gain on this document, so it is not used. A reranker was not built, because the top 4 chunks passed to the LLM already contained the right passage for every hard-set question.

**Full pipeline (6 questions, 13 claims)**

| Metric | Result |
|---|---|
| Correct tool routing | 6 / 6 |
| Claims supported | 12 / 13 (92%) |
| Claims partial / unsupported | 1 / 0 |
| Average time per question | about 12–20 s (varies with free-tier API limits) |

The one partial claim was a real error: the agent attributed a general statement about language models to RAG specifically, and the verifier caught it.

**Follow-up rewriting:** on 3 hand-written test cases, the rewriter resolved a vague reference ("the second claim"), completed an elliptical question, and left an unrelated question unchanged.

**Limitations:** small test sets; the verifier is an LLM, so faithfulness is an estimate; the past-research relevance cutoff was tuned on only a handful of chats; scanned (image-only) PDFs are not supported; free-tier API limits can slow responses.

## Run it locally

```bash
git clone https://github.com/nikitaranshur98-stack/citewise.git
cd citewise
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your Gemini API key (free from Google AI Studio), then:

```bash
streamlit run app.py
```

Upload a PDF in the sidebar, click **Add to knowledge base**, and ask a question.

## Project structure

```
src/
  ingest.py      load and chunk PDFs
  retriever.py   Chroma vector store and search
  tools.py       document, web, arXiv and Wikipedia tools
  schema.py      Pydantic models for the briefing
  agent.py       agent, prompts, structured output, question rewriting
  verify.py      claim verification
  history.py     SQLite chat storage
  memory.py      semantic search over past research
  demo.py        auto-indexing for the public demo
  retry.py       retry with backoff for API errors
app.py           Streamlit interface
demo_docs/       sample document for the demo
tests/           evaluation and test scripts
```

## Credits

The sample document is "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (Lewis et al., 2020), available at https://arxiv.org/abs/2005.11401.
