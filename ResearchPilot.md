# ResearchPilot: Evidence-Verified Multi-Paper Question-Answering System

> **Codebase Technical Breakdown & Engineering Specification**  
> *Status Labels Used:* `[Implemented]`, `[Inferred]`, `[Recommended]`

---

## 1. Project Overview

### Problem Statement
Standard Retrieval-Augmented Generation (RAG) pipelines for academic and scientific papers suffer from two critical flaws:
1. **Hallucination & Misattribution:** Large Language Models (LLMs) synthesize fluent answers but routinely cite passages that do not logically entail or support the asserted facts.
2. **Signal Dilution & Cross-Sentence Synthesis:** Document-level or large chunk-level retrieval causes Natural Language Inference (NLI) models to drown in extraneous context, failing to verify factual claims that require multi-sentence or joint-evidence reasoning.

**ResearchPilot** solves this by establishing a multi-stage, evidence-grounded QA engine where **every factual claim is extracted as an atomic unit and mathematically/logically verified against cited text passages** using a local NLI model before being surfaced to the user.

### Main Features & Functionalities
- **Structured Ingestion & Font-Aware Layout Extraction:** Extracts PDF content with section boundary awareness and font-size heuristics; maps text chunks strictly to physical pages.
- **Hybrid Retrieval with Reciprocal Rank Fusion (RRF):** Fuses sparse lexical search (PostgreSQL `tsvector` with English stemming) and dense semantic search (`pgvector` cosine similarity).
- **Automated Subject Extraction & Coreference Normalization:** Auto-detects the core system/subject name (e.g., `"ZJIT"`) at ingestion and applies deterministic grammatical pronoun rewriting (`"we lift"` $\to$ `"ZJIT lifts"`) to resolve third-person singular agreement for NLI inference.
- **Atomic Claim Generation & Post-Hoc Claim Decomposition:** Instructs the LLM to emit strictly atomic claims; optionally decomposes compound statements via a deterministic secondary LLM pass.
- **Two-Pass NLI Claim Verification & Joint Evidence Checking:** Tests individual citation entanglements as well as joint multi-citation premises using sentence-level cosine extraction.
- **Strict Consensus & Contradiction Detection:** Aggregates multi-passage verdicts without majority-vote smoothing (any contradiction triggers a `MIXED` or `CONTRADICTED` status).
- **Streaming UI & Background Verification:** Delivers real-time Server-Sent Events (SSE) token streaming for immediate answer readability, followed by asynchronous polling for verification badges (`VALID`, `FLAGGED`, `NO_CITATIONS`).
- **Head-to-Head Baseline Comparison & SciFact Benchmarking:** Compares against a naive RAG baseline and benchmarks the verifier on the external SciFact scientific claim dataset.

### Overall End-to-End Workflow
```
[User Query + Selected Papers]
       │
       ▼
1. Retrieval Engine:
   ├── Lexical Search (Postgres tsvector/ts_rank) [Top-50]
   └── Semantic Search (pgvector cosine <=> all-MiniLM-L6-v2) [Top-50]
       │
       ▼
2. Reciprocal Rank Fusion (RRF, k=60) ──> Top-K Labeled Evidence Pack ([E01], [E02]...)
       │
       ▼
3. LLM Synthesis (Groq Llama-3.3-70B-Versatile, Temp=0.2):
   └── Emits JSON: { "answer", "claims": [{"id", "text", "citations"}], "consensus", "uncertainties" }
       │
       ▼ (Optional)
4. Claim Decomposition (Batched LLM, Temp=0.0):
   └── Splits compound claims into atomic sub-claims (C01_a, C01_b)
       │
       ▼
5. Verification Engine:
   ├── Sentence Selection: Embeds chunk sentences; selects top 2-3 sentences closest to claim
   ├── Coreference Rewriting: Rewrites "We <verb>" -> "<Subject> <verb+s>"
   ├── Pass 1: Individual NLI evaluation (DeBERTa-v3-large) per cited chunk
   └── Pass 2: Joint NLI evaluation on combined citations for claims with >= 2 sources
       │
       ▼
6. Output Presentation:
   └── Final answer with color-coded claims (VALID = green, FLAGGED = amber), citations, and consensus.
```

---

## 2. Tech Stack & Technologies

| Technology | Version / Spec | Purpose in Project | Why this over alternatives (One-Line Justification) |
| :--- | :--- | :--- | :--- |
| **FastAPI** `[Implemented]` | `0.115.0` | Asynchronous backend API routes, dependency injection, and SSE streaming. | Native async support and built-in Pydantic integration eliminate boilerplate compared to Flask or Django. |
| **Uvicorn** `[Implemented]` | `0.30.6` | ASGI server hosting FastAPI. | Standard high-throughput ASGI production server optimized for asyncio event loops. |
| **PostgreSQL** `[Implemented]` | `16` (Docker) | Primary relational store for papers, sections, chunks, and query history. | Combines ACID relational paper metadata with integrated full-text and vector capabilities in a single database. |
| **pgvector** `[Implemented]` | `0.3.4` (pg16) | Native vector storage and IVFFlat cosine similarity search (`<=>`). | Eliminates the operational overhead of a dedicated vector database (Pinecone/Milvus) by co-locating embeddings with text. |
| **SQLAlchemy** `[Implemented]` | `2.0.35` | ORM modeling and transactional schema mapping. | Industry-standard Python ORM offering clean relational mappings and unified database session management. |
| **PyMuPDF (fitz)** `[Implemented]` | `1.24.10` | PDF page extraction, text coordinate reading, and font-size inspection. | Extracts raw text and bounding-box font metadata significantly faster than pypdf or pdfminer. |
| **Sentence-Transformers** `[Implemented]` | `3.1.1` | Local inference for query and chunk sentence vector embeddings. | Highly optimized PyTorch wrapper for HuggingFace transformer-based bi-encoders. |
| **Hugging Face Transformers** `[Implemented]` | `4.44.2` | Loading and running the cross-encoder DeBERTa NLI sequence classification model. | De facto standard ecosystem providing pre-trained checkpoint loading and tokenizer pipelines. |
| **PyTorch** `[Implemented]` | `2.4.1` | Tensor math, batched model evaluation, and GPU/CPU inference execution. | Universal machine learning runtime for running transformer encoders locally. |
| **Groq Cloud API** `[Implemented]` | `llama-3.3-70b-versatile` | Ultra-fast remote LLM generation for synthesis and subject extraction. | Delivers inference speeds exceeding 250 tokens/sec, preventing verification pipelines from timing out. |
| **Docker Compose** `[Implemented]` | `3.9` spec | Orchestrating the `pgvector/pgvector:pg16` database container. | Ensures 100% reproducible database environments with automated schema bootstrapping. |
| **Pytest** `[Implemented]` | `8.3.3` | Test suite execution for unit tests and route logic. | Python's standard testing framework featuring rich fixtures, parameterization, and mocking support. |
| **Vanilla JS / HTML / CSS** `[Implemented]` | Standard ES6+ | Single-page UI served directly via FastAPI StaticFiles. | Eliminates Node/npm build steps and webpack bloat while keeping the demo completely self-contained. |

---

## 3. AI/ML Models & Their Selection

### 1. LLM Generation: Llama-3.3-70B-Versatile (via Groq API) `[Implemented]`
- **Specific Role:** 
  1. *Answer Synthesis (`backend/llm/synthesis.py`):* Generates a coherent paragraph, structured atomic claims with citation tags, reported consensus, and uncertainties.
  2. *Subject Extraction (`backend/llm/paper_analysis.py`):* Extracts the paper's novel system name from the title and abstract snippet at ingestion time.
  3. *Claim Decomposition (`backend/llm/decomposition.py`):* Splits compound sentences into atomic sub-claims.
  4. *Baseline RAG (`backend/llm/baseline.py`):* Generates standard unverified answers.
- **Why this model over alternatives:** Delivers near-GPT-4-class reasoning and strict JSON schema adherence at open-weights cost with industry-leading inference throughput via Groq LPU hardware.
- **Configuration & Parameters:**
  - Synthesis: `max_tokens=2500`, `temperature=0.2`.
  - Decomposition: `max_tokens=1500`, `temperature=0.0`.
  - Subject Extraction: `max_tokens=200`, `temperature=0.0`.
  - Rate-limit handling: `MAX_RETRIES=3` with dynamic regex parsing of `try again in Xs` in Groq HTTP 429 errors.

### 2. Dense Semantic Embeddings: `sentence-transformers/all-MiniLM-L6-v2` `[Implemented]`
- **Specific Role:** 
  1. Generates 384-dimensional dense vectors for all ingested chunks in `chunks.embedding`.
  2. Embeds incoming query strings for pgvector cosine retrieval (`<=>`).
  3. Embeds individual sentences within chunks to compute cosine similarity against claims during sentence-level evidence extraction (`backend/nlp/sentence_selection.py`).
- **Why this model over alternatives:** Operates at 5x the speed of 768-dim models while retaining 99% of retrieval quality, enabling fast CPU-based chunk encoding and real-time sentence selection.
- **Configuration & Parameters:**
  - Dimension: 384 (strictly enforced in `schema.sql`: `vector(384)`).
  - Normalization: `normalize_embeddings=True` (ensures dot-product equals cosine similarity).
  - Batch size: 32 during ingestion.

### 3. Natural Language Inference (NLI): `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` `[Implemented]`
- **Specific Role:** Evaluates whether an evidence premise *entails*, *contradicts*, or is *neutral* toward a generated claim in `backend/nlp/nli.py`.
- **Why this model over alternatives:** Fine-tuned on adversarial fact-verification benchmarks (FEVER and ANLI) rather than general sentence pairs, preventing false neutral classifications on scientific assertions.
- **Configuration & Parameters:**
  - Tokenizer length: `max_length=512`, `truncation=True`, `padding=True`.
  - Output handling: Dynamic label mapping via `model.config.id2label` (prevents label mismatch bugs).
  - Decision threshold: `CONFIDENCE_THRESHOLD = 0.55` (downgrades low-confidence predictions to `neutral`).
  - History/Evolution: Upgraded in **Fix 3** from `cross-encoder/nli-deberta-v3-base` (+26.9 percentage points citation validity improvement from baseline configuration).

### Model Interaction Graph
```
[User Query] ──> all-MiniLM-L6-v2 (embed query) ──> pgvector Cosine Search
                                                          │
                                                    Top-K Chunks
                                                          │
                                                          ▼
               Groq Llama-3.3-70B ◄── Evidence Pack ([E01]..[E08])
                       │
       ┌───────────────┴───────────────┐
       ▼                               ▼
[Synthesized Answer]         [Raw Factual Claims]
                                       │
                                       ▼ (Optional)
                             Groq Llama-3.3-70B (Decomposition)
                                       │
                                       ▼
                             [Atomic Claims (C01, C02)]
                                       │
      ┌────────────────────────────────┼────────────────────────────────┐
      ▼                                ▼                                ▼
all-MiniLM-L6-v2            Regex Coreference Normalizer     DeBERTa-v3-large NLI
(Embed & Rank Sentences)   ("We lift" -> "ZJIT lifts")       (Evaluates Support)
      │                                │                                │
      └────────────────────────────────┴────────────────────────────────┘
                                       │
                                       ▼
                       [VALID / FLAGGED Verification Badges]
```

---

## 4. Architecture & Key Technical Decisions

### High-Level Architecture
ResearchPilot follows a layered **Decoupled Verification Architecture**:
1. **Ingestion Layer:** Parses PDFs, extracts sections by font dominance, chunks text per page, generates embeddings, extracts subject names, and stores data in PostgreSQL.
2. **Retrieval Layer:** Parallel lexical and semantic query execution fused via Reciprocal Rank Fusion.
3. **Generation Layer:** Prompts the LLM with a strict evidence pack under atomic constraints.
4. **Verification Layer:** Sentence extraction $\to$ coreference normalization $\to$ two-pass NLI classification $\to$ consensus aggregation.
5. **Presentation Layer:** FastAPI SSE streaming + asynchronous polling endpoint.

### Top 7 Architectural & Engineering Decisions

#### Decision 1: Per-Page Chunk Partitioning with Section-Bounded Windows
- **Decision:** Chunks are created within sections and broken down strictly per physical PDF page (`backend/ingestion/chunker.py`), using 180-word windows with 40-word overlap.
- **Why:** In research QA, citing the correct page number (e.g., `[E02] Paper A, p. 10`) is essential. Chunking across page boundaries breaks provenance.
- **Empirical Validation:** Increasing chunk size from 180 to 250 words caused citation validity to regress from 76.3% to 70.2% because larger chunks diluted sentence selection candidates.

#### Decision 2: Hybrid Search via Reciprocal Rank Fusion (RRF, $k=60$)
- **Decision:** Merges PostgreSQL lexical `ts_rank` and `pgvector` cosine similarity using rank positions:
  $$\text{RRF Score} = \sum_{m \in \{\text{lexical}, \text{semantic}\}} \frac{1}{60 + \text{rank}_m}$$
- **Why:** Raw `ts_rank` scores and cosine similarities operate on fundamentally incompatible distributions and scales. RRF avoids brittle score calibration while boosting documents that perform well in both modalities.

#### Decision 3: Sentence-Level Evidence Extraction Before NLI
- **Decision:** Rather than feeding a full 180-word chunk to the NLI model, the system splits chunks into sentences, embeds them, and extracts the top 2-3 sentences most similar to the claim (`backend/nlp/sentence_selection.py`).
- **Why:** NLI cross-encoders are trained on short sentence pairs. Feeding entire chunks caused the model to output 99.8%+ `neutral` confidence on supporting chunks due to signal dilution.
- **Edge-Case Handling:** Excludes boundary fragments (sentences beginning with lowercase letters created by chunk cutoffs) which caused false negations.

#### Decision 4: Deterministic Pronoun & Subject-Verb Coreference Rewriting
- **Decision:** System detects the paper's subject name at ingestion (e.g., `"ZJIT"`) and rewrites self-referential pronouns (`"We lift"` $\to$ `"ZJIT lifts"`) using grammatical conjugation rules (`backend/nlp/nli.py`).
- **Why:** General-purpose NLI models cannot infer that academic "we" refers to the specific system named in the query. In empirical tests, this rewrite shifted entailment logits from $-0.59$ (`neutral` won) to $+4.02$ (`entailment` won decisively).

#### Decision 5: Two-Pass Joint Citation Verification
- **Decision:** Claims citing $\ge 2$ evidence passages undergo an individual check (Pass 1) and a concatenated joint check (Pass 2) on the combined sentences.
- **Why:** LLMs frequently synthesize compound claims that combine facts from two different paragraphs. Neither paragraph entails the claim alone, leading to false `FLAGGED` verdicts.

#### Decision 6: Empirical Rejection of Temperature 0.0 for Synthesis
- **Decision:** Maintained synthesis temperature at $0.2$ after testing temperature $0.0$.
- **Why:** A/B testing revealed that temperature $0.0$ resulted in a 9-point regression (69.0% vs 78.2% validity). Determinism caused the LLM to settle on non-verifiable sentence structures; determinism did not correlate with verifiability.

#### Decision 7: Two-Phase Streaming and Background Asynchronous Verification
- **Decision:** Answer tokens are streamed immediately to the user via SSE (`/answer/stream`). Verification runs as a background task, with the client polling `/answer/verify/{query_id}`.
- **Why:** Heavy DeBERTa transformer passes take 5–15 seconds on CPU. Streaming text first guarantees perceived latency under 1 second without sacrificing deep verification.

---

## 5. Core Implementation

### Important Modules, Files & Functions

| File / Module | Key Class / Function | One/Two Line Description |
| :--- | :--- | :--- |
| `backend/ingestion/pdf_parser.py` | `parse_pdf()`, `_guess_title_by_font_size()` | Parses PDF pages and infers title by finding the largest font on Page 1 while filtering out margin watermarks (e.g. arXiv IDs). |
| `backend/ingestion/structure.py` | `detect_sections()` | Detects academic paper sections by comparing line font sizes to page body size and regex-matching standard section headers. |
| `backend/ingestion/chunker.py` | `chunk_paper()` | Generates 180-word rolling chunks strictly partitioned by section and physical page. |
| `backend/nlp/embeddings.py` | `get_embedding_model()`, `embed_texts()` | Singleton LRU-cached wrapper around `all-MiniLM-L6-v2` performing batched normalization. |
| `backend/nlp/sentence_selection.py` | `select_relevant_sentences()` | Splits chunks into clean sentences and selects the top $N$ sentences closest in cosine distance to the claim. |
| `backend/nlp/nli.py` | `check_entailment_batch()`, `resolve_self_references()` | Runs DeBERTa classification with dynamic label mapping and grammatical pronoun resolution. |
| `backend/retrieval/hybrid.py` | `hybrid_search()` | Runs parallel lexical and semantic database queries and combines them via RRF ($k=60$). |
| `backend/llm/synthesis.py` | `synthesize_answer()`, `stream_synthesize_answer()` | Constructs labeled evidence packs (`[E01]`) and enforces structured JSON generation with atomic claim constraints. |
| `backend/llm/decomposition.py` | `decompose_claims()` | Batched LLM transformation that unpacks compound claims into atomic sub-facts with citation inheritance. |
| `backend/verification/citation_verification.py` | `verify_claims()` | Coordinates Pass 1 (individual) and Pass 2 (joint) NLI checks to assign `VALID`, `FLAGGED`, or `NO_CITATIONS`. |
| `backend/verification/consensus.py` | `compute_consensus()` | Aggregates verdicts into `SUPPORTED`, `MIXED`, or `CONTRADICTED` with a $0.55$ confidence floor. |
| `backend/api/routes/answer.py` | `get_answer()`, `stream_answer()` | Orchestrates end-to-end QA, streaming SSE responses, and query history persistence. |

---

## 6. Testing & Evaluation (HIGH PRIORITY)

### Testing Implementation `[Implemented]`
- **Framework:** `pytest 8.3.3` with `unittest.mock` and FastAPI's `TestClient`.
- **Unit Tests (`tests/test_decomposition.py`):**
  - Tested with mocked LLM responses (`call_grok` patched).
  - Tests zero-claims edge case (returns empty list without calling LLM).
  - Tests atomic preservation (already-atomic claims return unchanged with `parent_claim_id=None`).
  - Tests 1-to-2 and 1-to-3 decomposition (verifies sequential suffixes `_a`, `_b`, `_c` and parent linkage).
  - Tests citation inheritance (sub-claims properly retain parent citation labels).
  - Tests batching efficiency (7 claims trigger exactly 1 batched LLM call).
  - Tests graceful fallback (falls back to original claims if LLM returns invalid JSON).
- **Integration Tests (`tests/test_history.py`):**
  - Mocks database sessions to verify query history saving, filtering, and retrieval endpoints.
  - Tests database import cleanliness via `/health` endpoint checks.

### AI/ML Evaluation & Benchmarking `[Implemented]`

#### 1. Internal Comparative Evaluation (`evaluation/run_evaluation.py`)
Compares the full architecture against `backend/llm/baseline.py` (naive RAG: semantic search $\to$ top-8 chunks $\to$ unconstrained LLM) on 5 domain questions:
1. **Keyword Recall:** Proxy for factual completeness (measures expected technical terms like `"SSA"`, `"PatchPoint"`, `"side-exit"`).
2. **Latency:** Measures wall-clock execution time (full architecture averages 20–80s due to local transformer NLI vs baseline 10–25s).
3. **Citation Health:** Fraction of claims proven valid by NLI. Baseline scores **0%** because it structurally lacks verification capability.

#### 2. External Benchmark: SciFact (`evaluation/scifact_benchmark.py`)
Evaluates the core verification module against the **SciFact** scientific claim verification benchmark (100-pair random subset of the development set, evaluated on CPU):
- **Precision (SUPPORT): 100.0%** — The model endorsed zero refuted claims as supported.
- **Accuracy: 58.0%** — Lower accuracy reflects 40% abstentions (`neutral` / `NOT_ENOUGH_INFO`) on incomplete evidence.
- **Decisive Accuracy: 96.7%** — On claims where the verifier committed to a non-neutral stance (60 pairs), it achieved 96.7% accuracy.
- **Recall (SUPPORT): 46.3%** — Confirms that the system is conservatively tuned to minimize false positives at the expense of recall.

#### 3. Empirical Accuracy Progression (A/B Test History)
```
Baseline (Initial Prototype)                    : 50.0% Citation Validity
  ├── + Fix 1 (Joint Multi-Citation Checking)   : ~64.0%
  ├── + Fix 2 (Atomic Prompting + max_tokens)   : ~74.0%
  ├── - Reverted (Temperature 0.0 Test)         : 69.0% (9-point regression)
  ├── - Reverted (250-Word Chunk Test)          : 70.2% (6-point regression)
  └── + Fix 3 (DeBERTa-v3-large-mnli-fever)     : 76.9% Citation Validity (+26.9% gain)
```

### Testing & Evaluation Gaps `[Recommended]`
- **Evaluation Gaps:** The internal benchmark relies on a 5-question test set and keyword matching. It lacks automated RAG metrics (Ragas, TruLens, or ARES for Context Recall and Answer Faithfulness).
- **Test Suite Gaps:** Lack of automated end-to-end integration tests running against a real test `pgvector` container in CI.
- **Recommended Improvements:**
  1. Implement automated evaluation using the Ragas framework for Faithfulness and Context Relevance.
  2. Add synthetic claim generation to stress-test adversarial negation detection.
  3. Introduce pre-commit integration tests utilizing `testcontainers-python` to spin up a transient PostgreSQL/pgvector instance.

---

## 7. Deployment & Production Readiness

### Architecture & Infrastructure
- **Containerization:** `docker-compose.yml` configures `pgvector/pgvector:pg16` exposed on port `5433` with persistent volume `pgdata`.
- **Environment Management:** Driven by `.env` (`GROQ_API_KEY`, `GROQ_MODEL`, `EMBEDDING_MODEL`, `NLI_MODEL`).
- **Static Assets:** FastAPI directly mounts the `frontend/` directory via Starlette `StaticFiles`.

### Production Readiness Assessment

| Area | Status | Current Implementation | Production Gap / Risk |
| :--- | :--- | :--- | :--- |
| **Worker Concurrency** | `[Implemented]` | Single Uvicorn process | PyTorch NLI execution in the event loop blocks CPU threads; requires Celery/Redis task workers. |
| **State Management** | `[Implemented]` | In-memory dict `VERIFICATION_TASKS` | Task status is lost if the backend restarts; should be stored in Redis. |
| **Database Scaling** | `[Implemented]` | PostgreSQL with IVFFlat index | IVFFlat needs rebuilding after substantial data ingestion; HNSW index is recommended for larger datasets. |
| **Rate Limiting** | `[Implemented]` | Groq regex wait-time parser | Only handles outgoing LLM limits; lacks incoming rate limiting on `/ingest` and `/answer`. |
| **Security** | `[Implemented]` | Extension whitelist for `.pdf` | Lacks file magic byte checks, virus scanning, and upload file size limits. |

---

## 8. Limitations & Recommended Improvements

### Known Limitations `[Implemented]`
1. **Conservative Verification Bias:** SciFact recall for `SUPPORT` is 46.3% because the verifier abstains (`neutral`) when context is subtly incomplete.
2. **LLM Phrasing Non-Determinism:** Citation validity exhibits 10–15% run-to-run variance across runs due to LLM sentence phrasing variations.
3. **Multi-Paper Coreference Ambiguity:** Pronoun resolution (`"we"` $\to$ Subject Name) is disabled for multi-paper queries to prevent false attributions across authors.
4. **Substring Entity Resolution:** `backend/retrieval/entity_resolution.py` relies on basic substring matching rather than full phonetic or alias-based matching.

### Recommended Architectural Roadmap `[Recommended]`
1. **Asynchronous Celery Architecture:** Decouple heavy DeBERTa PyTorch verification into dedicated GPU-enabled worker queues.
2. **Fine-Tuning Domain-Specific NLI:** Fine-tune DeBERTa directly on scientific datasets (SciFact + BioASQ) to eliminate heuristic pronoun rewriting.
3. **Vector Index Migration to HNSW:** Replace IVFFlat with HNSW (`vector_cosine_ops`) in `schema.sql` to avoid needing post-ingestion `REINDEX` commands.
4. **Cross-Document Coreference:** Integrate modern LLM-based entity-linking passes specifically for multi-paper comparison questions.

---

## 9. Interview Preparation

### 1. 60–90 Second Elevator Pitch
> *"ResearchPilot is an evidence-verified question-answering system designed for scientific research papers. The core problem it addresses is that traditional RAG systems hallucinate citations—an LLM generates an answer and cites a passage that sounds relevant, but doesn't actually support the claim.*
>
> *To fix this, ResearchPilot treats retrieval, generation, and verification as distinct concerns. We ingest PDFs with font-aware section extraction, chunk them per page, and use hybrid retrieval fusing PostgreSQL full-text search with pgvector semantic search via Reciprocal Rank Fusion.*
>
> *We then prompt an LLM to generate atomic, single-fact claims citing specific passages. Next, our verification engine extracts the most relevant sentences, normalizes academic pronouns, and evaluates every claim using a local DeBERTa NLI model trained on adversarial fact verification. We also perform joint-evidence verification for multi-citation claims.*
>
> *Through empirical A/B testing—including tuning chunk sizes, prompt constraints, and model architectures—we increased citation validity from 50% to approximately 77%, and validated the verifier on the external SciFact benchmark with 100% precision on supported claims."*

### 2. Top 12 Technical Interview Questions & Answers

#### Q1: Why did you build a hybrid retrieval system instead of using pure vector search?
**Answer:** Pure semantic search fails on scientific technicalities—exact acronyms, dataset variants, and model names like `"BLEU-4"` or `"RoBERTa"` can get buried in vector space. Postgres `tsvector` with English stemming handles exact lexical matches, while `pgvector` handles conceptual queries. Fusing them with Reciprocal Rank Fusion ($k=60$) gives us the best of both worlds without needing to normalize disparate raw scores.

#### Q2: What is the purpose of Reciprocal Rank Fusion (RRF), and why not weighted score averaging?
**Answer:** `ts_rank` produces unbounded frequency-based scores, whereas vector search outputs cosine distances bounded between 0 and 2. Because their score distributions are completely different, direct linear combination ($\alpha S_1 + \beta S_2$) requires constant re-tuning. RRF relies exclusively on positional rank order ($1 / (60 + \text{rank})$), rewarding items that rank consistently high across both lists.

#### Q3: Why did your initial NLI verification implementation fail, and how did you diagnose it?
**Answer:** Chunks were ~180 words, but NLI models are pre-trained on short sentence pairs. Feeding entire chunks diluted the premise signal, causing DeBERTa to predict `neutral` with >99% confidence even on exact matches. We diagnosed this via `diagnose_nli.py` and solved it by adding a sentence-selection step: we split the chunk, embed sentences using `all-MiniLM-L6-v2`, and extract only the top 2–3 sentences closest to the claim.

#### Q4: What is the "coreference resolution issue" you encountered in scientific papers?
**Answer:** Academic authors write in the first person (e.g., *"We lift local variables into SSA values"*), while user claims name the system (*"ZJIT lifts locals into SSA"*). General NLI models cannot bridge this link and output `neutral`. We built a pronoun resolver that substitutes *"We"* with the paper's extracted subject name and handles third-person singular grammatical conjugation, shifting entailment logits from $-0.59$ to $+4.02$.

#### Q5: Explain the difference between Pass 1 and Pass 2 in your citation verification.
**Answer:** Pass 1 checks each cited chunk individually against the claim. However, LLMs often synthesize claims that combine facts from two different passages (e.g., Passage A says system X uses technique Y; Passage B says technique Y reduces memory). Pass 2 concatenates multi-citation evidence into a single joint premise and checks it with a larger sentence selection window ($N=4$).

#### Q6: Why did you revert temperature 0.0 back to 0.2?
**Answer:** We hypothesized that temperature $0.0$ would increase determinism and improve citation validity. However, multi-run testing showed a 9-point regression (69.0% vs 78.2%). Determinism caused the model to lock into rigid, compound phrasing that proved harder for the NLI model to verify. Deterministic output does not guarantee verifiable output.

#### Q7: Why did increasing chunk size from 180 to 250 words hurt performance?
**Answer:** We hypothesized that 250 words would keep compound facts intact. In practice, validity dropped from 76.3% to 70.2%. Larger chunks introduced more distractor sentences into the candidate pool, degrading the precision of the sentence-selection step.

#### Q8: How did you select your NLI model, and why did you upgrade to DeBERTa-v3-large?
**Answer:** We originally used `cross-encoder/nli-deberta-v3-base`. We upgraded in Fix 3 to `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`. This model was specifically trained on FEVER (fact extraction and verification) and ANLI (adversarial NLI), making it significantly better at evaluating evidence support in technical contexts.

#### Q9: How do you handle Groq API rate limits during heavy evaluation runs?
**Answer:** In `backend/llm/grok_client.py`, we implemented centralized retry logic with exponential backoff that uses a regex (`try again in ([\d.]+)s`) to parse the exact wait time returned in Groq's 429 response body, ensuring we retry precisely when quota resets.

#### Q10: How does the system handle multi-paper comparison questions?
**Answer:** Retrieved chunks are tagged with their source paper titles in the evidence pack: `[E01] (Paper: "ZJIT", page 4)`. We prompt the LLM to explicitly compare both papers. For verification, we disable global pronoun substitution to prevent attributing one author's claim to another paper.

#### Q11: Explain your SciFact benchmark results and what an accuracy of 58% means.
**Answer:** SciFact gold labels are binary (`SUPPORT` vs `REFUTE`). Our verifier operates in a ternary space (`SUPPORT`, `REFUTE`, `NEUTRAL`). On 40 of 100 pairs, the verifier abstained with `neutral` due to incomplete context, which SciFact counts as incorrect. However, on decisive predictions, accuracy was 96.7%, and precision on `SUPPORT` was 100% with 0 false endorsements. The verifier prioritizes precision over recall.

#### Q12: How is the database schema optimized for this workload?
**Answer:** `chunks` includes a PostgreSQL trigger that maintains an up-to-date `tsvector` on `text` with a GIN index. For vector search, we use an IVFFlat index with cosine operator class (`vector_cosine_ops`, 100 lists). Foreign keys use cascading deletes to clean up child chunks and sections when a paper is removed.

---

### 3. Challenging Follow-up Questions for Technical Interviews
- *Why did you pick IVFFlat instead of HNSW in pgvector?*
  **Answer:** IVFFlat has lower index build memory and smaller footprint for small-to-medium corpora. However, for a production corpus with dynamic inserts, HNSW is superior because IVFFlat quality degrades if queried before data clustering stabilizes (`ANALYZE`).
- *How would you prevent NLI inference from blocking your web server?*
  **Answer:** Move NLI verification into a Celery task queue powered by Redis, deploying workers on GPU instances while FastAPI handles only I/O routing.
- *How does your claim decomposition avoid hallucinating facts?*
  **Answer:** We run decomposition with temperature 0.0 and prompt rules forbidding outside knowledge. In unit tests, we verify that sub-claims strictly inherit parent citations and fall back to the original claim if parsing fails.

---

### 4. Technical Concepts & Terminology Glossary
- **RRF (Reciprocal Rank Fusion):** An algorithm that merges multiple ranked search result lists by summing reciprocal rank positions.
- **NLI (Natural Language Inference):** The NLP task of determining whether a premise hypothesis relationship is Entailment, Contradiction, or Neutral.
- **Bi-Encoder vs Cross-Encoder:** Bi-encoders (like MiniLM) embed sentences independently for fast vector search; cross-encoders (like DeBERTa NLI) process sentence pairs together with full cross-attention for deep semantic verification.
- **IVFFlat:** Inverted file with flat quantization index for vector similarity search, clustering vectors into Voronoi cells.
- **GIN Index:** Generalized Inverted Index in PostgreSQL used to index composite items like `tsvector` document tokens.
- **Coreference Resolution:** The task of determining when different expressions in text (e.g., "we", "the authors", "ZJIT") refer to the same real-world entity.
- **Atomic Claim:** A proposition expressing a single verifiable fact that cannot be divided further without losing semantic meaning.
- **SciFact:** A scientific benchmark evaluating automated systems on fact-checking claims against research abstracts.
