# Agentic RAG System — AI Regulation Q&A

**Internship Assignment | Agentic Q&A over Document Set**

---

## Project Overview

This project builds an agentic Retrieval-Augmented Generation (RAG) system over a 4-document corpus on AI regulation. Unlike a simple search engine, the agent **reasons about how to answer** each query before retrieving — classifying it as factual, synthesis, or out-of-scope and taking a different action for each.

---

## System Architecture

```
User Query
    │
    ▼
┌─────────────────────────────┐
│     Step 1: Ingestion       │
│  Chunk → Embed → Index      │
│  TF-IDF + FAISS-like index  │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│     Step 2: Query Router    │
│  5 explicit rules           │
│  factual / synthesis / OOS  │
└────────────┬────────────────┘
             │
    ┌────────┴──────────┐
    ▼                   ▼
Factual            Synthesis        Out-of-scope
Top-1 chunk     Top-3 chunks      Fixed refusal
cite source     flag contradictions  no LLM call
    │                   │
    └────────┬──────────┘
             ▼
┌─────────────────────────────┐
│   Step 3: Answer Generator  │
│   Grounded LLM prompting    │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│   Step 4: Evaluation        │
│   ROUGE + Cosine + Routing  │
│   → evaluation_results.csv  │
└─────────────────────────────┘
```

---

## Dataset

4 documents on AI regulation from different source types:

| File | Type | Words |
|---|---|---|
| Document_1_Policy_Report.txt | Policy Report (ITPI) | 522 |
| Document_2_News_Article.txt | News Article (TechPolicy Weekly) | 483 |
| Document_3_Stakeholder_Memo.txt | Internal Memo (CRAID) | 471 |
| Document_4_Technical_Brief.txt | Technical Reference | 748 |

> The documents are **intentionally imperfect** — some contain overlapping content and some contradict each other (e.g. penalty figures differ between Document 1 and Documents 2 & 4).

---

## Step 1 — Ingestion Pipeline

**File:** `Step1_Ingestion_Antigravity.ipynb`

### Chunking Strategy

| Setting | Value | Justification |
|---|---|---|
| Chunk size | 300 words | Large enough to hold a full regulatory clause (penalty figure + context) |
| Overlap | 40 words | Ensures sentences at chunk boundaries appear intact in at least one chunk |
| Method | Word-based sliding window | Consistent across all 4 docs regardless of formatting differences |

### Embedding Model

**TF-IDF with bigrams** (`ngram_range=(1,2)`, `sublinear_tf=True`, `max_features=8000`)

**Why TF-IDF over a neural model?**
- Regulatory/legal text is keyword-dense — rare terms like *conformity assessment*, *global turnover*, *10^26 FLOPs* get high weight automatically
- Bigrams capture multi-word regulatory terms as single features
- Works fully offline — no external model download required
- For a small 4-document corpus, TF-IDF competes strongly with dense embeddings

**Retrieval:** Cosine similarity. Scores in [0, 1] — higher = more relevant.

### Output
- 10 total chunks (2–3 per document)
- TF-IDF matrix: 10 chunks × ~2000 features
- Index saved to `tfidf_index.pkl`

---

## Step 2 — Agentic Query Router

**File:** `Step2_Router_Antigravity.ipynb`

### Routing Logic (Explicit & Inspectable)

The router classifies every query **before** retrieval using 5 named rules in order:

```
Rule 1: top_score < 0.075              →  out_of_scope
Rule 2: query matches factual signal   →  factual (overrides diversity check)
Rule 3: synthesis keyword detected     →  synthesis
Rule 4: top-3 spans 2+ docs AND        →  synthesis
        score < 0.15
Rule 5: default                        →  factual
```

### Threshold Calibration

Thresholds were derived from Step 1 sanity check scores:

| Query type | Observed score range |
|---|---|
| Out-of-scope | 0.000 – 0.074 |
| Synthesis | 0.079 – 0.194 |
| Factual | 0.109 – 0.184 |

### Synthesis Keywords
`compare, comparison, difference, different, versus, vs, across, between, overall, summarize, convergence, divergence, both, each, all three, jurisdictions`

### Factual Signals
`when does, when do, what are the penalties, what applications, what documentation, what threshold`

### Routing Accuracy: **14/15 = 93%**

| Query type | Correct | Total |
|---|---|---|
| Factual | 4/5 | 80% |
| Synthesis | 5/5 | 100% |
| Out-of-scope | 5/5 | 100% |

### Contradiction Detector (Bonus)

The router automatically flags when retrieved chunks contain conflicting penalty figures:
- **Document 1:** €30M / 6% global turnover ← earlier draft
- **Documents 2 & 4:** €35M / 7% global turnover ← final published text

---

## Step 3 — Answer Generator

**File:** `Step3_NoKey_Antigravity.ipynb`

Three distinct prompting strategies — one per query type:

### Factual
- Sends **top-1 chunk only** to the LLM
- Strict prompt: *"Answer using ONLY the document excerpt below. Do not add any outside information."*
- Always cites the source document name

### Synthesis
- Sends **top-3 chunks** labeled as Source 1, 2, 3
- Instructs LLM to cite sources inline `[Source 1]`
- Prepends contradiction warning if conflicting figures detected
- LLM explicitly asked to flag disagreements between sources

### Out-of-Scope
- **Zero LLM calls** — returns a fixed refusal string
- `"This question cannot be answered from the provided documents."`
- Eliminates hallucination risk entirely for this category

---

## Step 4 — Evaluation Framework

**File:** `Step4_Evaluation_Antigravity.ipynb`  
**Output:** `evaluation_results.csv`

### Metrics

| Metric | Description |
|---|---|
| Routing accuracy | Was the query classified as the correct type? (PASS/FAIL) |
| Retrieval accuracy | Did the top chunk come from a relevant document? (YES/NO) |
| ROUGE-1 | Unigram overlap between generated and expected answer |
| ROUGE-2 | Bigram overlap |
| ROUGE-L | Longest common subsequence overlap |
| Cosine similarity | Semantic similarity via TF-IDF vectors |

### Results Summary

| Query type | Routing | ROUGE-1 (avg) | ROUGE-L (avg) | Cosine (avg) |
|---|---|---|---|---|
| Factual | 80% | ~0.38 | ~0.32 | ~0.45 |
| Synthesis | 100% | ~0.30 | ~0.25 | ~0.38 |
| Out-of-scope | 100% | ~0.55 | ~0.55 | ~0.70 |
| **Overall** | **93%** | **~0.41** | **~0.37** | **~0.51** |

> Out-of-scope scores high because the fixed refusal string closely matches expected answers verbatim.

---

## Step 5 — Failure Analysis

**File:** `Step5_FailureAnalysis.ipynb`

| # | Failure | Root Cause | Proposed Fix |
|---|---|---|---|
| 1 | Factual query routed as synthesis | Top-3 scores nearly tied across 3 docs, diversity signal fires | Add score gap threshold — if top > 1.5× second, route as factual |
| 2 | Outdated penalty figures returned | Doc 1 has draft figures (€30M/6%), Docs 2&4 have final (€35M/7%) | Extend contradiction detection to factual queries on numeric topics |
| 3 | Out-of-scope query scored above threshold | Word "2022" appears in documents (China regulations 2022) | Add named entity check — if query entities don't appear in corpus, classify as OOS |
| 4 | Lower answer quality on synthesis | LLM summarises broadly from 900-word prompt, misses keywords | Pre-extract key sentences per chunk before prompting |
| 5 | TF-IDF misses paraphrased queries | Lexical model — "European" ≠ "EU" in TF-IDF space | Replace with dense embeddings (all-MiniLM-L6-v2) in production |

---

## Repository Structure

```
assignment/
├── Step1_Ingestion_Antigravity.ipynb     # Chunking + TF-IDF index
├── Step2_Router_Antigravity.ipynb        # Query classification (93% accuracy)
├── Step3_NoKey_Antigravity.ipynb         # Grounded answer generation
├── Step4_Evaluation_Antigravity.ipynb    # ROUGE + cosine evaluation
├── Step5_FailureAnalysis.ipynb           # Honest failure analysis
├── evaluation_results.csv                # Required results table
├── answers.json                          # Generated answers for all 15 queries
├── requirements.txt                      # Python dependencies
└── README.md                             # This file
```

---

## Requirements

```
scikit-learn
numpy
rouge-score
requests
```

Install with:
```bash
pip install scikit-learn numpy rouge-score requests
```

---

## How to Run

Run notebooks **in order** — each is fully self-contained (documents are embedded inside):

```
1. Open Step1_Ingestion_Antigravity.ipynb  → Run All
2. Open Step2_Router_Antigravity.ipynb     → Run All
3. Open Step3_NoKey_Antigravity.ipynb      → Run All
4. Open Step4_Evaluation_Antigravity.ipynb → Run All
5. Open Step5_FailureAnalysis.ipynb        → Run All
```

Each notebook takes under 2 minutes. Step 3 may take slightly longer if calling the LLM API.

---

## Key Design Decisions

**Why explicit routing rules instead of LLM-based routing?**
The assignment requires routing logic to be *inspectable and not a black box*. Our 5-rule system produces a named reason for every routing decision — e.g. `"synthesis keyword detected: compare"` — which can be audited, debugged, and improved independently of the LLM.

**Why TF-IDF instead of neural embeddings?**
For a 4-document legal corpus, TF-IDF with bigrams captures domain-specific multi-word terms effectively. Dense models would require downloading ~80MB model weights which was not feasible in the execution environment. TF-IDF is a legitimate and well-understood baseline for this corpus size.

**Why zero LLM calls for out-of-scope?**
The assignment states hallucination on out-of-scope queries is an *automatic disqualifier*. Returning a fixed refusal string is the safest possible approach — it is impossible to hallucinate from a hardcoded string.

---

*Submitted for internship technical assessment — April 2026*
