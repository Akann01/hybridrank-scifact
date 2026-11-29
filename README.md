# HybridRank: Two-Stage Hybrid Retrieval & Reranking on SciFact

A controlled comparison of lexical, dense, hybrid, and reranked retrieval
on the SciFact benchmark (BEIR), evaluating whether reranking actually
helps scientific claim-verification retrieval, and at what cost.

## Pipeline
BM25 (lexical) → BGE-small dense retrieval (FAISS) → Reciprocal Rank
Fusion (RRF, k=60) → optional reranking stage (cross-encoder or LLM).

## Results (full SciFact test set, 300 queries)

| Method | nDCG@10 | Recall@10 | Recall@50 | MRR@10 |
|---|---|---|---|---|
| BM25 | 0.6519 | 0.7740 | 0.8657 | 0.6186 |
| Dense (BGE-small + FAISS) | **0.7127** | **0.8362** | 0.9250 | **0.6822** |
| Hybrid (RRF) | 0.7085 | 0.8149 | **0.9470** | 0.6756 |
| Hybrid + Cross-Encoder Rerank | 0.6902 | 0.8122 | 0.9370 | 0.6601 |

Dense retrieval alone is the strongest single method on precision-oriented
metrics (NDCG@10, MRR@10). Hybrid fusion trades a little top-rank precision
for the best Recall@50, which helps if the downstream use case is candidate
generation rather than final ranking. The cross-encoder reranker, despite
being purpose-built for this task, underperforms both; see Error Analysis
below for why.

## LLM Reranker (50-query sample, seed=42, Qwen2.5-1.5B-Instruct, pointwise)

Evaluated on a fixed 50-query subset due to inference cost (reranking the
full 300-query test set with one `generate()` call per candidate was not
feasible on a single T4).

| Method (same 50-query sample) | nDCG@10 | Recall@10 | Recall@50 | MRR@10 |
|---|---|---|---|---|
| Hybrid (RRF) | 0.7958 | 0.8783 | 1.0000 | 0.7807 |
| Hybrid + LLM Rerank | 0.4679 | 0.7083 | 0.9233 | 0.3261 |

The LLM reranker hurt performance relative to the hybrid baseline it was
supposed to improve.

## Error Analysis

**Score homogeneity.** The LLM reranker produced only **5.72 unique scores
across 20 candidates** per query, on a 0–10 scale. It rarely discriminated
between documents, so most ranking within tied groups was arbitrary.

**Miscalibration.** In **27 of 50 queries (54%)**, the top-scored document
was the wrong one. For the query on GNB2 mutations and the AKT pathway, the
gold-relevant document scored 6/10 while four non-relevant documents scored
higher (9, 7, 7, 7). The pattern recurred on queries with dense technical
terminology: a 1.5B general-instruct model struggles to verify specific
scientific claims without fine-tuning or few-shot calibration.

**Cost.** The LLM reranker took 0.543s/query against 20 candidates
(unbatched `generate()` calls); the cross-encoder took 0.507s/query against
100 candidates (batched). That's roughly 5x more expensive per candidate
for worse output. See `latency_vs_accuracy.png`.

![Latency vs Accuracy](latency_vs_accuracy.png)

## Conclusion

For scientific claim-verification retrieval, a calibrated, supervised
cross-encoder remains more reliable than a small-scale LLM used as a
zero-shot pointwise judge, even though it modestly underperforms simple
hybrid fusion here. The LLM's failure mode is calibration, not latency:
coarse, clustered scoring and a majority-wrong top pick on roughly half
the queries mean it isn't a safe drop-in reranker for this domain without
further adaptation.

## Reproducibility
- Dataset: SciFact (BEIR), test split
- Models: `BAAI/bge-small-en-v1.5` (dense), `cross-encoder/ms-marco-MiniLM-L-6-v2` (reranker), `Qwen/Qwen2.5-1.5B-Instruct` (LLM reranker)
- RRF constant k=60
- LLM-reranker sample: `random.seed(42)`, `random.sample(queries, 50)`, top-20 hybrid candidates reranked
- All evaluation via `ir_measures` (nDCG@10, Recall@10/50, RR@10/MRR@10)

## Repo structure
See `retrievers/`, `rerankers/`, `eval/`, `experiments/` for modular
scripts corresponding to each pipeline stage.

## Limitations
- LLM reranker evaluated on a 50-query sample, not the full test set, due to compute cost
- LLM scoring was unbatched; a batched or vLLM-based implementation would likely reduce the latency gap, though not the calibration issue
- Only one LLM reranker size (1.5B) was tested; larger models may calibrate better
