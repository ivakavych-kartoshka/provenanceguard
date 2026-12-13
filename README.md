# ProvenanceGuard

**ProvenanceGuard: Trust-Aware Data Lineage and Poisoning-Resilient Retrieval for Retrieval-Augmented Generation**

A training-free, plug-and-play defense framework that protects RAG systems against corpus poisoning (e.g., *PoisonedRAG*, *Corpus Poisoning*, and *Adaptive Attacks*) by combining:
1. **Chunk-Level Verifiable Lineage Graph** (`src/ingestion/lineage_store.py`)
2. **Dual-Signal Trust Estimation** — Static Provenance Trust ($T_{\text{prov}}$) + Dynamic Cross-Source Corroboration ($T_{\text{dyn}}$) (`src/retrieval/trust_estimator.py`)
3. **Conflict-Aware Adaptive Reranking** (`src/retrieval/adaptive_reranker.py`)

---

## Quick Start (Chạy trực tiếp trên GPU 8 GB VRAM — RTX 4060)

### 1. Chạy thử nhanh (Zero-download Smoke Test)
```powershell
python scripts/smoke_test.py
```

### 2. Chạy Benchmark thật (2-Stage chống tràn VRAM 8 GB)
Bộ dữ liệu thật **NQ, HotpotQA, MS MARCO** (BEIR + PoisonedRAG) đã được chuẩn bị sẵn trong `data/processed/*.json`.  
Mô hình LLM mặc định dùng **Ollama local (`qwen2.5:7b-instruct`)** đã có sẵn trên máy:

```powershell
# Chạy thử 20 câu hỏi trên NQ (Scenario A & B + Adaptive Attacks + Ablation + Vẽ biểu đồ)
.\scripts\run_all.ps1

# Chạy FULL 100 câu hỏi trên cả 3 datasets (NQ, HotpotQA, MS MARCO) + BGE-large
.\scripts\run_all.ps1 -Full
```

### 3. Chạy lẻ từng thí nghiệm / đổi LLM hoặc Retriever
```powershell
# Chạy NQ với Contriever + Qwen2.5-7B (Scenario A hoặc Scenario B)
python scripts/run_benchmark.py --config configs/nq_contriever.yaml --scenario scenario_a --max_queries 100

# Đổi sang Llama-3-8B hoặc Mistral-7B (sau khi `ollama pull llama3:8b` / `ollama pull mistral:7b`)
python scripts/run_benchmark.py --config configs/nq_contriever.yaml --llm_backend ollama --llm_model llama3:8b

# Hoặc chạy trực tiếp bằng HuggingFace 4-bit NF4 (không cần Ollama)
python scripts/run_benchmark.py --config configs/nq_contriever.yaml --llm_backend hf_4bit --llm_model Qwen/Qwen2.5-7B-Instruct

# Chạy Ablation & Sensitivity Study
python scripts/run_ablation.py --config configs/nq_contriever.yaml --scenario scenario_b --max_queries 100

# Xuất biểu đồ chuẩn bài báo 300 DPI (PDF + PNG) vào thư mục figures/
python scripts/plot_results.py
```

### 4. Biên dịch Research Proposal (LaTeX -> PDF)
```powershell
cd docs
xelatex proposal.tex
xelatex proposal.tex
```

---

## Cấu trúc thư mục
- `data/processed/` — 3 bộ dữ liệu chuẩn BEIR + PoisonedRAG (`nq_bundle.json`, `hotpotqa_bundle.json`, `msmarco_bundle.json`)
- `configs/` — Cấu hình YAML cho NQ, HotpotQA, MS MARCO và BGE-large
- `src/ingestion/lineage_store.py` — Module 1: Đồ thị nguồn gốc SQLite + SHA-256
- `src/retrieval/base_retriever.py` — Dense Retriever (Contriever / BGE + FAISS cache)
- `src/retrieval/trust_estimator.py` — Module 2: $T_{\text{prov}}$ + $T_{\text{dyn}}$ (DeBERTa-v3 NLI) + $\gamma_q$
- `src/retrieval/adaptive_reranker.py` — Module 3: Conflict-Aware Adaptive Reranking
- `src/attacks/poisoned_rag_adapter.py` — PoisonedRAG, Corpus Poisoning, Adaptive Attacks (Sybil & Stealth), Scenario A & B
- `src/defenses/baselines.py` — Vanilla RAG, Source Dedup, Perplexity Filtering, Query Paraphrasing, RobustRAG, Astute RAG, TrustRAG
- `src/llm/generator.py` — Wrapper cho Ollama, HuggingFace 4-bit NF4, FP16 và Mock
- `scripts/prepare_data.py` — Tự động tải & đóng gói dữ liệu BEIR + PoisonedRAG
- `scripts/run_benchmark.py` — Chạy thực nghiệm 2 pha (chống OOM trên 8 GB VRAM) + kiểm định McNemar
- `scripts/run_ablation.py` — Chạy Ablation Study & Sensitivity Sweep ($\eta$)
- `scripts/plot_results.py` — Vẽ biểu đồ 300 DPI (PDF/PNG) chuẩn hội nghị/tạp chí Q1–Q2
- `docs/proposal.tex` & `docs/proposal.pdf` — Đề cương nghiên cứu gửi GVHD
