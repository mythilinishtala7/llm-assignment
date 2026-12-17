# Assignment 1A — Continual Pre-Training → QLoRA Instruction Fine-Tuning

**Variant 5: IT Helpdesk & Incident Resolution Bot** (Enterprise ITSM / DevOps)

## What's here

- `pdfs/` — 6 source PDFs (NIST SP 800-61r2, 800-40r4, 800-128, 800-46r2, 800-63-3; Ubuntu Server Guide)
- `domain_corpus_raw/` — raw page-extracted text, one `.txt` per source PDF
- `domain_corpus/` — cleaned corpus (319 documents) after length/non-prose/dedup/language filtering — **Part A Step 1 deliverable**
- `packed_dataset/` — tokenized, BOS/EOS-wrapped, packed train/eval sequences (Parquet) — Part A Step 2 output
- `instruction_dataset.jsonl` / `instruction_train.jsonl` / `instruction_eval.jsonl` — heuristic instruction/response pairs generated from `domain_corpus/` — **Part B1 deliverable**
- `notebook/Assignment1A_IT_Helpdesk_CPT_QLoRA.ipynb` — the full assignment notebook — **main deliverable**
- `scripts/` — the standalone pipeline scripts the notebook's cells are built from
- `outputs/` — logs and JSON reports from each pipeline stage

## Model / tokenizer

`Qwen/Qwen2.5-1.5B` (~1.5B params, Qwen2 architecture, 151,936-slot BPE tokenizer, 2048-token packing length used here although the model natively supports up to 131,072) — chosen to fit a free Colab T4 for both full CPT and 4-bit QLoRA. Ships with a built-in ChatML chat template, so no manual template work is needed in Part B2.

## Status

Steps 1, 2 (Part A) and B1 (Part B) were run locally (CPU-only) and have real outputs baked into the notebook. Steps 3–5 (Part A) and B2–B3 (Part B) require a CUDA GPU (`bitsandbytes` 4-bit quantization + training) — run the notebook on **Google Colab with a T4 runtime** (`Runtime → Run all`) to populate those outputs, then export to HTML for submission.
