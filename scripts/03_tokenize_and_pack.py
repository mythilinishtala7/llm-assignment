"""
Assignment 1A - Step 2: Tokenization & packed dataset.

Model / tokenizer used throughout the whole assignment (Part A + Part B):
    Qwen/Qwen2.5-1.5B   (~1.5B params, Qwen2 architecture, 151,936-slot
    vocab BPE tokenizer. Unlike Llama-family tokenizers, Qwen2's tokenizer
    has no distinct BOS token - tokenizer.bos_token_id is None - it uses
    the single <|endoftext|> token (id 151643) as both boundary marker, so
    that same id is used for both BOS and EOS below. 2048 is used as the
    packing sequence length for this assignment's compute budget even
    though the model natively supports up to 131,072 context. Chosen for a
    free Colab T4 (16GB): fits comfortably in bf16 with room left over for
    gradient checkpointing, optimizer states and, in Part B, 4-bit QLoRA.)

Pipeline:
  1. Load the pretrained tokenizer (never trained/modified).
  2. Reserve 10% of the cleaned documents (domain_corpus/*.txt) as a held-out
     evaluation split - BEFORE packing - so Step 5's perplexity numbers are
     computed on text the CPT run never saw, at the document level (not just
     a token-level slice of the same training stream).
  3. For every document: tokenize with add_special_tokens=False, then
     explicitly prepend <s> (BOS) and append </s> (EOS) - this marks document
     boundaries inside the packed stream.
  4. Concatenate ALL token ids (train docs together, eval docs together) into
     one flat stream per split, then slice into fixed-length chunks of
     SEQ_LEN = model context window (2048). This is sequence packing: no
     padding is ever inserted, so every position in every batch does useful
     work (full GPU utilisation).
  5. Save each split as Parquet (one row per packed sequence, column
     `input_ids`).
"""
import json
import pathlib
import random

import pandas as pd
from transformers import AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-1.5B"
SEQ_LEN = 2048  # == model max_position_embeddings
EVAL_FRACTION = 0.10
SEED = 42

CORPUS_DIR = pathlib.Path("domain_corpus")
OUT_DIR = pathlib.Path("packed_dataset")
OUT_DIR.mkdir(exist_ok=True)


def pack(token_id_lists, seq_len):
    flat = []
    for ids in token_id_lists:
        flat.extend(ids)
    n_seqs = len(flat) // seq_len
    flat = flat[: n_seqs * seq_len]
    sequences = [flat[i * seq_len:(i + 1) * seq_len] for i in range(n_seqs)]
    return sequences, len(flat)


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    eos_id = tokenizer.eos_token_id
    # Qwen2's tokenizer has no dedicated BOS token (tokenizer.bos_token_id is
    # None); its own config.bos_token_id equals config.eos_token_id (151643,
    # <|endoftext|>), so we reuse eos_id as the BOS marker too.
    bos_id = eos_id
    print(f"Tokenizer: {MODEL_NAME}  vocab_size={tokenizer.vocab_size}  "
          f"bos=<|endoftext|>({bos_id})  eos={tokenizer.eos_token}({eos_id})")

    doc_paths = sorted(p for p in CORPUS_DIR.glob("*.txt"))
    rng = random.Random(SEED)
    shuffled = doc_paths[:]
    rng.shuffle(shuffled)
    n_eval = max(1, int(len(shuffled) * EVAL_FRACTION))
    eval_paths = sorted(shuffled[:n_eval])
    train_paths = sorted(shuffled[n_eval:])
    print(f"\nDocument split (held out BEFORE training, never seen during CPT): "
          f"{len(train_paths)} train docs / {len(eval_paths)} eval docs "
          f"({len(eval_paths) / len(doc_paths):.1%})")

    with open(OUT_DIR / "split_manifest.json", "w") as f:
        json.dump({"train_docs": [p.name for p in train_paths],
                    "eval_docs": [p.name for p in eval_paths]}, f, indent=2)

    doc_token_lengths = []
    splits_token_ids = {}
    for split_name, paths in [("train", train_paths), ("eval", eval_paths)]:
        token_id_lists = []
        for p in paths:
            text = p.read_text(encoding="utf-8")
            ids = tokenizer.encode(text, add_special_tokens=False)
            wrapped = [bos_id] + ids + [eos_id]
            token_id_lists.append(wrapped)
            doc_token_lengths.append(len(wrapped))
        splits_token_ids[split_name] = token_id_lists

    total_tokens_all_docs = sum(doc_token_lengths)
    avg_doc_len = total_tokens_all_docs / len(doc_token_lengths)

    stats = {}
    for split_name in ["train", "eval"]:
        sequences, total_tokens = pack(splits_token_ids[split_name], SEQ_LEN)
        df = pd.DataFrame({"input_ids": sequences})
        out_path = OUT_DIR / f"{split_name}.parquet"
        df.to_parquet(out_path)
        stats[split_name] = {
            "n_documents": len(splits_token_ids[split_name]),
            "total_tokens_in_stream": total_tokens,
            "n_packed_sequences": len(sequences),
            "seq_len": SEQ_LEN,
        }
        print(f"\n[{split_name}] {len(splits_token_ids[split_name])} documents -> "
              f"{total_tokens:,} tokens -> {len(sequences)} packed sequences of {SEQ_LEN} tokens "
              f"-> {out_path}")

    report = {
        "model_tokenizer": MODEL_NAME,
        "seq_len": SEQ_LEN,
        "total_documents": len(doc_token_lengths),
        "total_tokens_all_documents_with_bos_eos": total_tokens_all_docs,
        "average_document_length_tokens": round(avg_doc_len, 1),
        "train": stats["train"],
        "eval": stats["eval"],
    }
    with open("outputs/step2_tokenization_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== Step 2 summary ===")
    print(f"Total documents (train+eval): {report['total_documents']}")
    print(f"Total tokens across all documents (incl. BOS/EOS): {total_tokens_all_docs:,}")
    print(f"Average document length: {avg_doc_len:.1f} tokens")
    print(f"Packed sequences -> train: {stats['train']['n_packed_sequences']}, eval: {stats['eval']['n_packed_sequences']}")
    print("Report saved to outputs/step2_tokenization_report.json")


if __name__ == "__main__":
    main()
