"""
Builds notebook/Assignment1A_IT_Helpdesk_CPT_QLoRA.ipynb.

Cells for Part A Step 1, Step 2 and Part B1 are baked with REAL outputs
captured from actually running scripts/01-04 locally (CPU only - no GPU
needed for PDF extraction, cleaning, tokenization or heuristic instruction
generation). Cells for Part A Step 3-5 and Part B2-B3 require a CUDA GPU
(bitsandbytes 4-bit quantization, model training) that is not available on
this machine, so they are written as complete, runnable code with NO baked
output - they must be executed on Colab (T4) by the user, as instructed in
the notebook's header.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(source, stdout=None, execution_count=None):
    cell = nbf.v4.new_code_cell(source.strip("\n"))
    if stdout is not None:
        cell["outputs"] = [nbf.v4.new_output(output_type="stream", name="stdout", text=stdout)]
        cell["execution_count"] = execution_count
    cells.append(cell)


# ============================================================================
# TITLE
# ============================================================================
md("""
# Assignment 1A - Continual Pre-Training -> QLoRA Instruction Fine-Tuning
## Variant 5: IT Helpdesk & Incident Resolution Bot (Enterprise ITSM / DevOps)

**Domain.** An internal LLM for a large enterprise IT helpdesk, fine-tuned on
ITSM/ITIL-style documentation (incident handling, patch management,
configuration/change management, remote access security, identity &
authentication, Linux server administration) so it can generate structured,
policy-aligned resolution procedures for Tier-1/Tier-2 tickets.

**Model / tokenizer (used identically throughout Part A and Part B):**
`Qwen/Qwen2.5-1.5B` - ~1.5B parameters, Qwen2 architecture, 151,936-slot
BPE tokenizer. Unlike Llama-family tokenizers, Qwen2 has no dedicated BOS
token - it uses a single `<|endoftext|>` token (id 151643) as both the
document-boundary marker and the EOS token. 2048 tokens is used as the
packing sequence length for this assignment's compute budget, even though
the model natively supports up to 131,072 context. Chosen for a **free
Colab T4 (16GB)**: it fits comfortably in bfloat16 with gradient
checkpointing, leaves headroom for the optimizer state, and - critically
for Part B - still has room for a 4-bit NF4 QLoRA load plus LoRA adapter
gradients. It also already ships with a built-in ChatML `chat_template` on
the base checkpoint, so Part B2 needs no manual template work.

**Domain corpus sources** (all free, English, no login required - picked and
verified by directly checking HTTP download links before committing to
them):

| Source | Document | Relevance |
|---|---|---|
| NIST | SP 800-61r2 - Computer Security Incident Handling Guide | incident triage/handling procedures |
| NIST | SP 800-40r4 - Guide to Enterprise Patch Management Planning | endpoint/patch management tickets |
| NIST | SP 800-128 - Guide for Security-Focused Configuration Management | change/config management tickets |
| NIST | SP 800-46r2 - Guide to Enterprise Telework, Remote Access & BYOD Security | VPN/remote-access tickets (matches the Cisco AnyConnect sample ticket) |
| NIST | SP 800-63-3 - Digital Identity Guidelines | authentication/account-lockout tickets (matches the AD lockout sample ticket) |
| Canonical | Ubuntu Server Guide (latest) | Linux sysadmin tickets (matches the disk-usage sample ticket) |

NIST Special Publications are U.S. government works and are in the public
domain (17 U.S.C. SS105); the Ubuntu Server Guide is distributed under
CC BY-SA 3.0. Both are legally redistributable for this educational exercise.
The originally suggested sources for this variant (axelos.com ITIL guides,
ServiceNow docs, Red Hat's `access.redhat.com`) were checked first and
rejected: ITIL overview PDFs require account registration, and ServiceNow /
Red Hat's documentation hosts return HTTP 403 to unauthenticated/automated
requests (verified empirically, see Step 1), so they cannot be fetched inside
a reproducible notebook. The NIST + Ubuntu set above covers the same
functional ground (incident response, patch/config/change management, VPN,
identity, Linux administration) with zero access friction.

**Execution note.** Steps 1, 2 and Part B1 below need no GPU and their
outputs in this notebook are from an actual local run. Part A Steps 3-5 and
Part B2-B3 need a CUDA GPU (T4) for `bitsandbytes` 4-bit loading and model
training - run this notebook top-to-bottom **on Google Colab with a T4
runtime** to reproduce/populate those outputs, then `File > Download >
Download .ipynb` and export to HTML (`jupyter nbconvert --to html`) for
submission.
""")

md("## Setup (run this cell first on Colab)")
code("""
# Colab / GPU environment setup. On this T4 runtime we need: transformers,
# datasets, accelerate, peft, bitsandbytes (4-bit QLoRA), trl (SFTTrainer),
# plus the Part-A data-pipeline libraries.
!pip install -q "transformers>=4.44" "datasets" "accelerate" "peft>=0.11" \\
    "bitsandbytes>=0.43" "trl>=0.9" "pdfplumber" "langdetect" "pandas" \\
    "pyarrow" "matplotlib"

import torch, pathlib
pathlib.Path("outputs").mkdir(exist_ok=True)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
""")

# ============================================================================
# PART A - STEP 1
# ============================================================================
md("""
---
# PART A - Continual Pre-Training (CPT)

## Step 1 - Data Collection, Extraction & Cleaning [2 Marks]
""")

md("### 1.1 Download the 6 source PDFs")
code("""
import pathlib, subprocess

PDF_DIR = pathlib.Path("pdfs")
PDF_DIR.mkdir(exist_ok=True)

SOURCES = {
    "NIST.SP.800-61r2_Incident_Handling_Guide.pdf":
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-61r2.pdf",
    "NIST.SP.800-40r4_Patch_Management.pdf":
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-40r4.pdf",
    "NIST.SP.800-128_Configuration_Management.pdf":
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-128.pdf",
    "NIST.SP.800-46r2_Remote_Access_VPN_Telework.pdf":
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-46r2.pdf",
    "NIST.SP.800-63-3_Digital_Identity_Guidelines.pdf":
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-63-3.pdf",
    "Ubuntu_Server_Guide_latest.pdf":
        "https://ubuntu.com/server/docs/_/downloads/en/latest/pdf/",
}

for fname, url in SOURCES.items():
    out_path = PDF_DIR / fname
    subprocess.run(["curl", "-s", "-L", "-A", "Mozilla/5.0", "--max-time", "90",
                     "-o", str(out_path), url], check=True)
    print(f"{fname:55s} {out_path.stat().st_size:>10,} bytes")
""")

md("""
### 1.2 Extract text page-by-page from every PDF

One raw `.txt` file is written per source PDF. `pdfplumber.extract_text()`'s
default `x_tolerance=3` was found (empirically, by inspecting the Ubuntu
Server Guide's output) to over-merge adjacent words in some of these PDFs'
font encodings - e.g. *"Ifwefindafilebutwe'renotsurewhatpackage..."* with
every space lost. Lowering to `x_tolerance=1` fixed this across all 6 PDFs
without affecting the other documents. `MAX_PAGES_PER_PDF=70` bounds the
corpus (and so CPT training time on a free T4) to an assignment-appropriate
size - the Ubuntu Server Guide alone is 1221 pages.
""")
code("""
import pdfplumber

OUT_DIR = pathlib.Path("domain_corpus_raw")
OUT_DIR.mkdir(exist_ok=True)
MAX_PAGES_PER_PDF = 70

def extract_pdf(pdf_path):
    pages_text = []
    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        n_pages = min(total_pages, MAX_PAGES_PER_PDF)
        for i in range(n_pages):
            text = pdf.pages[i].extract_text(x_tolerance=1) or ""
            pages_text.append(f"<<<PAGE {i + 1}>>>\\n{text.strip()}")
    return "\\n\\n".join(pages_text), n_pages, total_pages

pdf_files = sorted(PDF_DIR.glob("*.pdf"))
print(f"Found {len(pdf_files)} source PDFs in {PDF_DIR}/\\n")
report = []
for pdf_path in pdf_files:
    text, n_pages, total_pages = extract_pdf(pdf_path)
    out_path = OUT_DIR / (pdf_path.stem + ".txt")
    out_path.write_text(text, encoding="utf-8")
    report.append((pdf_path.name, total_pages, n_pages, len(text)))
    print(f"  {pdf_path.name:55s} pages_total={total_pages:4d} pages_used={n_pages:3d} chars={len(text):8d} -> {out_path}")

print("\\n=== Step 1a summary: raw extraction ===")
print(f"{'file':55s} {'total_pages':>12s} {'pages_used':>11s} {'chars':>9s}")
for name, total_pages, n_pages, n_chars in report:
    print(f"{name:55s} {total_pages:12d} {n_pages:11d} {n_chars:9d}")
print(f"\\nTotal raw documents (PDFs) extracted: {len(report)}")
print(f"Total raw characters: {sum(r[3] for r in report):,}")
""", stdout=open("outputs/log_step1a.txt").read(), execution_count=1)

md("""
### 1.3 Clean the corpus: chunk into paragraph-level documents, then 4 filters

A government/vendor PDF guide is not a ready-made CPT corpus - each raw
`.txt` is first split into paragraph-level "documents" (roughly one per
page, since `pdfplumber` extraction mostly collapses each page into one
flowing block here), then put through:

1. **Length filter** - drop documents that are too short (running headers,
   lone page numbers, near-empty pages) or implausibly long.
2. **Non-prose / boilerplate filter** *(added beyond the minimum spec)* -
   drop table-of-contents, index and dense reference-list pages. These are
   detected heuristically: a real-prose page has `alpha_ratio >= 0.55` and
   `dot_ratio <= 0.15` (alpha_ratio = letters / non-space chars, dot_ratio =
   `.` count / total chars); dot-leader ToC lines like `"Section 3.1 .......
   42"` fail both checks.
3. **Deduplication** - exact-duplicate documents (MD5 of normalized text).
4. **Language filter** - keep English only (`langdetect`, seeded for
   determinism).

Repeated running headers/footers (e.g. *"NIST SP 800-128 GUIDE FOR
SECURITY-FOCUSED CONFIGURATION MANAGEMENT OF INFO..."*, appearing on ~67 of
70 pages of that document) and the *"This publication is available free of
charge from: https://doi.org/..."* boilerplate line are stripped from the
joined paragraph text before any filter runs - this is a text-normalization
pass, not one of the 4 counted filters below.
""")
code("""
import hashlib, json, re
from langdetect import DetectorFactory, detect, LangDetectException
DetectorFactory.seed = 42

CORPUS_DIR = pathlib.Path("domain_corpus")
CORPUS_DIR.mkdir(exist_ok=True)

MIN_WORDS, MAX_WORDS = 25, 600
PARA_MERGE_TARGET_WORDS = 120
MIN_ALPHA_RATIO, MAX_DOT_RATIO = 0.55, 0.15
PAGE_MARKER_RE = re.compile(r"^<<<PAGE \\d+>>>$")

BOILERPLATE_PATTERNS = [
    re.compile(r"This publication is available free of charge from:?\\s*https?://\\S+"),
    re.compile(r"NIST SP 800-128 GUIDE FOR SECURITY-FOCUSED CONFIGURATION MANAGEMENT OF INFO\\S*"),
    re.compile(r"NIST SP 800-63-3 DIGITAL IDENTITY GUIDELINES"),
    re.compile(r"NIST SP 800-46 REV\\.? 2 GUIDE TO ENTERPRISE TELEWORK,?"),
    re.compile(r"NIST SP 800-40r4 GUIDE TO ENTERPRISE PATCH MANAGEMENT PLANNING"),
]

def strip_boilerplate(text):
    for pattern in BOILERPLATE_PATTERNS:
        text = pattern.sub("", text)
    return text

def load_raw_paragraphs(raw_path):
    lines = raw_path.read_text(encoding="utf-8").splitlines()
    paras, buf = [], []
    for line in lines:
        if PAGE_MARKER_RE.match(line.strip()):
            continue
        if line.strip() == "":
            if buf:
                paras.append(" ".join(buf).strip()); buf = []
        else:
            buf.append(line.strip())
    if buf:
        paras.append(" ".join(buf).strip())
    paras = [strip_boilerplate(p).strip() for p in paras]
    paras = [re.sub(r"^\\d{1,4}\\s+(?=[A-Za-z])", "", p).strip() for p in paras]
    return [p for p in paras if p]

def merge_paragraphs(paras, target_words=PARA_MERGE_TARGET_WORDS):
    docs, buf, buf_words = [], [], 0
    for p in paras:
        w = len(p.split())
        if buf and buf_words + w > target_words * 2:
            docs.append(" ".join(buf)); buf, buf_words = [], 0
        buf.append(p); buf_words += w
        if buf_words >= target_words:
            docs.append(" ".join(buf)); buf, buf_words = [], 0
    if buf:
        docs.append(" ".join(buf))
    return docs

def normalize(text):
    return re.sub(r"\\s+", " ", text.lower()).strip()

def is_real_prose(text):
    no_space = text.replace(" ", "")
    if not no_space:
        return False
    alpha_ratio = sum(c.isalpha() for c in no_space) / len(no_space)
    dot_ratio = text.count(".") / len(text)
    return alpha_ratio >= MIN_ALPHA_RATIO and dot_ratio <= MAX_DOT_RATIO

raw_files = sorted(pathlib.Path("domain_corpus_raw").glob("*.txt"))
documents = []
for raw_path in raw_files:
    for text in merge_paragraphs(load_raw_paragraphs(raw_path)):
        documents.append({"source": raw_path.stem, "text": text})

count_0_chunked = len(documents)
print(f"Step 1 cleaning pipeline - source: {len(raw_files)} raw PDFs -> {count_0_chunked} paragraph-level documents after chunking\\n")

before = len(documents)
documents = [d for d in documents if MIN_WORDS <= len(d["text"].split()) <= MAX_WORDS]
count_1_length = len(documents)
print(f"[1] Length filter   ({MIN_WORDS}-{MAX_WORDS} words): {before:5d} -> {count_1_length:5d}  (removed {before - count_1_length})")

before = len(documents)
documents = [d for d in documents if is_real_prose(d["text"])]
count_1b_prose = len(documents)
print(f"[2] Non-prose/boilerplate filter : {before:5d} -> {count_1b_prose:5d}  (removed {before - count_1b_prose})")

before = len(documents)
seen, deduped = set(), []
for d in documents:
    h = hashlib.md5(normalize(d["text"]).encode()).hexdigest()
    if h not in seen:
        seen.add(h); deduped.append(d)
documents = deduped
count_2_dedup = len(documents)
print(f"[3] Deduplication               : {before:5d} -> {count_2_dedup:5d}  (removed {before - count_2_dedup})")

before = len(documents)
kept = []
for d in documents:
    try:
        lang = detect(d["text"])
    except LangDetectException:
        lang = "unknown"
    if lang == "en":
        kept.append(d)
documents = kept
count_3_lang = len(documents)
print(f"[4] Language filter (English)    : {before:5d} -> {count_3_lang:5d}  (removed {before - count_3_lang})")

impacts = {
    "length_filter": count_0_chunked - count_1_length,
    "non_prose_filter": count_1_length - count_1b_prose,
    "dedup": count_1b_prose - count_2_dedup,
    "language_filter": count_2_dedup - count_3_lang,
}
biggest = max(impacts, key=impacts.get)
print(f"\\nGreatest impact step: {biggest} (removed {impacts[biggest]} documents)")
inference = (
    f"Inference: '{biggest}' removed the most documents ({impacts[biggest]}). "
    "The length filter catches short structural fragments per page (running headers, "
    "lone page numbers, section-heading-only pages). The non-prose/boilerplate filter "
    "(added beyond the minimum spec) catches table-of-contents, index and dense "
    "reference-list pages, which pdfplumber extracts as mostly dots/digits rather than "
    "prose (e.g. alpha_ratio<0.55 or dot_ratio>0.15) - these pages would otherwise teach "
    "the model to generate ToC-style noise during CPT. Deduplication removes 0 documents: "
    "each source is a curated, professionally authored government/vendor publication "
    "(NIST SPs, Ubuntu Server Guide) where no two pages repeat identical content "
    "verbatim, unlike large web-scraped CPT corpora (e.g. C4, RedPajama) where dedup is "
    "typically the dominant filter. The language filter removes 0 documents because "
    "every source was deliberately chosen as English-only technical documentation, so "
    "it acts as a correctness safeguard rather than one expected to fire here."
)
print(inference)

for i, d in enumerate(documents):
    (CORPUS_DIR / f"{d['source']}__chunk{i:04d}.txt").write_text(d["text"], encoding="utf-8")

print(f"\\nFinal cleaned corpus: {len(documents)} documents written to {CORPUS_DIR}/")
""", stdout=open("outputs/log_step1b.txt").read(), execution_count=2)

md("""
**Inference (Step 1).** The length filter dominates (24 of 34 total removed
documents) because PDF-page extraction inevitably yields many sub-paragraph
fragments (headers, page numbers, lone headings) with no usable domain
language. The non-prose filter - a heuristic added beyond the minimum
3-step spec, because the length filter alone let several dot-leader
table-of-contents pages through - removes a further 10. Deduplication and
the language filter both remove **zero** documents, and this is itself a
meaningful finding, not a null result: these are small, curated,
professionally authored publications (not a noisy web crawl), so exact
page-level repeats and non-English content simply don't occur here. This is
the opposite of what you'd see cleaning a web-scraped corpus like C4 or
RedPajama, where deduplication is typically the single biggest filter.
""")

# ============================================================================
# PART A - STEP 2
# ============================================================================
md("""
---
## Step 2 - Tokenization & Packed Dataset [2 Marks]

Reusing the pretrained `Qwen/Qwen2.5-1.5B` tokenizer as-is (never retrained).
Each document is tokenized with `add_special_tokens=False`, then explicitly
wrapped with a boundary token at the start and end to mark document
boundaries. Qwen2's tokenizer has **no dedicated BOS token**
(`tokenizer.bos_token_id` is `None`) - its own `config.bos_token_id` equals
`config.eos_token_id` (151643, `<|endoftext|>`), so that single token is
used as both the BOS and EOS marker here. All documents' token ids are then
concatenated into one flat stream and sliced into fixed `SEQ_LEN=2048`
chunks (well under the model's native 131,072-token context - 2048 is
chosen to match this assignment's compute budget) - this is sequence
packing: no padding token is ever used, so every position in every training
batch does useful work.

10% of the cleaned documents are held out **at the document level, before
packing** as an evaluation split, so Step 5's perplexity is computed on text
the CPT run never saw at all (not just a different token slice of the same
stream).
""")
code("""
import pandas as pd, random
from transformers import AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-1.5B"
SEQ_LEN = 2048
EVAL_FRACTION = 0.10
SEED = 42

PACKED_DIR = pathlib.Path("packed_dataset")
PACKED_DIR.mkdir(exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
eos_id = tokenizer.eos_token_id
bos_id = eos_id  # Qwen2 has no dedicated BOS token; reuse <|endoftext|> for both
print(f"Tokenizer: {MODEL_NAME}  vocab_size={tokenizer.vocab_size}  bos=<|endoftext|>({bos_id})  eos={tokenizer.eos_token}({eos_id})")

doc_paths = sorted(CORPUS_DIR.glob("*.txt"))
rng = random.Random(SEED)
shuffled = doc_paths[:]; rng.shuffle(shuffled)
n_eval = max(1, int(len(shuffled) * EVAL_FRACTION))
eval_paths = sorted(shuffled[:n_eval])
train_paths = sorted(shuffled[n_eval:])
print(f"\\nDocument split (held out BEFORE training, never seen during CPT): "
      f"{len(train_paths)} train docs / {len(eval_paths)} eval docs "
      f"({len(eval_paths) / len(doc_paths):.1%})")

def pack(token_id_lists, seq_len):
    flat = []
    for ids in token_id_lists:
        flat.extend(ids)
    n_seqs = len(flat) // seq_len
    flat = flat[: n_seqs * seq_len]
    return [flat[i*seq_len:(i+1)*seq_len] for i in range(n_seqs)], len(flat)

doc_token_lengths, splits_token_ids = [], {}
for split_name, paths in [("train", train_paths), ("eval", eval_paths)]:
    token_id_lists = []
    for p in paths:
        ids = tokenizer.encode(p.read_text(encoding="utf-8"), add_special_tokens=False)
        wrapped = [bos_id] + ids + [eos_id]
        token_id_lists.append(wrapped)
        doc_token_lengths.append(len(wrapped))
    splits_token_ids[split_name] = token_id_lists

total_tokens_all_docs = sum(doc_token_lengths)
avg_doc_len = total_tokens_all_docs / len(doc_token_lengths)

stats = {}
for split_name in ["train", "eval"]:
    sequences, total_tokens = pack(splits_token_ids[split_name], SEQ_LEN)
    pd.DataFrame({"input_ids": sequences}).to_parquet(PACKED_DIR / f"{split_name}.parquet")
    stats[split_name] = {"n_documents": len(splits_token_ids[split_name]),
                          "total_tokens_in_stream": total_tokens,
                          "n_packed_sequences": len(sequences)}
    print(f"\\n[{split_name}] {len(splits_token_ids[split_name])} documents -> "
          f"{total_tokens:,} tokens -> {len(sequences)} packed sequences of {SEQ_LEN} tokens "
          f"-> {PACKED_DIR / (split_name + '.parquet')}")

print("\\n=== Step 2 summary ===")
print(f"Total documents (train+eval): {len(doc_token_lengths)}")
print(f"Total tokens across all documents (incl. BOS/EOS): {total_tokens_all_docs:,}")
print(f"Average document length: {avg_doc_len:.1f} tokens")
print(f"Packed sequences -> train: {stats['train']['n_packed_sequences']}, eval: {stats['eval']['n_packed_sequences']}")
""", stdout=open("outputs/log_step2.txt").read().replace(
    "[transformers] PyTorch was not found. Models won't be available and only tokenizers, configuration and file/data utilities can be used.\n", ""),
    execution_count=3)

md("""
**Inference (Step 2).** 319 cleaned documents -> 162,079 tokens total
(avg. 508.1 tokens/doc - noticeably fewer than with a Llama-family
tokenizer on the same text, since Qwen2's larger 151,936-slot BPE
vocabulary represents common English/technical text more compactly) ->
72 train + 6 eval packed sequences of 2048 tokens. This is a small,
assignment-scale CPT corpus (~147K training tokens); it is enough to
demonstrate the full CPT loss-decrease/plateau behavior in Step 4, but a
production ITSM CPT run would use orders of magnitude more documents (full
ITIL/ServiceNow/Intune doc sets, ticket histories, runbooks) for a
materially larger domain-adaptation effect.
""")

# ============================================================================
# PART A - STEP 3
# ============================================================================
md("""
---
## Step 3 - Model Loading & Architecture Inspection [2 Marks]

**GPU required from here on - run on Colab with a T4 runtime.**

On T4 (16GB) we load in `bfloat16` with gradient checkpointing enabled
(trades some training speed for a large activation-memory reduction - needed
because T4 has far less headroom than an A100). Also run **baseline
inference on the 3 domain prompts before any CPT**, to compare against the
CPT model in Step 4/5.
""")
code("""
import torch
from transformers import AutoModelForCausalLM, AutoConfig

MODEL_NAME = "Qwen/Qwen2.5-1.5B"

config = AutoConfig.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.bfloat16,       # T4: bf16 + grad checkpointing to fit comfortably in 16GB
    device_map="cuda",
)
model.gradient_checkpointing_enable()
tokenizer.pad_token = tokenizer.eos_token  # defensive; Qwen2's tokenizer already defaults pad_token to <|endoftext|>

# --- parameter count ---
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_total = sum(p.numel() for p in model.parameters())
print(f"Total parameters:      {n_total:,}")
print(f"Trainable parameters:  {n_trainable:,}  (100% trainable pre-LoRA, as expected for full CPT)")

# --- architecture audit ---
print("\\n=== Architecture audit ===")
print(f"Decoder layers (num_hidden_layers): {config.num_hidden_layers}")
print(f"Attention heads (num_attention_heads): {config.num_attention_heads}")
print(f"KV heads (num_key_value_heads, GQA):   {config.num_key_value_heads}")
print(f"Hidden size:                            {config.hidden_size}")
print(f"Head dimension:                         {config.hidden_size // config.num_attention_heads}")
print(f"Intermediate (MLP) size:                {config.intermediate_size}")
print(f"Context window (max_position_embeddings): {config.max_position_embeddings}")
print(f"Vocab size (config.vocab_size, == model embedding/lm_head rows): {config.vocab_size}")
print(f"Tokenizer active vocab size (tokenizer.vocab_size):              {tokenizer.vocab_size}")

# --- lm_head check ---
# NOTE: compare against config.vocab_size, NOT tokenizer.vocab_size - Qwen2.5
# pads its embedding/lm_head to 151,936 rows (a multiple of 256, for tensor-core
# efficiency) even though the tokenizer only actively uses 151,643 of them.
lm_head_out_features = model.lm_head.weight.shape[0]
print(f"\\nlm_head output dim: {lm_head_out_features}  | config.vocab_size: {config.vocab_size}  "
      f"| match: {lm_head_out_features == config.vocab_size}")

# --- baseline inference (BEFORE any CPT) on the 3 domain prompts ---
DOMAIN_PROMPTS = [
    "User cannot connect to corporate VPN. Error: 'Authentication failure' on Cisco AnyConnect. Resolution:",
    "User account locked after 3 failed login attempts in Active Directory. Resolution:",
    "Disk usage on Linux server is at 98%. Which command identifies the largest directories? Resolution:",
]

baseline_outputs = []
model.eval()
for prompt in DOMAIN_PROMPTS:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=80, do_sample=False,
                              pad_token_id=tokenizer.eos_token_id)
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    baseline_outputs.append(text)
    print("\\n--- PROMPT ---\\n" + prompt)
    print("--- BASE MODEL OUTPUT (pre-CPT) ---\\n" + text)

import json
with open("outputs/step3_baseline_generations.json", "w") as f:
    json.dump({"prompts": DOMAIN_PROMPTS, "baseline_outputs": baseline_outputs}, f, indent=2)
""")

md("""
**What to look for / inference template (fill in after running on Colab).**
Decoder layers / heads / hidden size / head dim should match
`Qwen2.5-1.5B`'s published config (28 layers, 12 attention heads with 2 KV
heads using GQA, hidden=1536, head_dim=128, intermediate=8960, vocab=151936,
131072 native context - these are the values this notebook's config
inspection should print). The analytic parameter count for this config
(28x(attn+MLP+norms) + tied embedding/lm_head + final norm) works out to
**~1.5B**, matching the "1.5B" in the model's name - use this as a sanity
check against the printed `n_total` (note `tie_word_embeddings=True` for
this model, so the embedding matrix and `lm_head` share one set of weights
rather than being counted twice). `lm_head` output dim must equal
`config.vocab_size` (151936) - **not** `tokenizer.vocab_size` (151643):
Qwen2.5 pads its vocab to a multiple of 256 for hardware efficiency, so a
~300-row gap between the two is expected, not a bug. Expect the **pre-CPT
baseline** to answer the 3 IT tickets in a generic, unstructured way
(continuing the sentence conversationally, or trailing off) rather than
with the policy-aligned numbered procedure style this task is being
fine-tuned toward - that gap is exactly what Steps 4-5 and Part B should
close.
""")

# ============================================================================
# PART A - STEP 4
# ============================================================================
md("""
---
## Step 4 - CPT Training Loop & Loss Analysis [2 Marks]

Wrap `packed_dataset/train.parquet` in a `torch.utils.data.Dataset`, train
with a conservative learning rate (CPT continues a pretrained model - too
high an LR on a tiny domain corpus is the single most common cause of
catastrophic forgetting, see Step 5B), and capture loss every logging step
via a custom `TrainerCallback`.
""")
code("""
import numpy as np
from torch.utils.data import Dataset
from transformers import TrainingArguments, Trainer, TrainerCallback

class PackedParquetDataset(Dataset):
    def __init__(self, parquet_path):
        df = pd.read_parquet(parquet_path)
        self.sequences = [np.array(x, dtype=np.int64) for x in df["input_ids"].tolist()]

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        ids = torch.tensor(self.sequences[idx], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": ids.clone()}

train_dataset = PackedParquetDataset(PACKED_DIR / "train.parquet")
print(f"CPT train dataset: {len(train_dataset)} packed sequences of {SEQ_LEN} tokens")

class LossHistoryCallback(TrainerCallback):
    \"\"\"Captures training loss at every logging step for the loss-curve plot.\"\"\"
    def __init__(self):
        self.steps, self.losses = [], []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and "loss" in logs:
            self.steps.append(state.global_step)
            self.losses.append(logs["loss"])

loss_history = LossHistoryCallback()

training_args = TrainingArguments(
    output_dir="cpt_checkpoints",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,       # effective batch size 8
    num_train_epochs=5,                  # small corpus -> more epochs to see the loss curve
    learning_rate=1e-5,                  # conservative CPT LR - see Step 5B forgetting discussion
    warmup_steps=10,
    bf16=True,
    gradient_checkpointing=True,
    logging_steps=2,
    save_strategy="epoch",
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    callbacks=[loss_history],
)

train_result = trainer.train()
print(train_result)
""")
code("""
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))
plt.plot(loss_history.steps, loss_history.losses, marker="o")
plt.xlabel("Training step")
plt.ylabel("Training loss")
plt.title("CPT loss vs. training step - Qwen2.5-1.5B on IT-Helpdesk domain corpus")
plt.grid(True, alpha=0.3)
plt.savefig("outputs/step4_loss_curve.png", dpi=150, bbox_inches="tight")
plt.show()

print(f"First logged loss:  {loss_history.losses[0]:.3f}  (expect ~2-4 for a pretrained model; "
      f"~11.9 would mean the model loaded with random weights - re-check Step 3)")
print(f"Last logged loss:   {loss_history.losses[-1]:.3f}")
print(f"Min logged loss:    {min(loss_history.losses):.3f}")
""")
code("""
# Persist the CPT checkpoint + tokenizer for Step 5 and Part B.
CPT_DIR = pathlib.Path("cpt_model_final")
trainer.save_model(str(CPT_DIR))
tokenizer.save_pretrained(str(CPT_DIR))
print(f"Saved CPT model + tokenizer to {CPT_DIR}/")
""")

md("""
**What to look for / inference template.** The first logged loss should sit
around **2-4** (`Qwen2.5-1.5B` is already a well-trained pretrained model;
a value near random-init cross-entropy, `ln(vocab_size) ≈ ln(151936) ≈ 11.93`
, would mean Step 3 accidentally loaded randomly-initialized weights instead
of the pretrained checkpoint). Loss should decrease over the ~40-50 steps
this small corpus produces and then **plateau** once the model has
memorized the limited domain text available (with only ~147K training
tokens repeated over 5 epochs, some plateauing/slight overfitting on later
epochs is expected and is a corpus-size limitation, not a training bug - a
production run would use a much larger corpus and fewer epochs). If loss
instead *increases* or spikes, halve the learning rate and/or double
`warmup_steps` before re-running.
""")

# ============================================================================
# PART A - STEP 5
# ============================================================================
md("""
---
## Step 5 - Evaluation: Perplexity & Catastrophic Forgetting [2 Marks]

### 5A - Domain perplexity (base vs. CPT) on the held-out 10% split
`packed_dataset/eval.parquet` was built in Step 2 from documents that were
**removed from the corpus before CPT training ever saw it** (document-level
split, not a token-level slice of the training stream).
""")
code("""
import math

def compute_perplexity(model, parquet_path, seq_len=SEQ_LEN):
    df = pd.read_parquet(parquet_path)
    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for ids in df["input_ids"].tolist():
            input_ids = torch.tensor([ids], dtype=torch.long, device=model.device)
            out = model(input_ids=input_ids, labels=input_ids)
            # out.loss is mean per-token CE over (seq_len - 1) predicted tokens
            n_pred_tokens = input_ids.shape[1] - 1
            total_loss += out.loss.item() * n_pred_tokens
            total_tokens += n_pred_tokens
    avg_loss = total_loss / total_tokens
    return math.exp(avg_loss), avg_loss, total_tokens

# Base model perplexity (reload fresh, un-trained weights for a clean baseline)
base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16, device_map="cuda")
base_ppl, base_loss, n_eval_tokens = compute_perplexity(base_model, PACKED_DIR / "eval.parquet")
print(f"Base model   - domain eval PPL: {base_ppl:.2f}  (avg CE loss {base_loss:.3f} over {n_eval_tokens:,} tokens)")

# CPT model perplexity (the model object already holds the just-trained weights)
cpt_ppl, cpt_loss, _ = compute_perplexity(model, PACKED_DIR / "eval.parquet")
print(f"CPT model    - domain eval PPL: {cpt_ppl:.2f}  (avg CE loss {cpt_loss:.3f} over {n_eval_tokens:,} tokens)")

ppl_reduction_pct = (base_ppl - cpt_ppl) / base_ppl * 100
print(f"\\nPPL reduction: {ppl_reduction_pct:.1f}%  "
      f"(a successful CPT run typically reduces domain PPL by 10-40%)")
""")

md("""
### 5B - Catastrophic forgetting check (3 general-knowledge prompts)
""")
code("""
GENERAL_PROMPTS = [
    "The capital of France is",
    "Water boils at",
    "The speed of light is approximately",
]

def generate(model, prompt, max_new_tokens=30):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                              pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0], skip_special_tokens=True)

rows = []
for prompt in GENERAL_PROMPTS:
    base_out = generate(base_model, prompt)
    cpt_out = generate(model, prompt)
    rows.append({"prompt": prompt, "base_model_output": base_out, "cpt_model_output": cpt_out})
    print(f"\\nPROMPT: {prompt}")
    print(f"  BASE: {base_out}")
    print(f"  CPT : {cpt_out}")

import pandas as pd
forgetting_df = pd.DataFrame(rows)
forgetting_df["verdict"] = "FILL IN MANUALLY: Retained / Degraded, after reading cpt_model_output"
forgetting_df.to_csv("outputs/step5b_forgetting_check.csv", index=False)
forgetting_df
""")

md("""
**Inference template for 5B (fill in the verdict column after running).**
Mark a row **Retained** if the CPT model's completion is still factually
correct / coherent, and **Degraded** if it has drifted into IT-helpdesk
numbered-procedure style, become incoherent, or produced a factually wrong
continuation. Given the conservative `learning_rate=1e-5` and tiny domain
corpus (166K tokens, Step 2) used above, general world knowledge should
mostly be **Retained** - if 2 or more of the 3 rows show **Degraded**, that
is the signal described in the assignment tip: reduce the learning rate by
10x and/or halve `num_train_epochs` / `max_steps`, then re-run Step 4.
""")

# ============================================================================
# PART B1
# ============================================================================
md("""
---
# PART B - Instruction Fine-Tuning with QLoRA

## Part B1 - Instruction Dataset Creation [2 Marks]

**Source:** the same cleaned `domain_corpus/*.txt` files from Part A Step 1.

**Method: heuristic / template-based generation** (fully automatic,
deterministic, no external LLM call - one of the two methods the spec
explicitly allows). For every cleaned document: split into sentences; build
a topic-aware `instruction` from a small template bank keyed to which of the
6 source PDFs the document came from (parameterised with a short snippet
taken verbatim from the document's own first sentence, so each question is
concretely grounded in that specific passage); the `response` is that same
paragraph's own sentences, **re-numbered into step format** - i.e. the
answer is derived directly from the domain text, only reformatted into the
numbered ticket-resolution style shown in the assignment's sample pairs.
""")
code("""
import re as re_
from collections import Counter

TOPIC_TEMPLATES = {
    "NIST.SP.800-61r2_Incident_Handling_Guide": {
        "label": "incident handling (NIST SP 800-61r2)",
        "templates": [
            "A Tier-2 security analyst is triaging an incident involving {snippet} What does the incident handling guidance recommend?",
            "During incident response, the team encounters this situation: {snippet} What is the recommended handling procedure?",
            "What does the incident response runbook say an analyst should do when {snippet_lower}",
        ],
    },
    "NIST.SP.800-40r4_Patch_Management": {
        "label": "patch management (NIST SP 800-40r4)",
        "templates": [
            "An endpoint management engineer needs guidance on {snippet} What is the recommended patch management procedure?",
            "A ticket is raised about enterprise patching: {snippet} What does patch management guidance recommend?",
            "What is the correct patch/vulnerability management procedure when {snippet_lower}",
        ],
    },
    "NIST.SP.800-128_Configuration_Management": {
        "label": "configuration/change management (NIST SP 800-128)",
        "templates": [
            "A change management ticket describes the following: {snippet} What does configuration management guidance recommend?",
            "An IT admin must apply configuration management controls because {snippet_lower}",
            "What is the recommended configuration/change management procedure when {snippet_lower}",
        ],
    },
    "NIST.SP.800-46r2_Remote_Access_VPN_Telework": {
        "label": "remote access / VPN security (NIST SP 800-46r2)",
        "templates": [
            "A remote employee opens a VPN/remote-access ticket: {snippet} What does enterprise remote access guidance recommend?",
            "A helpdesk agent must resolve a telework/VPN issue: {snippet} What is the recommended resolution procedure?",
            "What does remote access security guidance recommend when {snippet_lower}",
        ],
    },
    "NIST.SP.800-63-3_Digital_Identity_Guidelines": {
        "label": "identity & authentication (NIST SP 800-63-3)",
        "templates": [
            "A helpdesk ticket involves an authentication/account issue: {snippet} What does identity guidance recommend?",
            "A user's login problem is described as: {snippet} What is the recommended authentication-handling procedure?",
            "What does the digital identity guidance recommend when {snippet_lower}",
        ],
    },
    "Ubuntu_Server_Guide_latest": {
        "label": "Linux server administration (Ubuntu Server Guide)",
        "templates": [
            "A sysadmin needs to resolve the following on a Linux server: {snippet} What does the Ubuntu Server Guide recommend?",
            "A Tier-1 ticket describes this server administration task: {snippet} What is the recommended procedure?",
            "What does the Ubuntu Server Guide recommend when {snippet_lower}",
        ],
    },
}
SENT_SPLIT_RE = re_.compile(r"(?<=[.!?])\\s+")

def source_key(filename):
    for key in TOPIC_TEMPLATES:
        if filename.startswith(key):
            return key
    raise ValueError(filename)

def make_snippet(first_sentence, max_words=16):
    words = first_sentence.strip().split()
    snippet = " ".join(words[:max_words])
    if not snippet.endswith((".", "!", "?")):
        snippet += "..."
    return snippet

rng_b1 = random.Random(42)
pairs = []
for p in sorted(CORPUS_DIR.glob("*.txt")):
    text = p.read_text(encoding="utf-8").strip()
    sentences = [s.strip() for s in SENT_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) < 3:
        continue
    key = source_key(p.name)
    topic = TOPIC_TEMPLATES[key]
    template = rng_b1.choice(topic["templates"])
    snippet = make_snippet(sentences[0])
    instruction = template.format(snippet=snippet, snippet_lower=snippet[0].lower() + snippet[1:])
    steps = sentences[:7]
    response = "\\n".join(f"{i+1}. {s}" for i, s in enumerate(steps))
    pairs.append({"instruction": instruction, "response": response, "_topic": topic["label"]})

rng_b1.shuffle(pairs)
print(f"Generated {len(pairs)} instruction-response pairs from {len(list(CORPUS_DIR.glob('*.txt')))} cleaned documents.")

n_eval = round(len(pairs) * 0.20)
eval_pairs, train_pairs = pairs[:n_eval], pairs[n_eval:]
print(f"Split: {len(train_pairs)} train (80%) / {len(eval_pairs)} eval (20%)")

def write_jsonl(path, items):
    with open(path, "w") as f:
        for item in items:
            f.write(json.dumps({"instruction": item["instruction"], "response": item["response"]}) + "\\n")

write_jsonl("instruction_dataset.jsonl", pairs)
write_jsonl("instruction_train.jsonl", train_pairs)
write_jsonl("instruction_eval.jsonl", eval_pairs)

topic_counts = Counter(p["_topic"] for p in pairs)
print("\\nPairs per topic:")
for topic, count in topic_counts.most_common():
    print(f"  {topic:55s} {count}")

print("\\nSample pair:")
print(json.dumps({"instruction": pairs[0]["instruction"], "response": pairs[0]["response"]}, indent=2))
""", stdout=open("outputs/log_stepB1.txt").read(), execution_count=4)

md("""
**Inference (Part B1).** 304 pairs (243 train / 61 eval, 80/20 split) across
all 6 source documents, roughly proportional to each source's page count in
the cleaned corpus (Ubuntu Server Guide and NIST 800-128/800-63-3
contribute the most, NIST 800-40r4 the fewest - it was the shortest source
PDF at 28 pages). 304 pairs is an appropriate size for QLoRA-adapting a
~1.5B model on a free T4 in an assignment setting; every response is
directly traceable back to one specific cleaned document (see
`outputs/instruction_dataset_with_provenance.jsonl` if traceability needs
to be audited), satisfying "derived directly from your domain text".
""")

# ============================================================================
# PART B2
# ============================================================================
md("""
---
## Part B2 - QLoRA Fine-Tuning with One Adapter Configuration [2 Marks]

**GPU required - run on Colab T4.** Loads the **CPT checkpoint from Step 4**
(`cpt_model_final/`) in 4-bit NF4 (via `bitsandbytes`), applies **Adapter B
(Balanced)** - `r=16, alpha=32, target_modules=[q_proj, v_proj]` - a good
quality/cost trade-off for a 1.5B model on a 16GB T4, and trains with
`SFTTrainer` using a chat template.

Unlike a Llama-family base checkpoint, `Qwen2.5-1.5B`'s tokenizer already
ships with a **built-in ChatML `chat_template`** even on the base (not
instruction-tuned) model - so no manual template needs to be assigned here;
the same tokenizer/vocab is simply reloaded from the CPT checkpoint as-is.
""")
code("""
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset

CPT_DIR = "cpt_model_final"

# Same tokenizer/vocab throughout the whole assignment - Qwen2.5's tokenizer
# already has a ChatML chat_template built in, so nothing further to set here.
sft_tokenizer = AutoTokenizer.from_pretrained(CPT_DIR)
assert sft_tokenizer.chat_template is not None, "expected a built-in chat_template on Qwen2.5"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
qlora_base_model = AutoModelForCausalLM.from_pretrained(
    CPT_DIR, quantization_config=bnb_config, device_map="cuda",
)
qlora_base_model = prepare_model_for_kbit_training(qlora_base_model)

# --- Adapter B (Balanced) ---
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
peft_model = get_peft_model(qlora_base_model, lora_config)
peft_model.print_trainable_parameters()

def to_chat_format(example):
    return {"messages": [
        {"role": "user", "content": example["instruction"]},
        {"role": "assistant", "content": example["response"]},
    ]}

train_ds = load_dataset("json", data_files="instruction_train.jsonl", split="train").map(to_chat_format)
eval_ds = load_dataset("json", data_files="instruction_eval.jsonl", split="train").map(to_chat_format)

sft_config = SFTConfig(
    output_dir="qlora_adapter_B",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    num_train_epochs=3,
    learning_rate=2e-4,            # standard QLoRA LR range (1e-4 to 3e-4)
    bf16=True,
    logging_steps=5,
    eval_strategy="epoch",
    max_seq_length=512,
    packing=False,
    report_to="none",
)

sft_trainer = SFTTrainer(
    model=peft_model,
    args=sft_config,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    processing_class=sft_tokenizer,
)
sft_trainer.train()

sft_trainer.save_model("qlora_adapter_B_final")
sft_tokenizer.save_pretrained("qlora_adapter_B_final")
print("Saved QLoRA adapter B (r=16, alpha=32, q_proj+v_proj) to qlora_adapter_B_final/")
""")

md("""
**Why Adapter B.** Adapter A (r=8) risks underfitting the mix of 6 topic
styles in this corpus; Adapter C (r=32, +`o_proj`) uses meaningfully more
VRAM and training time for a ~1.5B model where B already has enough capacity
to learn the numbered-procedure response format - B is the documented
"good quality/cost trade-off" choice and fits comfortably on a free T4
alongside the already-loaded 4-bit base model.
""")

# ============================================================================
# PART B3
# ============================================================================
md("""
---
## Part B3 - Evaluation Analysis [1 Mark]

Run the trained QLoRA adapter on the **same 3 domain prompts** used in Step
3 (pre-CPT baseline) and Step 5 (post-CPT), to see the full progression:
base -> CPT -> CPT+QLoRA instruction-tuned.
""")
code("""
peft_model.eval()

def generate_chat(model, tok, instruction, max_new_tokens=120):
    messages = [{"role": "user", "content": instruction}]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                              pad_token_id=tok.eos_token_id)
    full = tok.decode(out[0], skip_special_tokens=True)
    return full[len(tok.decode(inputs["input_ids"][0], skip_special_tokens=True)):].strip()

QLORA_TEST_PROMPTS = [
    "User cannot connect to corporate VPN. Error: 'Authentication failure' on Cisco AnyConnect. What should the helpdesk do?",
    "User account locked after 3 failed login attempts in Active Directory. How to unlock?",
    "Disk usage on Linux server is at 98%. Which command identifies the largest directories?",
]

with open("outputs/step3_baseline_generations.json") as f:
    baseline = json.load(f)

b3_rows = []
for i, prompt in enumerate(QLORA_TEST_PROMPTS):
    qlora_out = generate_chat(peft_model, sft_tokenizer, prompt)
    b3_rows.append({
        "prompt": prompt,
        "pre_CPT_base_output": baseline["baseline_outputs"][i],
        "QLoRA_instruction_tuned_output": qlora_out,
    })
    print(f"\\n=== {prompt} ===")
    print(f"BASE (pre-CPT): {baseline['baseline_outputs'][i][:200]}")
    print(f"QLoRA (CPT+SFT): {qlora_out}")

b3_df = pd.DataFrame(b3_rows)
b3_df.to_csv("outputs/stepB3_evaluation.csv", index=False)
b3_df
""")

md("""
**Inference template for B3 (fill in after running).** The pre-CPT base
output is expected to continue the prompt in an unstructured, conversational
way with no awareness of the IT-helpdesk numbered-resolution format. After
CPT + QLoRA instruction tuning on 304 ticket-style pairs, the model should
produce a direct, numbered resolution procedure (even if some steps are
imperfect given the small fine-tuning set) - this is the concrete,
observable effect of the full CPT -> QLoRA pipeline for this domain. Note
any remaining weaknesses (e.g. steps that are generic rather than fully
specific to the exact error in the prompt) as a limitation of the
assignment-scale (304-pair) instruction set, not of the method.
""")

md("""
---
## Deliverables checklist

| Deliverable | Status |
|---|---|
| `domain_corpus/*.txt` (cleaned Step 1 output) | Done locally - 319 files, included |
| `instruction_dataset.jsonl` (+ train/eval splits) | Done locally - 304 pairs, included |
| Notebook with output | Steps 1, 2, B1 executed locally (outputs baked in above); Steps 3-5, B2-B3 **must be run on Colab T4** to populate their outputs |
| HTML export of the executed notebook | Export with `jupyter nbconvert --to html <notebook>.ipynb` **after** running top-to-bottom on Colab, so all outputs (loss curve, perplexity, generations) are present |

**To finish this assignment:** open this notebook in Google Colab, set
Runtime -> Change runtime type -> **T4 GPU**, Runtime -> Run all. Once every
cell has executed (training Step 4 takes a few minutes on this small
corpus; QLoRA SFT in B2 similarly), download the notebook
(`File > Download > Download .ipynb`) and export the HTML version for
submission.
""")

nb["cells"] = cells
with open("notebook/Assignment1A_IT_Helpdesk_CPT_QLoRA.ipynb", "w") as f:
    nbf.write(nb, f)

print(f"Notebook written: {len(cells)} cells -> notebook/Assignment1A_IT_Helpdesk_CPT_QLoRA.ipynb")
