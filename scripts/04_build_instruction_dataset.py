"""
Assignment 1A / Part B1 - Instruction dataset creation.

Source: domain_corpus/*.txt (the SAME cleaned text produced in Part A Step 1).

Method: heuristic (template-based) generation - fully automatic, deterministic,
no external LLM call. For every cleaned document:
  1. The paragraph is split into sentences.
  2. A topic-aware instruction is generated from a small template bank keyed
     to the source standard (one of the 6 real PDFs: NIST 800-61r2 incident
     handling, NIST 800-40r4 patch management, NIST 800-128 configuration
     management, NIST 800-46r2 VPN/remote access, NIST 800-63-3 identity &
     authentication, Ubuntu Server Guide sysadmin), parameterised with a short
     snippet taken verbatim from the document's own first sentence so the
     question is concretely grounded in that specific passage.
  3. The response is the SAME paragraph's sentences, re-numbered into a
     step-style procedure (1., 2., 3., ...) - i.e. the answer is derived
     directly from the domain text, only reformatted into the
     ticket-resolution style shown in the assignment's sample pairs.

This keeps every response traceable 1:1 back to a specific cleaned document
(see the `source_file` field kept in the intermediate JSON for traceability;
it is dropped from the final deliverable JSONL, which only has the two
required keys, `instruction` and `response`, per the spec).
"""
import json
import pathlib
import random
import re

CORPUS_DIR = pathlib.Path("domain_corpus")
OUT_DIR = pathlib.Path(".")
SEED = 42
MIN_SENTENCES = 3
MAX_STEPS = 7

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

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def source_key(filename: str) -> str:
    for key in TOPIC_TEMPLATES:
        if filename.startswith(key):
            return key
    raise ValueError(f"Unrecognised source prefix for {filename}")


def make_snippet(first_sentence: str, max_words=16) -> str:
    words = first_sentence.strip().split()
    snippet = " ".join(words[:max_words])
    if not snippet.endswith((".", "!", "?")):
        snippet += "..."
    return snippet


def build_pair(doc_path: pathlib.Path, rng: random.Random):
    text = doc_path.read_text(encoding="utf-8").strip()
    sentences = [s.strip() for s in SENT_SPLIT_RE.split(text) if len(s.strip()) > 0]
    if len(sentences) < MIN_SENTENCES:
        return None

    key = source_key(doc_path.name)
    topic = TOPIC_TEMPLATES[key]
    template = rng.choice(topic["templates"])
    snippet = make_snippet(sentences[0])
    instruction = template.format(snippet=snippet, snippet_lower=snippet[0].lower() + snippet[1:])

    steps = sentences[:MAX_STEPS]
    response_lines = [f"{i + 1}. {s}" for i, s in enumerate(steps)]
    response = "\n".join(response_lines)

    return {
        "instruction": instruction,
        "response": response,
        "_source_file": doc_path.name,
        "_topic": topic["label"],
    }


def main():
    rng = random.Random(SEED)
    doc_paths = sorted(p for p in CORPUS_DIR.glob("*.txt"))

    pairs = []
    for p in doc_paths:
        pair = build_pair(p, rng)
        if pair is not None:
            pairs.append(pair)

    rng.shuffle(pairs)
    print(f"Generated {len(pairs)} instruction-response pairs from {len(doc_paths)} cleaned documents "
          f"(dropped {len(doc_paths) - len(pairs)} too-short documents).")

    n_eval = round(len(pairs) * 0.20)
    eval_pairs = pairs[:n_eval]
    train_pairs = pairs[n_eval:]
    print(f"Split: {len(train_pairs)} train (80%) / {len(eval_pairs)} eval (20%)")

    def write_jsonl(path, items, keep_meta=False):
        with open(path, "w") as f:
            for item in items:
                record = {"instruction": item["instruction"], "response": item["response"]}
                if keep_meta:
                    record["_source_file"] = item["_source_file"]
                    record["_topic"] = item["_topic"]
                f.write(json.dumps(record) + "\n")

    write_jsonl(OUT_DIR / "instruction_dataset.jsonl", pairs)
    write_jsonl(OUT_DIR / "instruction_train.jsonl", train_pairs)
    write_jsonl(OUT_DIR / "instruction_eval.jsonl", eval_pairs)
    write_jsonl("outputs/instruction_dataset_with_provenance.jsonl", pairs, keep_meta=True)

    from collections import Counter
    topic_counts = Counter(p["_topic"] for p in pairs)
    print("\nPairs per topic:")
    for topic, count in topic_counts.most_common():
        print(f"  {topic:55s} {count}")

    report = {
        "total_pairs": len(pairs),
        "train_pairs": len(train_pairs),
        "eval_pairs": len(eval_pairs),
        "topic_counts": dict(topic_counts),
        "method": "heuristic/template-based generation from cleaned domain_corpus text "
                  "(no external LLM call); response = source paragraph's own sentences "
                  "re-numbered into step format.",
    }
    with open("outputs/stepB1_instruction_dataset_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\nSample pair:")
    print(json.dumps({"instruction": pairs[0]["instruction"], "response": pairs[0]["response"]}, indent=2))


if __name__ == "__main__":
    main()
