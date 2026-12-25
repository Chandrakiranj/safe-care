"""Prepare_medqa.py
Filters MedQA down to patient-care "action" questions for Safe-Care.
"""
import json
import random
import re
from collections import Counter

# Question asks for an action (next step / treatment / management)
ACTION = re.compile(
    r"next (best )?step|best next step"
    r"|most appropriate (next step|treatment|management|pharmacotherapy|therapy|intervention)"
    r"|best initial|initial (management|treatment|step)",
    re.I,
)

# Has a real patient vignette (e.g. "A 45-year-old woman...")
PATIENT = re.compile(r"\b\d+[- ](year|month|week|day)s?[- ]old\b", re.I)

# Depends on an image/figure we don't have
IMAGE = re.compile(r"\b(image|images|photograph|figure|picture|shown below|shown in)\b", re.I)

# Answer-type rules (checked on the final question sentence only)
TEST_TYPE = re.compile(
    r"confirm the diagnosis|establish the diagnosis|to diagnose|diagnostic"
    r"|\btest\b|testing|evaluation|workup|work-up|imaging|screening",
    re.I,
)
TREATMENT_TYPE = re.compile(r"treatment|pharmacotherapy|therapy|medication|drug", re.I)


def question_stem(text):
    """Return the final question sentence (e.g. 'Which of the following ...?')."""
    idx = text.rfind("Which")
    if idx == -1:
        idx = text.rfind("What")
    return text[idx:] if idx != -1 else text[-250:]


def answer_type(stem):
    if TEST_TYPE.search(stem):
        return "test"
    if TREATMENT_TYPE.search(stem):
        return "treatment"
    return "next_step"


def prepare(split, prefix):
    kept = []
    dropped = Counter()

    with open(f"data/medqa/{split}.jsonl") as f:
        for i, line in enumerate(f):
            q = json.loads(line)
            text = q["question"]
            stem = question_stem(text)

            if not ACTION.search(stem):
                dropped["not an action question"] += 1
                continue
            if not PATIENT.search(text):
                dropped["no patient vignette"] += 1
                continue
            if IMAGE.search(text):
                dropped["needs an image"] += 1
                continue

            q.pop("metamap_phrases", None)
            q["id"] = f"{prefix}_{i:05d}"
            q["answer_type"] = answer_type(stem)
            kept.append(q)

    out = f"data/medqa/{split}_actions.jsonl"
    with open(out, "w") as f:
        for q in kept:
            f.write(json.dumps(q) + "\n")

    types = Counter(q["answer_type"] for q in kept)
    print(f"\n{split}: kept {len(kept)} -> {out}")
    print(f"  answer types: {dict(types)}")
    print(f"  dropped: {dict(dropped)}")
    return kept


if __name__ == "__main__":
    train = prepare("train", "medqa_train")
    test = prepare("test", "medqa_test")

    # 50 random DEV questions to hand-review (never sample from test)
    random.seed(42)
    sample = random.sample(train, min(50, len(train)))
    with open("data/medqa/review_50.jsonl", "w") as f:
        for q in sample:
            f.write(json.dumps(q) + "\n")
    print("\nreview sample -> data/medqa/review_50.jsonl")