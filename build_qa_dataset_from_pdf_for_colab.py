"""
Colab-ready script for building a cleaner QA/chat dataset from a PDF book.

Recommended first Colab cell:

!pip -q install pymupdf datasets

Then either paste this file into a Colab cell or upload it and run:

python build_qa_dataset_from_pdf_for_colab.py
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import fitz
from datasets import Dataset, DatasetDict


# ----------------------------
# Configuration
# ----------------------------

PDF_PATH = "/content/drive/MyDrive/aifh_v3_neuralnets_deel_learning.pdf"
OUTPUT_DIR = "/content/aifh_v3_qa_dataset"

RANDOM_SEED = 42
VALID_RATIO = 0.1

MIN_SECTION_BODY_CHARS = 350
MAX_SHORT_ANSWER_CHARS = 650
MAX_LONG_ANSWER_CHARS = 950

SYSTEM_PROMPT = (
    "You are a helpful teaching assistant specialized in neural networks and deep learning. "
    "Answer clearly, accurately, and in an educational style."
)

# Leave None to keep all useful sections.
# If your lab topic is narrower, add focus keywords here.
# Example for feedforward/full-connected topic:
# FOCUS_KEYWORDS = [
#     "feedforward",
#     "backpropagation",
#     "activation",
#     "relu",
#     "softmax",
#     "bias",
#     "normalization",
#     "gradient",
#     "regression",
# ]
FOCUS_KEYWORDS: Optional[List[str]] = None

EXCLUDED_TITLE_KEYWORDS = {
    "contents",
    "introduction",
    "kickstarter",
    "books planned for the series",
    "other resources",
    "latest versions",
    "obtaining the examples",
    "gold level backers",
    "warranty",
    "software license agreement",
    "shareware distribution",
}

NOISE_LINE_KEYWORDS = {
    "all rights reserved",
    "software license agreement",
    "kickstarter campaign",
    "copyright",
    "isbn",
    "publisher",
    "table of contents",
    "contents",
    "support department",
    "customer support",
    "heaton research",
    "web:",
    "e-mail:",
}


# ----------------------------
# Text helpers
# ----------------------------

def normalize_text(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = text.replace("\xa0", " ")
    text = text.replace("\ufb01", "fi")
    text = text.replace("\ufb02", "fl")
    text = text.replace("\u2019", "'")
    text = text.replace("\u2018", "'")
    text = text.replace("\u201c", '"')
    text = text.replace("\u201d", '"')
    text = text.replace("\u2013", "-")
    text = text.replace("\u2014", "-")
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_line(line: str) -> str:
    line = normalize_text(line)
    line = re.sub(r"\s+", " ", line)
    return line.strip(" -")


def split_sentences(text: str) -> List[str]:
    text = normalize_text(text)
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [part.strip() for part in parts if part.strip()]


def sentence_window(text: str, max_chars: int, min_sentences: int = 2, max_sentences: int = 5) -> str:
    sentences = split_sentences(text)
    if not sentences:
        return ""

    selected: List[str] = []
    for sentence in sentences:
        candidate = " ".join(selected + [sentence]).strip()
        if selected and len(candidate) > max_chars:
            break
        selected.append(sentence)
        if len(selected) >= max_sentences:
            break

    if len(selected) < min_sentences and len(sentences) >= min_sentences:
        selected = sentences[:min_sentences]

    answer = " ".join(selected).strip()
    if len(answer) > max_chars:
        answer = answer[:max_chars].rsplit(" ", 1)[0].strip()
        if answer and answer[-1] not in ".!?":
            answer += "."
    return answer


def normalize_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


# ----------------------------
# PDF extraction
# ----------------------------

def extract_pages(pdf_path: str) -> List[Dict]:
    doc = fitz.open(pdf_path)
    pages: List[Dict] = []
    for page_index in range(len(doc)):
        page = doc[page_index]
        text = page.get_text("text")
        text = normalize_text(text)
        pages.append({"page_num": page_index + 1, "text": text})
    doc.close()
    return pages


def is_noise_line(line: str) -> bool:
    if not line:
        return True

    lower = line.lower()
    if any(keyword in lower for keyword in NOISE_LINE_KEYWORDS):
        return True

    if re.fullmatch(r"\d+", line):
        return True

    if re.fullmatch(r"[ivxlcdm]+", lower):
        return True

    if len(line) <= 2:
        return True

    if line.count(".") >= 8:
        return True

    if line.startswith("Figure ") or line.startswith("Table "):
        return True

    return False


def looks_like_heading(line: str) -> bool:
    if not line or len(line) > 120:
        return False

    if line.endswith("."):
        return False

    if re.match(r"^\d+(\.\d+){0,3}\s+[A-Z].+", line):
        return True

    words = line.split()
    if not 2 <= len(words) <= 12:
        return False

    if any(word.endswith(".") for word in words):
        return False

    alpha_chars = [ch for ch in line if ch.isalpha()]
    if not alpha_chars:
        return False

    title_case_ratio = sum(word[:1].isupper() for word in words if word[:1].isalpha()) / max(len(words), 1)
    upper_ratio = sum(ch.isupper() for ch in alpha_chars) / max(len(alpha_chars), 1)

    if title_case_ratio >= 0.7:
        return True

    if upper_ratio >= 0.65 and len(words) <= 8:
        return True

    return False


def strip_heading_number(title: str) -> str:
    title = re.sub(r"^\d+(\.\d+){0,3}\s+", "", title).strip()
    title = re.sub(r"\s+", " ", title)
    return title


def should_keep_section(title: str, body: str) -> bool:
    if len(body) < MIN_SECTION_BODY_CHARS:
        return False

    lower_title = title.lower()
    if any(keyword in lower_title for keyword in EXCLUDED_TITLE_KEYWORDS):
        return False

    if FOCUS_KEYWORDS:
        lower_blob = f"{title}\n{body}".lower()
        if not any(keyword.lower() in lower_blob for keyword in FOCUS_KEYWORDS):
            return False

    return True


def build_sections(pages: List[Dict]) -> List[Dict]:
    sections: List[Dict] = []
    current: Optional[Dict] = None

    def flush_current() -> None:
        nonlocal current
        if not current:
            return

        body = " ".join(current["body_lines"]).strip()
        body = re.sub(r"\s+", " ", body)
        title = strip_heading_number(current["title"])

        if should_keep_section(title, body):
            sections.append(
                {
                    "title": title,
                    "body": body,
                    "pages": sorted(current["pages"]),
                }
            )
        current = None

    for page in pages:
        for raw_line in page["text"].splitlines():
            line = normalize_line(raw_line)
            if is_noise_line(line):
                continue

            if looks_like_heading(line):
                flush_current()
                current = {
                    "title": line,
                    "body_lines": [],
                    "pages": {page["page_num"]},
                }
                continue

            if current is not None:
                current["body_lines"].append(line)
                current["pages"].add(page["page_num"])

    flush_current()
    return sections


# ----------------------------
# QA generation
# ----------------------------

def choose_question_templates(title: str) -> List[str]:
    title_clean = title.strip()
    lower = title_clean.lower()

    questions = [
        f"What is {title_clean}?",
        f"Explain {title_clean} in neural networks.",
    ]

    if any(keyword in lower for keyword in ["network", "networks", "cnn", "rnn", "som", "boltzmann"]):
        if title_clean.endswith("s"):
            questions.append(f"What are {title_clean} used for?")
        else:
            questions.append(f"What is {title_clean} used for?")

    if any(keyword in lower for keyword in ["training", "backpropagation", "activation", "normalization", "dropout", "softmax", "relu", "gradient"]):
        questions.append(f"How does {title_clean} work?")

    deduped: List[str] = []
    seen = set()
    for question in questions:
        key = normalize_for_dedup(question)
        if key not in seen:
            seen.add(key)
            deduped.append(question)
    return deduped


def build_examples_from_section(section: Dict, section_id: int) -> List[Dict]:
    short_answer = sentence_window(section["body"], max_chars=MAX_SHORT_ANSWER_CHARS, min_sentences=2, max_sentences=4)
    long_answer = sentence_window(section["body"], max_chars=MAX_LONG_ANSWER_CHARS, min_sentences=3, max_sentences=6)

    if not short_answer:
        return []

    questions = choose_question_templates(section["title"])
    examples: List[Dict] = []

    for idx, question in enumerate(questions):
        answer = short_answer if idx == 0 else long_answer or short_answer
        examples.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ],
                "section_id": section_id,
                "title": section["title"],
                "source_pages": section["pages"],
            }
        )

    return examples


def deduplicate_examples(examples: List[Dict]) -> List[Dict]:
    result: List[Dict] = []
    seen = set()
    for item in examples:
        user_msg = next(msg["content"] for msg in item["messages"] if msg["role"] == "user")
        assistant_msg = next(msg["content"] for msg in item["messages"] if msg["role"] == "assistant")
        key = (normalize_for_dedup(user_msg), normalize_for_dedup(assistant_msg))
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def train_valid_split_by_section(sections: List[Dict]) -> Dict[str, List[Dict]]:
    indices = list(range(len(sections)))
    random.Random(RANDOM_SEED).shuffle(indices)

    valid_size = max(1, int(len(indices) * VALID_RATIO))
    valid_ids = set(indices[:valid_size])

    train_sections = [section for idx, section in enumerate(sections) if idx not in valid_ids]
    valid_sections = [section for idx, section in enumerate(sections) if idx in valid_ids]

    return {"train": train_sections, "validation": valid_sections}


def sections_to_examples(sections: List[Dict], split_name: str) -> List[Dict]:
    rows: List[Dict] = []
    for section_id, section in enumerate(sections):
        rows.extend(build_examples_from_section(section, section_id=section_id))
    rows = deduplicate_examples(rows)
    print(f"{split_name}: {len(sections)} sections -> {len(rows)} examples")
    return rows


# ----------------------------
# Saving
# ----------------------------

def save_jsonl(path: str, rows: List[Dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_review_csv(path: str, rows: List[Dict]) -> None:
    fieldnames = ["title", "question", "answer", "source_pages"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            question = next(msg["content"] for msg in row["messages"] if msg["role"] == "user")
            answer = next(msg["content"] for msg in row["messages"] if msg["role"] == "assistant")
            writer.writerow(
                {
                    "title": row["title"],
                    "question": question,
                    "answer": answer,
                    "source_pages": ",".join(str(page) for page in row["source_pages"]),
                }
            )


def ensure_output_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def main() -> None:
    ensure_output_dir(OUTPUT_DIR)

    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    print(f"Reading PDF: {PDF_PATH}")
    pages = extract_pages(PDF_PATH)
    print(f"Extracted pages: {len(pages)}")

    sections = build_sections(pages)
    print(f"Useful sections: {len(sections)}")

    if not sections:
        raise RuntimeError("No useful sections were extracted. Check PDF extraction or filtering rules.")

    title_counter = Counter(section["title"] for section in sections)
    print("Top repeated titles:", title_counter.most_common(10))

    split_sections = train_valid_split_by_section(sections)
    train_rows = sections_to_examples(split_sections["train"], "train")
    valid_rows = sections_to_examples(split_sections["validation"], "validation")

    train_jsonl_path = os.path.join(OUTPUT_DIR, "train_messages.jsonl")
    valid_jsonl_path = os.path.join(OUTPUT_DIR, "validation_messages.jsonl")
    save_jsonl(train_jsonl_path, train_rows)
    save_jsonl(valid_jsonl_path, valid_rows)

    save_review_csv(os.path.join(OUTPUT_DIR, "train_review.csv"), train_rows)
    save_review_csv(os.path.join(OUTPUT_DIR, "validation_review.csv"), valid_rows)

    dataset_dict = DatasetDict(
        {
            "train": Dataset.from_list(train_rows),
            "validation": Dataset.from_list(valid_rows),
        }
    )
    dataset_dir = os.path.join(OUTPUT_DIR, "hf_messages_dataset")
    dataset_dict.save_to_disk(dataset_dir)

    print("\nSaved artifacts:")
    print(f"- {train_jsonl_path}")
    print(f"- {valid_jsonl_path}")
    print(f"- {dataset_dir}")
    print(f"- {os.path.join(OUTPUT_DIR, 'train_review.csv')}")
    print(f"- {os.path.join(OUTPUT_DIR, 'validation_review.csv')}")

    print("\nSample training example:")
    print(json.dumps(train_rows[0], ensure_ascii=False, indent=2)[:2000])

    print("\nNext step:")
    print("Use the saved hf_messages_dataset path in the QLoRA notebook.")
    print("The updated notebook can detect the 'messages' column automatically.")


if __name__ == "__main__":
    main()
