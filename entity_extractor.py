"""
Bước 1: Trích xuất thực thể và quan hệ (Entity & Relation Extraction)
Mô phỏng LLM extraction bằng rule-based NLP + spaCy (hoặc fallback thủ công).
Output: danh sách các bộ ba (subject, relation, object) - Triples
"""

import re
from typing import List, Tuple

# ─────────────────────────────────────────────
# Định nghĩa các pattern trích xuất quan hệ
# ─────────────────────────────────────────────
RELATION_PATTERNS = [
    # FOUNDED_BY
    (r"(.+?) was founded by (.+?) and (.+?) in (\d{4})", "FOUNDED_BY", "multi"),
    (r"(.+?) was founded by (.+?) in (\d{4})", "FOUNDED_BY", "single"),
    (r"(.+?) co-founded (.+?)(?: but| in|\.)", "CO_FOUNDED", "single"),
    (r"(.+?) founded (.+?) in (\d{4})", "FOUNDED", "single"),

    # CEO / LEADERSHIP
    (r"(.+?) is the CEO of (.+?)\.", "IS_CEO_OF", "single"),
    (r"(.+?) became CEO of (.+?) in (\d{4})", "BECAME_CEO_OF", "single"),
    (r"(.+?) became CEO of both (.+?) and (.+?)\.", "IS_CEO_OF", "multi_org"),
    (r"(.+?) stepped down as (.+?) CEO in (\d{4})", "STEPPED_DOWN_FROM", "single"),

    # HEADQUARTERED
    (r"(.+?) is headquartered in (.+?)\.", "HEADQUARTERED_IN", "single"),

    # DEVELOPED / CREATED
    (r"(.+?) developed (.+?),", "DEVELOPED", "single"),
    (r"(.+?) developed (.+?)\.", "DEVELOPED", "single"),
    (r"(.+?) released (.+?),", "RELEASED", "single"),

    # ACQUIRED
    (r"(.+?) acquired (.+?) in (\d{4})", "ACQUIRED", "single"),

    # INVESTED
    (r"(.+?) invested \$?[\d\.]+ billion in (.+?) in (\d{4})", "INVESTED_IN", "single"),
    (r"(.+?) received a major investment from (.+?) in (\d{4})", "RECEIVED_INVESTMENT_FROM", "single"),

    # OWNS
    (r"(.+?) owns (.+?), (.+?), and (.+?)\.", "OWNS", "multi"),

    # USED_BY
    (r"(.+?) is used by (.+?) in", "USED_BY", "single"),

    # WORKED_AT
    (r"(.+?) previously worked at (.+?) before", "WORKED_AT", "single"),

    # JOINED
    (r"(.+?) joined (.+?) as (.+?) in (\d{4})", "JOINED", "single"),

    # COLLABORATE
    (r"(.+?) and (.+?) collaborate on (.+?)\.", "COLLABORATES_WITH", "pair"),
]


def clean(text: str) -> str:
    """Làm sạch chuỗi trích xuất."""
    return text.strip().rstrip(".,;")


def extract_triples_from_sentence(sentence: str) -> List[Tuple[str, str, str]]:
    """
    Trích xuất các bộ ba (subject, relation, object) từ một câu.
    Trả về list of (subject, relation, object).
    """
    triples = []
    sentence = sentence.strip()

    for pattern, relation, mode in RELATION_PATTERNS:
        match = re.search(pattern, sentence, re.IGNORECASE)
        if not match:
            continue

        groups = [clean(g) for g in match.groups()]

        if mode == "single":
            # groups[0] = subject, groups[1] = object (groups[2] = year nếu có)
            subj = groups[0]
            obj = groups[1]
            triples.append((subj, relation, obj))
            # Nếu có năm, thêm triple FOUNDED_IN / YEAR
            if len(groups) >= 3 and groups[2].isdigit():
                triples.append((subj, relation + "_YEAR", groups[2]))

        elif mode == "multi":
            # Ví dụ: "X founded by A and B in 2015"
            subj = groups[0]
            # groups[1], groups[2] = hai người, groups[3] = năm
            triples.append((subj, relation, groups[1]))
            if len(groups) >= 3:
                triples.append((subj, relation, groups[2]))
            if len(groups) >= 4 and groups[3].isdigit():
                triples.append((subj, "FOUNDED_IN", groups[3]))

        elif mode == "multi_org":
            # "X became CEO of both A and B"
            subj = groups[0]
            triples.append((subj, relation, groups[1]))
            triples.append((subj, relation, groups[2]))

        elif mode == "pair":
            # "A and B collaborate on C"
            triples.append((groups[0], relation, groups[1]))
            triples.append((groups[0], "COLLABORATES_ON", groups[2]))
            triples.append((groups[1], "COLLABORATES_ON", groups[2]))

        break  # Dùng pattern đầu tiên khớp

    return triples


def extract_all_triples(corpus: List[str]) -> List[Tuple[str, str, str]]:
    """
    Trích xuất tất cả bộ ba từ toàn bộ corpus.
    Thực hiện deduplication để tránh trùng lặp.
    """
    all_triples = []
    seen = set()

    for sentence in corpus:
        triples = extract_triples_from_sentence(sentence)
        for triple in triples:
            # Normalize để dedup
            key = (triple[0].lower(), triple[1], triple[2].lower())
            if key not in seen:
                seen.add(key)
                all_triples.append(triple)

    return all_triples


def print_triples(triples: List[Tuple[str, str, str]], title: str = "Extracted Triples"):
    """In các bộ ba theo định dạng đẹp."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    print(f"  Tổng số triples: {len(triples)}")
    print(f"{'─'*60}")
    for i, (s, r, o) in enumerate(triples, 1):
        print(f"  {i:3d}. ({s}, {r}, {o})")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    from corpus import TECH_CORPUS

    print("🔍 Bước 1: Trích xuất thực thể và quan hệ từ Tech Company Corpus")
    print(f"   Số câu trong corpus: {len(TECH_CORPUS)}")

    triples = extract_all_triples(TECH_CORPUS)
    print_triples(triples, "Tech Company Knowledge Triples")

    # Thống kê loại quan hệ
    from collections import Counter
    rel_counts = Counter(r for _, r, _ in triples)
    print("\n📊 Thống kê loại quan hệ:")
    for rel, count in rel_counts.most_common():
        print(f"   {rel:<35} : {count}")
