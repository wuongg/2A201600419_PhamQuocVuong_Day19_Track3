"""
Bước 4 (Phần 2): So sánh và Đánh giá (Evaluation)
Chạy 20 câu hỏi benchmark trên cả Flat RAG và GraphRAG.
Ghi lại các trường hợp Flat RAG bị ảo giác nhưng GraphRAG trả lời đúng.
"""

import time
import json
import os
from typing import List, Dict


# ─────────────────────────────────────────────
# 20 câu hỏi benchmark (bao gồm multi-hop)
# ─────────────────────────────────────────────
BENCHMARK_QUESTIONS = [
    # Single-hop questions
    {
        "id": 1,
        "question": "Who founded OpenAI?",
        "expected_entities": ["Sam Altman", "Elon Musk"],
        "type": "single-hop",
        "difficulty": "easy"
    },
    {
        "id": 2,
        "question": "Who is the CEO of Google?",
        "expected_entities": ["Sundar Pichai"],
        "type": "single-hop",
        "difficulty": "easy"
    },
    {
        "id": 3,
        "question": "Where is Microsoft headquartered?",
        "expected_entities": ["Redmond"],
        "type": "single-hop",
        "difficulty": "easy"
    },
    {
        "id": 4,
        "question": "What did Meta acquire?",
        "expected_entities": ["Instagram", "WhatsApp"],
        "type": "single-hop",
        "difficulty": "easy"
    },
    {
        "id": 5,
        "question": "Who is the CEO of Apple?",
        "expected_entities": ["Tim Cook"],
        "type": "single-hop",
        "difficulty": "easy"
    },
    # Multi-hop questions
    {
        "id": 6,
        "question": "What company did the founder of OpenAI also found?",
        "expected_entities": ["SpaceX", "Tesla"],
        "type": "multi-hop",
        "difficulty": "medium",
        "reasoning": "OpenAI -> FOUNDED_BY -> Elon Musk -> FOUNDED -> SpaceX/Tesla"
    },
    {
        "id": 7,
        "question": "What AI model was developed by the company that Google acquired?",
        "expected_entities": ["AlphaGo"],
        "type": "multi-hop",
        "difficulty": "medium",
        "reasoning": "Google -> ACQUIRED -> DeepMind -> DEVELOPED -> AlphaGo"
    },
    {
        "id": 8,
        "question": "What cloud platform is used by the company that invested in OpenAI?",
        "expected_entities": ["Azure"],
        "type": "multi-hop",
        "difficulty": "medium",
        "reasoning": "OpenAI -> RECEIVED_INVESTMENT_FROM -> Microsoft -> DEVELOPED -> Azure"
    },
    {
        "id": 9,
        "question": "Who is the CEO of the company that acquired GitHub?",
        "expected_entities": ["Satya Nadella"],
        "type": "multi-hop",
        "difficulty": "medium",
        "reasoning": "GitHub -> ACQUIRED_BY -> Microsoft -> CEO -> Satya Nadella"
    },
    {
        "id": 10,
        "question": "What products does the company founded by Mark Zuckerberg own?",
        "expected_entities": ["Facebook", "Instagram", "WhatsApp"],
        "type": "multi-hop",
        "difficulty": "medium",
        "reasoning": "Mark Zuckerberg -> FOUNDED -> Meta -> OWNS -> Facebook/Instagram/WhatsApp"
    },
    # Complex multi-hop questions
    {
        "id": 11,
        "question": "What search engine uses the language model developed by OpenAI?",
        "expected_entities": ["Bing"],
        "type": "multi-hop",
        "difficulty": "hard",
        "reasoning": "OpenAI -> DEVELOPED -> GPT-4 -> USED_BY -> Microsoft -> Bing"
    },
    {
        "id": 12,
        "question": "Who founded the company that developed AlphaGo?",
        "expected_entities": ["Larry Page", "Sergey Brin"],
        "type": "multi-hop",
        "difficulty": "hard",
        "reasoning": "AlphaGo -> DEVELOPED_BY -> DeepMind -> ACQUIRED_BY -> Google -> FOUNDED_BY -> Larry Page/Sergey Brin"
    },
    {
        "id": 13,
        "question": "What company did Elon Musk co-found besides Tesla?",
        "expected_entities": ["OpenAI", "SpaceX"],
        "type": "multi-hop",
        "difficulty": "medium",
        "reasoning": "Elon Musk -> CO_FOUNDED -> OpenAI, SpaceX"
    },
    {
        "id": 14,
        "question": "Where is the company that developed the iPhone headquartered?",
        "expected_entities": ["Cupertino"],
        "type": "multi-hop",
        "difficulty": "medium",
        "reasoning": "iPhone -> DEVELOPED_BY -> Apple -> HEADQUARTERED_IN -> Cupertino"
    },
    {
        "id": 15,
        "question": "What GPU platform did the company founded by Jensen Huang develop?",
        "expected_entities": ["CUDA"],
        "type": "multi-hop",
        "difficulty": "medium",
        "reasoning": "Jensen Huang -> FOUNDED -> NVIDIA -> DEVELOPED -> CUDA"
    },
    {
        "id": 16,
        "question": "Who is the CEO of the company that developed AWS?",
        "expected_entities": ["Andy Jassy"],
        "type": "multi-hop",
        "difficulty": "medium",
        "reasoning": "AWS -> DEVELOPED_BY -> Amazon -> CEO -> Andy Jassy"
    },
    {
        "id": 17,
        "question": "What open-source LLM did the company that owns Instagram develop?",
        "expected_entities": ["LLaMA"],
        "type": "multi-hop",
        "difficulty": "hard",
        "reasoning": "Instagram -> OWNED_BY -> Meta -> DEVELOPED -> LLaMA"
    },
    {
        "id": 18,
        "question": "What company did the CEO of Microsoft invest in?",
        "expected_entities": ["OpenAI"],
        "type": "multi-hop",
        "difficulty": "hard",
        "reasoning": "Satya Nadella -> CEO_OF -> Microsoft -> INVESTED_IN -> OpenAI"
    },
    {
        "id": 19,
        "question": "What architecture did the company that acquired DeepMind develop?",
        "expected_entities": ["Transformer"],
        "type": "multi-hop",
        "difficulty": "hard",
        "reasoning": "DeepMind -> ACQUIRED_BY -> Google -> DEVELOPED -> Transformer"
    },
    {
        "id": 20,
        "question": "Who founded the company that developed the Autopilot system?",
        "expected_entities": ["Elon Musk", "Martin Eberhard"],
        "type": "multi-hop",
        "difficulty": "medium",
        "reasoning": "Autopilot -> DEVELOPED_BY -> Tesla -> FOUNDED_BY -> Elon Musk/Martin Eberhard"
    },
]


def evaluate_answer(answer: str, expected_entities: List[str]) -> Dict:
    """
    Đánh giá câu trả lời bằng cách kiểm tra xem expected entities
    có xuất hiện trong câu trả lời không.
    """
    answer_lower = answer.lower()
    found = []
    missing = []

    for entity in expected_entities:
        if entity.lower() in answer_lower:
            found.append(entity)
        else:
            missing.append(entity)

    score = len(found) / len(expected_entities) if expected_entities else 0
    correct = score >= 0.5  # Đúng nếu tìm thấy >= 50% expected entities

    return {
        "found": found,
        "missing": missing,
        "score": score,
        "correct": correct,
    }


def run_benchmark(G, flat_rag, graph_rag_fn,
                  questions: List[Dict] = None) -> Dict:
    """
    Chạy benchmark so sánh Flat RAG vs GraphRAG.
    """
    if questions is None:
        questions = BENCHMARK_QUESTIONS

    results = []
    flat_correct = 0
    graph_correct = 0
    hallucination_cases = []  # Flat RAG sai, GraphRAG đúng

    print("\n" + "="*70)
    print("  BENCHMARK: Flat RAG vs GraphRAG")
    print("  20 câu hỏi - bao gồm single-hop và multi-hop")
    print("="*70)

    for q_data in questions:
        qid = q_data["id"]
        question = q_data["question"]
        expected = q_data["expected_entities"]
        q_type = q_data["type"]
        difficulty = q_data["difficulty"]

        print(f"\n[Q{qid:02d}] [{q_type}] [{difficulty}] {question}")

        # ── Flat RAG ──
        t0 = time.time()
        flat_result = flat_rag.query(question, verbose=False)
        flat_time = time.time() - t0
        flat_eval = evaluate_answer(flat_result["answer"], expected)

        # ── GraphRAG ──
        t0 = time.time()
        graph_result = graph_rag_fn(question)
        graph_time = time.time() - t0
        graph_eval = evaluate_answer(graph_result["answer"], expected)

        # Cập nhật counters
        if flat_eval["correct"]:
            flat_correct += 1
        if graph_eval["correct"]:
            graph_correct += 1

        # Phát hiện hallucination: Flat sai, Graph đúng
        is_hallucination = not flat_eval["correct"] and graph_eval["correct"]
        if is_hallucination:
            hallucination_cases.append({
                "question": question,
                "type": q_type,
                "expected": expected,
                "flat_answer": flat_result["answer"][:200],
                "graph_answer": graph_result["answer"][:200],
                "reasoning": q_data.get("reasoning", "N/A"),
            })

        # In kết quả
        flat_icon = "✅" if flat_eval["correct"] else "❌"
        graph_icon = "✅" if graph_eval["correct"] else "❌"
        hall_icon = "🔥 HALLUCINATION" if is_hallucination else ""

        print(f"  FlatRAG  : {flat_icon} score={flat_eval['score']:.2f} "
              f"found={flat_eval['found']} missing={flat_eval['missing']} "
              f"({flat_time*1000:.1f}ms)")
        print(f"  GraphRAG : {graph_icon} score={graph_eval['score']:.2f} "
              f"found={graph_eval['found']} missing={graph_eval['missing']} "
              f"({graph_time*1000:.1f}ms) {hall_icon}")

        results.append({
            "id": qid,
            "question": question,
            "type": q_type,
            "difficulty": difficulty,
            "expected": expected,
            "flat_rag": {
                "answer": flat_result["answer"][:300],
                "correct": flat_eval["correct"],
                "score": flat_eval["score"],
                "time_ms": round(flat_time * 1000, 2),
            },
            "graph_rag": {
                "answer": graph_result["answer"][:300],
                "correct": graph_eval["correct"],
                "score": graph_eval["score"],
                "time_ms": round(graph_time * 1000, 2),
                "entity": graph_result.get("entity"),
                "hop1": graph_result.get("hop1_count", 0),
                "hop2": graph_result.get("hop2_count", 0),
            },
            "hallucination": is_hallucination,
        })

    # ── Tổng kết ──
    total = len(questions)
    summary = {
        "total_questions": total,
        "flat_rag_correct": flat_correct,
        "flat_rag_accuracy": flat_correct / total,
        "graph_rag_correct": graph_correct,
        "graph_rag_accuracy": graph_correct / total,
        "hallucination_cases": len(hallucination_cases),
        "hallucination_details": hallucination_cases,
        "results": results,
    }

    print("\n" + "="*70)
    print("  KẾT QUẢ TỔNG KẾT")
    print("="*70)
    print(f"  Flat RAG  : {flat_correct}/{total} đúng "
          f"({flat_correct/total*100:.1f}%)")
    print(f"  GraphRAG  : {graph_correct}/{total} đúng "
          f"({graph_correct/total*100:.1f}%)")
    print(f"  Cải thiện : +{(graph_correct-flat_correct)/total*100:.1f}%")
    print(f"\n  🔥 Hallucination cases (Flat sai, Graph đúng): "
          f"{len(hallucination_cases)}")

    if hallucination_cases:
        print("\n  Chi tiết hallucination:")
        for i, case in enumerate(hallucination_cases, 1):
            print(f"\n  [{i}] {case['question']}")
            print(f"       Type: {case['type']}")
            print(f"       Expected: {case['expected']}")
            print(f"       Reasoning: {case.get('reasoning', 'N/A')}")
            print(f"       FlatRAG  : {case['flat_answer'][:100]}...")
            print(f"       GraphRAG : {case['graph_answer'][:100]}...")

    return summary


def save_benchmark_results(summary: Dict,
                           output_path: str = "output/benchmark_results.json"):
    """Lưu kết quả benchmark ra file JSON."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n  ✅ Kết quả benchmark đã lưu: {output_path}")


def generate_comparison_table(summary: Dict,
                               output_path: str = "output/comparison_table.txt"):
    """Tạo bảng so sánh dạng text."""
    lines = []
    lines.append("=" * 100)
    lines.append(f"{'BẢNG SO SÁNH KẾT QUẢ: FLAT RAG vs GRAPHRAG':^100}")
    lines.append("=" * 100)
    lines.append(
        f"{'ID':<4} {'Câu hỏi':<45} {'Type':<12} {'Diff':<8} "
        f"{'FlatRAG':<10} {'GraphRAG':<10} {'Halluc?':<8}"
    )
    lines.append("-" * 100)

    for r in summary["results"]:
        q_short = r["question"][:43] + ".." if len(r["question"]) > 43 else r["question"]
        flat_ok = "✓" if r["flat_rag"]["correct"] else "✗"
        graph_ok = "✓" if r["graph_rag"]["correct"] else "✗"
        hall = "🔥 YES" if r["hallucination"] else "no"
        lines.append(
            f"{r['id']:<4} {q_short:<45} {r['type']:<12} {r['difficulty']:<8} "
            f"{flat_ok:<10} {graph_ok:<10} {hall:<8}"
        )

    lines.append("-" * 100)
    lines.append(
        f"{'TOTAL':<4} {'':<45} {'':<12} {'':<8} "
        f"{summary['flat_rag_correct']}/{summary['total_questions']:<8} "
        f"{summary['graph_rag_correct']}/{summary['total_questions']:<8}"
    )
    lines.append(
        f"{'ACC':<4} {'':<45} {'':<12} {'':<8} "
        f"{summary['flat_rag_accuracy']*100:.1f}%{'':<7} "
        f"{summary['graph_rag_accuracy']*100:.1f}%"
    )
    lines.append("=" * 100)

    table_text = "\n".join(lines)
    print("\n" + table_text)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(table_text)
    print(f"\n  ✅ Bảng so sánh đã lưu: {output_path}")

    return table_text
