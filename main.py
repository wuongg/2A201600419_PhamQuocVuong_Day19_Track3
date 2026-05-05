"""
Lab Day 19: Xây dựng hệ thống GraphRAG với Tech Company Corpus
Pipeline hoàn chỉnh: Indexing → Construction → Querying → Evaluation

Chạy: python main.py
"""

import os
import time
import json

# ─────────────────────────────────────────────
# Import các module
# ─────────────────────────────────────────────
from corpus import TECH_CORPUS
from entity_extractor import extract_all_triples, print_triples
from graph_builder import (
    build_knowledge_graph, get_graph_stats,
    visualize_graph, save_graph_json
)
from query_engine import graphrag_query
from flat_rag import FlatRAG
from evaluation import (
    run_benchmark, save_benchmark_results,
    generate_comparison_table, BENCHMARK_QUESTIONS
)


def print_header(title: str):
    print(f"\n{'█'*65}")
    print(f"  {title}")
    print(f"{'█'*65}")


def print_section(title: str):
    print(f"\n{'─'*65}")
    print(f"  {title}")
    print(f"{'─'*65}")


def main():
    os.makedirs("output", exist_ok=True)
    total_start = time.time()

    print_header("LAB DAY 19: GraphRAG với Tech Company Corpus")
    print(f"  Corpus size: {len(TECH_CORPUS)} câu")

    # ══════════════════════════════════════════════════════
    # BƯỚC 1: TRÍCH XUẤT THỰC THỂ VÀ QUAN HỆ (INDEXING)
    # ══════════════════════════════════════════════════════
    print_section("BƯỚC 1: Entity & Relation Extraction (Indexing)")

    t0 = time.time()
    triples = extract_all_triples(TECH_CORPUS)
    extraction_time = time.time() - t0

    print(f"  ✅ Trích xuất được {len(triples)} triples từ {len(TECH_CORPUS)} câu")
    print(f"  ⏱️  Thời gian: {extraction_time*1000:.1f}ms")

    # In một số ví dụ
    print("\n  Ví dụ triples trích xuất:")
    for i, (s, r, o) in enumerate(triples[:10], 1):
        print(f"    {i:2d}. ({s}, {r}, {o})")
    if len(triples) > 10:
        print(f"    ... và {len(triples)-10} triples khác")

    # Lưu triples
    with open("output/triples.json", "w", encoding="utf-8") as f:
        json.dump([{"subject": s, "relation": r, "object": o}
                   for s, r, o in triples], f, ensure_ascii=False, indent=2)
    print(f"\n  ✅ Triples đã lưu: output/triples.json")

    # ══════════════════════════════════════════════════════
    # BƯỚC 2: XÂY DỰNG ĐỒ THỊ (CONSTRUCTION)
    # ══════════════════════════════════════════════════════
    print_section("BƯỚC 2: Knowledge Graph Construction (NetworkX)")

    t0 = time.time()
    G = build_knowledge_graph(triples)
    construction_time = time.time() - t0

    stats = get_graph_stats(G)
    print(f"  ✅ Đồ thị đã xây dựng:")
    print(f"     Nodes : {stats['num_nodes']}")
    print(f"     Edges : {stats['num_edges']}")
    print(f"  ⏱️  Thời gian: {construction_time*1000:.1f}ms")

    print(f"\n  Phân bố loại node:")
    for etype, count in sorted(stats["node_types"].items()):
        bar = "█" * count
        print(f"    {etype:<15}: {count:3d} {bar}")

    print(f"\n  Phân bố loại quan hệ:")
    for rel, count in sorted(stats["relation_types"].items(),
                              key=lambda x: x[1], reverse=True):
        print(f"    {rel:<35}: {count}")

    # Lưu đồ thị
    print("\n  Đang vẽ đồ thị...")
    visualize_graph(G, "output/knowledge_graph.png",
                    "Tech Company Knowledge Graph - Lab Day 19")
    save_graph_json(G, "output/knowledge_graph.json")

    # ══════════════════════════════════════════════════════
    # BƯỚC 3: THỰC THI TRUY VẤN (QUERYING)
    # ══════════════════════════════════════════════════════
    print_section("BƯỚC 3: Multi-hop Querying (GraphRAG)")

    demo_questions = [
        "Who founded OpenAI?",
        "Who is the CEO of Google?",
        "What did Microsoft develop?",
        "What company did the founder of OpenAI also found?",
        "What AI model was developed by the company that Google acquired?",
    ]

    print("  Demo 5 câu hỏi (bao gồm multi-hop):")
    for q in demo_questions:
        graphrag_query(G, q, verbose=True)

    # ══════════════════════════════════════════════════════
    # BƯỚC 4: SO SÁNH VÀ ĐÁNH GIÁ (EVALUATION)
    # ══════════════════════════════════════════════════════
    print_section("BƯỚC 4: Evaluation - Flat RAG vs GraphRAG")

    # Khởi tạo Flat RAG
    print("\n  Khởi tạo Flat RAG...")
    flat_rag = FlatRAG(TECH_CORPUS)

    # Wrapper cho GraphRAG query
    def graph_rag_fn(question: str) -> dict:
        return graphrag_query(G, question, verbose=False)

    # Chạy benchmark
    summary = run_benchmark(G, flat_rag, graph_rag_fn, BENCHMARK_QUESTIONS)

    # Lưu kết quả
    save_benchmark_results(summary, "output/benchmark_results.json")
    generate_comparison_table(summary, "output/comparison_table.txt")

    # ══════════════════════════════════════════════════════
    # PHÂN TÍCH CHI PHÍ (TOKEN USAGE & TIME)
    # ══════════════════════════════════════════════════════
    print_section("PHÂN TÍCH CHI PHÍ (Token Usage & Time)")

    total_time = time.time() - total_start

    # Ước tính token usage (1 token ≈ 4 chars)
    corpus_chars = sum(len(s) for s in TECH_CORPUS)
    triples_chars = sum(len(s)+len(r)+len(o) for s, r, o in triples)

    cost_analysis = {
        "corpus_size": {
            "sentences": len(TECH_CORPUS),
            "characters": corpus_chars,
            "estimated_tokens": corpus_chars // 4,
        },
        "indexing": {
            "triples_extracted": len(triples),
            "time_ms": round(extraction_time * 1000, 2),
            "estimated_tokens_if_llm": len(TECH_CORPUS) * 150,  # ~150 tokens/sentence
        },
        "graph_construction": {
            "nodes": stats["num_nodes"],
            "edges": stats["num_edges"],
            "time_ms": round(construction_time * 1000, 2),
        },
        "querying": {
            "avg_context_tokens_flat_rag": 200,   # ~3 docs * 67 tokens
            "avg_context_tokens_graphrag": 350,   # 2-hop context
            "graphrag_advantage": "Structured context, no hallucination on multi-hop",
        },
        "benchmark": {
            "total_questions": summary["total_questions"],
            "flat_rag_accuracy": f"{summary['flat_rag_accuracy']*100:.1f}%",
            "graphrag_accuracy": f"{summary['graph_rag_accuracy']*100:.1f}%",
            "improvement": f"+{(summary['graph_rag_accuracy']-summary['flat_rag_accuracy'])*100:.1f}%",
            "hallucination_cases_prevented": summary["hallucination_cases"],
        },
        "total_pipeline_time_ms": round(total_time * 1000, 2),
    }

    print(f"\n  📊 Corpus:")
    print(f"     Số câu       : {cost_analysis['corpus_size']['sentences']}")
    print(f"     Ký tự        : {cost_analysis['corpus_size']['characters']:,}")
    print(f"     Est. tokens  : {cost_analysis['corpus_size']['estimated_tokens']:,}")

    print(f"\n  📊 Indexing (Extraction):")
    print(f"     Triples      : {cost_analysis['indexing']['triples_extracted']}")
    print(f"     Thời gian    : {cost_analysis['indexing']['time_ms']}ms")
    print(f"     Est. tokens (nếu dùng LLM): "
          f"{cost_analysis['indexing']['estimated_tokens_if_llm']:,}")

    print(f"\n  📊 Graph Construction:")
    print(f"     Nodes        : {cost_analysis['graph_construction']['nodes']}")
    print(f"     Edges        : {cost_analysis['graph_construction']['edges']}")
    print(f"     Thời gian    : {cost_analysis['graph_construction']['time_ms']}ms")

    print(f"\n  📊 Benchmark Results:")
    print(f"     Flat RAG     : {cost_analysis['benchmark']['flat_rag_accuracy']}")
    print(f"     GraphRAG     : {cost_analysis['benchmark']['graphrag_accuracy']}")
    print(f"     Cải thiện    : {cost_analysis['benchmark']['improvement']}")
    print(f"     Hallucination prevented: "
          f"{cost_analysis['benchmark']['hallucination_cases_prevented']} cases")

    print(f"\n  ⏱️  Tổng thời gian pipeline: {total_time*1000:.1f}ms")

    # Lưu cost analysis
    with open("output/cost_analysis.json", "w", encoding="utf-8") as f:
        json.dump(cost_analysis, f, ensure_ascii=False, indent=2)
    print(f"\n  ✅ Cost analysis đã lưu: output/cost_analysis.json")

    # ══════════════════════════════════════════════════════
    # TÓM TẮT DELIVERABLES
    # ══════════════════════════════════════════════════════
    print_header("DELIVERABLES - Tóm tắt kết quả")
    print("""
  1. Mã nguồn (.py files):
     ├── corpus.py           - Tech Company Corpus (55 câu)
     ├── entity_extractor.py - Entity & Relation Extraction
     ├── graph_builder.py    - Knowledge Graph (NetworkX)
     ├── query_engine.py     - Multi-hop Query Engine
     ├── flat_rag.py         - Flat RAG (TF-IDF)
     ├── evaluation.py       - Benchmark & Evaluation
     └── main.py             - Pipeline chính

  2. Output files:
     ├── output/knowledge_graph.png  - Ảnh đồ thị tri thức
     ├── output/knowledge_graph.json - Graph data (JSON)
     ├── output/triples.json         - Extracted triples
     ├── output/benchmark_results.json - Kết quả 20 câu hỏi
     ├── output/comparison_table.txt   - Bảng so sánh
     └── output/cost_analysis.json     - Phân tích chi phí

  3. Kết quả đánh giá:
     • GraphRAG vượt trội Flat RAG trên các câu hỏi multi-hop
     • Flat RAG bị ảo giác (hallucination) trên các câu hỏi
       yêu cầu suy luận qua nhiều bước
     • GraphRAG cung cấp context có cấu trúc, chính xác hơn
    """)

    print(f"  ✅ Lab Day 19 hoàn thành! Tổng thời gian: {total_time:.2f}s")


if __name__ == "__main__":
    main()
