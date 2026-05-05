"""
Bước 3: Thực thi truy vấn (Multi-hop Querying)
Logic:
  1. Nhận câu hỏi từ người dùng
  2. Trích xuất thực thể chính trong câu hỏi
  3. Tìm node tương ứng trong đồ thị
  4. Duyệt (traverse) các node lân cận trong phạm vi 2-hop (BFS)
  5. Gộp thông tin thành đoạn văn (Textualization) và trả lời
"""

import networkx as nx
from typing import List, Tuple, Dict, Optional
import re


# ─────────────────────────────────────────────
# Danh sách thực thể đã biết (để nhận dạng trong câu hỏi)
# ─────────────────────────────────────────────
KNOWN_ENTITIES = [
    "OpenAI", "Google", "Microsoft", "Meta", "Apple", "Amazon",
    "NVIDIA", "Tesla", "DeepMind", "SpaceX", "GitHub", "Alphabet",
    "Y Combinator", "Whole Foods",
    "Sam Altman", "Elon Musk", "Larry Page", "Sergey Brin",
    "Sundar Pichai", "Bill Gates", "Paul Allen", "Satya Nadella",
    "Mark Zuckerberg", "Steve Jobs", "Steve Wozniak", "Tim Cook",
    "Jeff Bezos", "Andy Jassy", "Jensen Huang",
    "GPT-4", "AlphaGo", "Gemini", "LLaMA", "iPhone", "M1 chip",
    "Siri", "AWS", "Azure", "Alexa", "CUDA", "Autopilot",
    "Facebook", "Instagram", "WhatsApp", "Bing", "Transformer",
]


def extract_entity_from_question(question: str) -> Optional[str]:
    """
    Trích xuất thực thể chính từ câu hỏi.
    Ưu tiên entity dài hơn (tránh match "Google" khi có "Google DeepMind").
    """
    question_lower = question.lower()
    # Sắp xếp theo độ dài giảm dần để ưu tiên match dài hơn
    sorted_entities = sorted(KNOWN_ENTITIES, key=len, reverse=True)
    for entity in sorted_entities:
        if entity.lower() in question_lower:
            return entity
    return None


def bfs_2hop(G: nx.MultiDiGraph, start_node: str) -> Dict:
    """
    Duyệt BFS từ start_node trong phạm vi 2-hop.
    Trả về dict chứa:
      - hop1: các node và quan hệ ở hop 1
      - hop2: các node và quan hệ ở hop 2
    """
    if start_node not in G:
        return {"hop1": [], "hop2": []}

    result = {"hop1": [], "hop2": []}

    # Hop 1: neighbors trực tiếp (cả in và out edges)
    hop1_nodes = set()

    # Out-edges (start -> neighbor)
    for _, neighbor, data in G.out_edges(start_node, data=True):
        rel = data.get("relation", "RELATED_TO")
        result["hop1"].append({
            "from": start_node,
            "relation": rel,
            "to": neighbor,
            "direction": "outgoing"
        })
        hop1_nodes.add(neighbor)

    # In-edges (neighbor -> start)
    for neighbor, _, data in G.in_edges(start_node, data=True):
        rel = data.get("relation", "RELATED_TO")
        result["hop1"].append({
            "from": neighbor,
            "relation": rel,
            "to": start_node,
            "direction": "incoming"
        })
        hop1_nodes.add(neighbor)

    # Hop 2: neighbors của hop1 (loại trừ start_node)
    hop2_seen = set()
    for hop1_node in hop1_nodes:
        for _, neighbor, data in G.out_edges(hop1_node, data=True):
            if neighbor != start_node and neighbor not in hop1_nodes:
                key = (hop1_node, neighbor)
                if key not in hop2_seen:
                    hop2_seen.add(key)
                    rel = data.get("relation", "RELATED_TO")
                    result["hop2"].append({
                        "from": hop1_node,
                        "relation": rel,
                        "to": neighbor,
                        "direction": "outgoing"
                    })

        for neighbor, _, data in G.in_edges(hop1_node, data=True):
            if neighbor != start_node and neighbor not in hop1_nodes:
                key = (neighbor, hop1_node)
                if key not in hop2_seen:
                    hop2_seen.add(key)
                    rel = data.get("relation", "RELATED_TO")
                    result["hop2"].append({
                        "from": neighbor,
                        "relation": rel,
                        "to": hop1_node,
                        "direction": "incoming"
                    })

    return result


def textualize_graph_context(entity: str, bfs_result: Dict) -> str:
    """
    Chuyển đổi kết quả BFS thành đoạn văn bản (Textualization).
    Đây là context sẽ được gửi cho LLM để trả lời câu hỏi.
    """
    lines = [f"Thông tin về '{entity}' từ Knowledge Graph:\n"]

    if bfs_result["hop1"]:
        lines.append("--- Quan hệ trực tiếp (1-hop) ---")
        for item in bfs_result["hop1"]:
            rel = item["relation"].replace("_", " ").title()
            if item["direction"] == "outgoing":
                lines.append(f"  • {item['from']} --[{rel}]--> {item['to']}")
            else:
                lines.append(f"  • {item['from']} --[{rel}]--> {item['to']}")

    if bfs_result["hop2"]:
        lines.append("\n--- Quan hệ gián tiếp (2-hop) ---")
        for item in bfs_result["hop2"]:
            rel = item["relation"].replace("_", " ").title()
            lines.append(f"  • {item['from']} --[{rel}]--> {item['to']}")

    return "\n".join(lines)


def simulate_llm_answer(question: str, context: str) -> str:
    """
    Mô phỏng câu trả lời của LLM dựa trên context từ đồ thị.
    (Trong thực tế sẽ gọi OpenAI API / local LLM)
    """
    # Trích xuất thông tin từ context để tạo câu trả lời
    answer_lines = [f"📖 Câu hỏi: {question}\n"]
    answer_lines.append("💡 Câu trả lời (dựa trên Knowledge Graph):\n")

    # Parse context để tạo câu trả lời tự nhiên
    context_lower = context.lower()

    # Tìm CEO
    if "ceo" in question.lower() or "giám đốc" in question.lower() or "lãnh đạo" in question.lower():
        ceo_matches = re.findall(r"•\s+(.+?) --\[Is Ceo Of\]--> (.+)", context)
        if ceo_matches:
            for person, company in ceo_matches:
                answer_lines.append(f"  → {person} là CEO của {company}.")
        else:
            answer_lines.append("  → Không tìm thấy thông tin CEO trong đồ thị.")

    # Tìm founder
    elif "found" in question.lower() or "thành lập" in question.lower() or "sáng lập" in question.lower():
        founder_matches = re.findall(r"•\s+(.+?) --\[Founded By\]--> (.+)", context)
        if founder_matches:
            for company, person in founder_matches:
                answer_lines.append(f"  → {company} được thành lập bởi {person}.")
        else:
            answer_lines.append("  → Không tìm thấy thông tin người sáng lập.")

    # Tìm sản phẩm
    elif "develop" in question.lower() or "product" in question.lower() or "sản phẩm" in question.lower():
        dev_matches = re.findall(r"•\s+(.+?) --\[Developed\]--> (.+)", context)
        if dev_matches:
            products = [p for _, p in dev_matches]
            answer_lines.append(f"  → Các sản phẩm/công nghệ: {', '.join(products)}.")
        else:
            answer_lines.append("  → Không tìm thấy thông tin sản phẩm.")

    # Tìm trụ sở
    elif "headquarter" in question.lower() or "trụ sở" in question.lower() or "located" in question.lower():
        hq_matches = re.findall(r"•\s+(.+?) --\[Headquartered In\]--> (.+)", context)
        if hq_matches:
            for company, location in hq_matches:
                answer_lines.append(f"  → {company} có trụ sở tại {location}.")
        else:
            answer_lines.append("  → Không tìm thấy thông tin trụ sở.")

    # Tìm acquisition
    elif "acqui" in question.lower() or "mua lại" in question.lower():
        acq_matches = re.findall(r"•\s+(.+?) --\[Acquired\]--> (.+)", context)
        if acq_matches:
            for company, acquired in acq_matches:
                answer_lines.append(f"  → {company} đã mua lại {acquired}.")
        else:
            answer_lines.append("  → Không tìm thấy thông tin mua lại.")

    else:
        # Câu trả lời tổng quát
        answer_lines.append("  Dựa trên đồ thị tri thức, đây là các thông tin liên quan:")
        for line in context.split("\n"):
            if line.strip().startswith("•"):
                answer_lines.append(f"  {line.strip()}")

    return "\n".join(answer_lines)


def graphrag_query(G: nx.MultiDiGraph, question: str,
                   verbose: bool = True) -> Dict:
    """
    Pipeline truy vấn GraphRAG hoàn chỉnh.
    """
    result = {
        "question": question,
        "entity": None,
        "context": "",
        "answer": "",
        "hop1_count": 0,
        "hop2_count": 0,
        "found": False,
    }

    # Bước 1: Trích xuất thực thể từ câu hỏi
    entity = extract_entity_from_question(question)
    result["entity"] = entity

    if not entity:
        result["answer"] = "❌ Không tìm thấy thực thể nào trong câu hỏi."
        if verbose:
            print(f"\n{'─'*60}")
            print(f"❓ {question}")
            print(f"   ⚠️  Không nhận dạng được thực thể.")
        return result

    # Bước 2: Kiểm tra node trong đồ thị
    if entity not in G:
        result["answer"] = f"❌ Thực thể '{entity}' không có trong đồ thị."
        if verbose:
            print(f"\n{'─'*60}")
            print(f"❓ {question}")
            print(f"   ⚠️  '{entity}' không tồn tại trong Knowledge Graph.")
        return result

    result["found"] = True

    # Bước 3: BFS 2-hop
    bfs_result = bfs_2hop(G, entity)
    result["hop1_count"] = len(bfs_result["hop1"])
    result["hop2_count"] = len(bfs_result["hop2"])

    # Bước 4: Textualization
    context = textualize_graph_context(entity, bfs_result)
    result["context"] = context

    # Bước 5: Tạo câu trả lời
    answer = simulate_llm_answer(question, context)
    result["answer"] = answer

    if verbose:
        print(f"\n{'─'*60}")
        print(f"❓ {question}")
        print(f"   🎯 Entity: {entity}")
        print(f"   📊 1-hop: {result['hop1_count']} quan hệ | 2-hop: {result['hop2_count']} quan hệ")
        print(f"\n{context}")
        print(f"\n{answer}")

    return result


if __name__ == "__main__":
    from corpus import TECH_CORPUS
    from entity_extractor import extract_all_triples
    from graph_builder import build_knowledge_graph

    print("🔍 Bước 3: Thực thi truy vấn GraphRAG (Multi-hop)")

    triples = extract_all_triples(TECH_CORPUS)
    G = build_knowledge_graph(triples)

    # Test queries
    test_questions = [
        "Who founded OpenAI?",
        "Who is the CEO of Google?",
        "What products did Microsoft develop?",
        "Where is Apple headquartered?",
        "What did Meta acquire?",
    ]

    for q in test_questions:
        graphrag_query(G, q, verbose=True)
