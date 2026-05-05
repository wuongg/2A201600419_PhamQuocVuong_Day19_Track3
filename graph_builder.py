"""
Bước 2: Xây dựng đồ thị tri thức (Knowledge Graph Construction)
Sử dụng NetworkX - Lựa chọn A (offline, không cần database)
"""

import networkx as nx
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend để lưu file
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import List, Tuple, Dict
import json
import os


# ─────────────────────────────────────────────
# Màu sắc cho từng loại node
# ─────────────────────────────────────────────
NODE_COLORS = {
    "COMPANY":  "#4A90D9",   # Xanh dương
    "PERSON":   "#E67E22",   # Cam
    "PRODUCT":  "#27AE60",   # Xanh lá
    "LOCATION": "#9B59B6",   # Tím
    "YEAR":     "#95A5A6",   # Xám
    "DEFAULT":  "#BDC3C7",   # Xám nhạt
}

# Phân loại thực thể thủ công (thay cho NER model)
ENTITY_TYPES: Dict[str, str] = {
    # Companies
    "OpenAI": "COMPANY", "Google": "COMPANY", "Microsoft": "COMPANY",
    "Meta": "COMPANY", "Apple": "COMPANY", "Amazon": "COMPANY",
    "NVIDIA": "COMPANY", "Tesla": "COMPANY", "DeepMind": "COMPANY",
    "SpaceX": "COMPANY", "GitHub": "COMPANY", "Alphabet": "COMPANY",
    "Y Combinator": "COMPANY",
    # People
    "Sam Altman": "PERSON", "Elon Musk": "PERSON", "Larry Page": "PERSON",
    "Sergey Brin": "PERSON", "Sundar Pichai": "PERSON", "Bill Gates": "PERSON",
    "Paul Allen": "PERSON", "Satya Nadella": "PERSON", "Mark Zuckerberg": "PERSON",
    "Steve Jobs": "PERSON", "Steve Wozniak": "PERSON", "Ronald Wayne": "PERSON",
    "Tim Cook": "PERSON", "Jeff Bezos": "PERSON", "Andy Jassy": "PERSON",
    "Jensen Huang": "PERSON", "Chris Malachowsky": "PERSON",
    "Curtis Priem": "PERSON", "Martin Eberhard": "PERSON",
    "Marc Tarpenning": "PERSON",
    # Products / Technologies
    "GPT-4": "PRODUCT", "AlphaGo": "PRODUCT", "Gemini": "PRODUCT",
    "LLaMA": "PRODUCT", "iPhone": "PRODUCT", "M1 chip": "PRODUCT",
    "Siri": "PRODUCT", "AWS": "PRODUCT", "Azure": "PRODUCT",
    "Alexa": "PRODUCT", "CUDA": "PRODUCT", "Autopilot": "PRODUCT",
    "Bing": "PRODUCT", "Transformer": "PRODUCT",
    # Locations
    "San Francisco": "LOCATION", "Mountain View, California": "LOCATION",
    "Redmond, Washington": "LOCATION", "Menlo Park, California": "LOCATION",
    "Cupertino, California": "LOCATION", "Seattle, Washington": "LOCATION",
    "Austin, Texas": "LOCATION",
    # Platforms / Services
    "Facebook": "PRODUCT", "Instagram": "PRODUCT", "WhatsApp": "PRODUCT",
    "Whole Foods": "COMPANY",
}


def get_entity_type(entity: str) -> str:
    """Lấy loại thực thể, fallback về DEFAULT nếu không tìm thấy."""
    return ENTITY_TYPES.get(entity, "DEFAULT")


def build_knowledge_graph(triples: List[Tuple[str, str, str]]) -> nx.MultiDiGraph:
    """
    Xây dựng đồ thị tri thức từ danh sách triples.
    Sử dụng MultiDiGraph để hỗ trợ nhiều quan hệ giữa cùng một cặp node.
    """
    G = nx.MultiDiGraph()

    for subject, relation, obj in triples:
        # Thêm node với metadata
        if subject not in G:
            G.add_node(subject, entity_type=get_entity_type(subject), label=subject)
        if obj not in G:
            G.add_node(obj, entity_type=get_entity_type(obj), label=obj)

        # Thêm cạnh có nhãn quan hệ
        G.add_edge(subject, obj, relation=relation, label=relation)

    return G


def get_graph_stats(G: nx.MultiDiGraph) -> Dict:
    """Thống kê đồ thị."""
    stats = {
        "num_nodes": G.number_of_nodes(),
        "num_edges": G.number_of_edges(),
        "node_types": {},
        "relation_types": {},
    }

    # Đếm loại node
    for node, data in G.nodes(data=True):
        etype = data.get("entity_type", "DEFAULT")
        stats["node_types"][etype] = stats["node_types"].get(etype, 0) + 1

    # Đếm loại quan hệ
    for u, v, data in G.edges(data=True):
        rel = data.get("relation", "UNKNOWN")
        stats["relation_types"][rel] = stats["relation_types"].get(rel, 0) + 1

    return stats


def visualize_graph(G: nx.MultiDiGraph, output_path: str = "knowledge_graph.png",
                    title: str = "Tech Company Knowledge Graph"):
    """
    Vẽ và lưu đồ thị tri thức.
    """
    # Lọc chỉ lấy các node quan trọng (không phải YEAR) để đồ thị dễ đọc
    important_nodes = [n for n, d in G.nodes(data=True)
                       if d.get("entity_type") != "DEFAULT" or
                       n in ENTITY_TYPES]

    # Tạo subgraph
    H = G.subgraph(important_nodes).copy()

    fig, ax = plt.subplots(1, 1, figsize=(20, 14))
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#1a1a2e")

    # Layout
    try:
        pos = nx.spring_layout(H, k=3.0, iterations=100, seed=42)
    except Exception:
        pos = nx.random_layout(H, seed=42)

    # Màu node theo loại
    node_color_list = []
    for node in H.nodes():
        etype = H.nodes[node].get("entity_type", "DEFAULT")
        node_color_list.append(NODE_COLORS.get(etype, NODE_COLORS["DEFAULT"]))

    # Kích thước node theo degree
    node_sizes = []
    for node in H.nodes():
        deg = H.degree(node)
        node_sizes.append(max(800, deg * 300))

    # Vẽ node
    nx.draw_networkx_nodes(H, pos, node_color=node_color_list,
                           node_size=node_sizes, alpha=0.9, ax=ax)

    # Vẽ nhãn node
    nx.draw_networkx_labels(H, pos, font_size=7, font_color="white",
                            font_weight="bold", ax=ax)

    # Vẽ cạnh
    nx.draw_networkx_edges(H, pos, edge_color="#aaaaaa", alpha=0.5,
                           arrows=True, arrowsize=15,
                           connectionstyle="arc3,rad=0.1", ax=ax)

    # Nhãn cạnh (chỉ lấy một cạnh giữa mỗi cặp để tránh chồng chéo)
    edge_labels = {}
    seen_pairs = set()
    for u, v, data in H.edges(data=True):
        pair = (u, v)
        if pair not in seen_pairs:
            edge_labels[pair] = data.get("relation", "")
            seen_pairs.add(pair)

    nx.draw_networkx_edge_labels(H, pos, edge_labels=edge_labels,
                                 font_size=5, font_color="#FFD700", ax=ax)

    # Legend
    legend_patches = [
        mpatches.Patch(color=NODE_COLORS["COMPANY"], label="Company"),
        mpatches.Patch(color=NODE_COLORS["PERSON"],  label="Person"),
        mpatches.Patch(color=NODE_COLORS["PRODUCT"], label="Product/Tech"),
        mpatches.Patch(color=NODE_COLORS["LOCATION"],label="Location"),
    ]
    ax.legend(handles=legend_patches, loc="upper left",
              facecolor="#2d2d44", labelcolor="white", fontsize=10)

    ax.set_title(title, color="white", fontsize=16, fontweight="bold", pad=20)
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  ✅ Đồ thị đã được lưu: {output_path}")


def save_graph_json(G: nx.MultiDiGraph, output_path: str = "knowledge_graph.json"):
    """Lưu đồ thị dưới dạng JSON để tham khảo."""
    data = {
        "nodes": [
            {"id": n, "entity_type": d.get("entity_type", "DEFAULT")}
            for n, d in G.nodes(data=True)
        ],
        "edges": [
            {"source": u, "target": v, "relation": d.get("relation", "")}
            for u, v, d in G.edges(data=True)
        ]
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"  ✅ Graph JSON đã được lưu: {output_path}")


if __name__ == "__main__":
    from corpus import TECH_CORPUS
    from entity_extractor import extract_all_triples

    print("🔨 Bước 2: Xây dựng đồ thị tri thức (NetworkX)")

    triples = extract_all_triples(TECH_CORPUS)
    G = build_knowledge_graph(triples)

    stats = get_graph_stats(G)
    print(f"\n📊 Thống kê đồ thị:")
    print(f"   Số node  : {stats['num_nodes']}")
    print(f"   Số cạnh  : {stats['num_edges']}")
    print(f"\n   Loại node:")
    for etype, count in sorted(stats["node_types"].items()):
        print(f"     {etype:<15}: {count}")
    print(f"\n   Loại quan hệ:")
    for rel, count in sorted(stats["relation_types"].items()):
        print(f"     {rel:<35}: {count}")

    os.makedirs("output", exist_ok=True)
    visualize_graph(G, "output/knowledge_graph.png")
    save_graph_json(G, "output/knowledge_graph.json")
