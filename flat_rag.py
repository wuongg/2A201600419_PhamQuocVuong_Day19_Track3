"""
Bước 4 (Phần 1): Flat RAG - Hệ thống RAG truyền thống
Sử dụng TF-IDF vector search (thay cho ChromaDB/Faiss để chạy offline)
So sánh với GraphRAG để đánh giá độ chính xác.
"""

import re
import math
from typing import List, Dict, Tuple
from collections import Counter


class TFIDFVectorStore:
    """
    Vector store đơn giản dùng TF-IDF (không cần thư viện ngoài).
    Thay thế cho ChromaDB/Faiss trong môi trường offline.
    """

    def __init__(self):
        self.documents: List[str] = []
        self.tfidf_matrix: List[Dict[str, float]] = []
        self.idf: Dict[str, float] = {}
        self.vocab: set = set()

    def _tokenize(self, text: str) -> List[str]:
        """Tokenize văn bản thành danh sách từ."""
        return re.findall(r'\b[a-zA-Z0-9]+\b', text.lower())

    def _compute_tf(self, tokens: List[str]) -> Dict[str, float]:
        """Tính Term Frequency."""
        count = Counter(tokens)
        total = len(tokens)
        return {word: freq / total for word, freq in count.items()}

    def _compute_idf(self):
        """Tính Inverse Document Frequency cho toàn bộ corpus."""
        N = len(self.documents)
        df: Dict[str, int] = {}
        for doc in self.documents:
            tokens = set(self._tokenize(doc))
            for token in tokens:
                df[token] = df.get(token, 0) + 1
        self.idf = {
            word: math.log((N + 1) / (freq + 1)) + 1
            for word, freq in df.items()
        }

    def _compute_tfidf(self, tokens: List[str]) -> Dict[str, float]:
        """Tính TF-IDF vector."""
        tf = self._compute_tf(tokens)
        return {
            word: tf_val * self.idf.get(word, 1.0)
            for word, tf_val in tf.items()
        }

    def _cosine_similarity(self, vec1: Dict[str, float],
                           vec2: Dict[str, float]) -> float:
        """Tính cosine similarity giữa hai vector."""
        common = set(vec1.keys()) & set(vec2.keys())
        if not common:
            return 0.0
        dot = sum(vec1[w] * vec2[w] for w in common)
        norm1 = math.sqrt(sum(v ** 2 for v in vec1.values()))
        norm2 = math.sqrt(sum(v ** 2 for v in vec2.values()))
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot / (norm1 * norm2)

    def add_documents(self, documents: List[str]):
        """Thêm tài liệu vào vector store."""
        self.documents = documents
        self._compute_idf()
        self.tfidf_matrix = []
        for doc in documents:
            tokens = self._tokenize(doc)
            self.tfidf_matrix.append(self._compute_tfidf(tokens))

    def search(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Tìm kiếm top-k tài liệu liên quan nhất theo cosine similarity.
        """
        query_tokens = self._tokenize(query)
        query_vec = self._compute_tfidf(query_tokens)

        scores = []
        for i, doc_vec in enumerate(self.tfidf_matrix):
            sim = self._cosine_similarity(query_vec, doc_vec)
            scores.append((self.documents[i], sim))

        # Sắp xếp theo score giảm dần
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class FlatRAG:
    """
    Hệ thống Flat RAG truyền thống.
    Chỉ dùng vector search, không có cấu trúc đồ thị.
    """

    def __init__(self, corpus: List[str]):
        self.corpus = corpus
        self.vector_store = TFIDFVectorStore()
        self.vector_store.add_documents(corpus)
        print(f"  ✅ FlatRAG initialized với {len(corpus)} documents")

    def query(self, question: str, top_k: int = 3,
              verbose: bool = True) -> Dict:
        """
        Truy vấn Flat RAG:
        1. Vector search để tìm top-k documents liên quan
        2. Ghép documents thành context
        3. Trả lời dựa trên context
        """
        # Bước 1: Tìm kiếm vector
        results = self.vector_store.search(question, top_k=top_k)

        # Bước 2: Tạo context
        context_docs = [doc for doc, score in results if score > 0]
        context = "\n".join(context_docs)

        # Bước 3: Tạo câu trả lời đơn giản
        answer = self._generate_answer(question, context_docs)

        result = {
            "question": question,
            "retrieved_docs": results,
            "context": context,
            "answer": answer,
        }

        if verbose:
            print(f"\n{'─'*60}")
            print(f"❓ [FlatRAG] {question}")
            print(f"   📄 Top-{top_k} documents retrieved:")
            for doc, score in results:
                print(f"      [{score:.3f}] {doc[:80]}...")
            print(f"\n   💡 Trả lời: {answer}")

        return result

    def _generate_answer(self, question: str,
                         docs: List[str]) -> str:
        """Tạo câu trả lời từ retrieved documents."""
        if not docs:
            return "Không tìm thấy thông tin liên quan."

        q_lower = question.lower()

        # Tìm câu trả lời trong documents
        for doc in docs:
            doc_lower = doc.lower()

            # CEO question
            if ("ceo" in q_lower or "giám đốc" in q_lower) and "ceo" in doc_lower:
                return doc

            # Founded question
            if ("found" in q_lower or "thành lập" in q_lower) and "founded" in doc_lower:
                return doc

            # Headquarter question
            if ("headquarter" in q_lower or "trụ sở" in q_lower) and "headquartered" in doc_lower:
                return doc

            # Product question
            if ("develop" in q_lower or "product" in q_lower) and "developed" in doc_lower:
                return doc

            # Acquisition question
            if ("acqui" in q_lower or "mua lại" in q_lower) and "acquired" in doc_lower:
                return doc

        # Fallback: trả về document có score cao nhất
        return docs[0] if docs else "Không có thông tin."


if __name__ == "__main__":
    from corpus import TECH_CORPUS

    print("📄 Flat RAG System Test")
    flat_rag = FlatRAG(TECH_CORPUS)

    test_questions = [
        "Who founded OpenAI?",
        "Who is the CEO of Google?",
        "What products did Microsoft develop?",
        "Where is Apple headquartered?",
        "What did Meta acquire?",
    ]

    for q in test_questions:
        flat_rag.query(q, verbose=True)
