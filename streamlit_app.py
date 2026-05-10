from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import streamlit as st
import faiss
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer


# ══════════════════════════════════════════════════════════════
# 1. 設定常數
# ══════════════════════════════════════════════════════════════

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LLM_MODEL       = "llama-3.1-8b-instant"
CHUNK_SIZE      = 800
CHUNK_OVERLAP   = 150
MAX_ANSWER_TOKENS = 1024

STRATEGIES: dict[str, str] = {
    "1. 基礎語意搜尋":       "retrieve_basic_similarity",
    "2. TF-IDF 關鍵詞":     "retrieve_tfidf",
    "3. 混合搜尋":           "retrieve_hybrid",
    "4. 重新排序":           "retrieve_reranking",
    "5. 多查詢擴展":         "retrieve_multi_query",
    "6. 上下文壓縮":         "retrieve_contextual_compression",
    "7. 父子文檔":           "retrieve_parent_child",
    "8. 假設性答案 (HyDE)":  "retrieve_hyde",
}

EXAMPLE_QUESTIONS = [
    "這份文件的主要內容是什麼？",
    "文件中提到哪些重要概念？",
    "有哪些關鍵數據或統計資料？",
    "文件的結論是什麼？",
]

CSS = """
<style>
html, body, [class*="css"] { font-family: 'Segoe UI', sans-serif; }
.main { background-color: #f8f9fb; }
.hero {
    background: linear-gradient(135deg,#1a1a2e 0%,#16213e 50%,#0f3460 100%);
    border-radius:16px; padding:2rem 2.5rem;
    color:white; margin-bottom:1.5rem;
}
.hero h1 { margin:0; font-size:2rem; letter-spacing:-0.5px; }
.hero p  { margin:0.5rem 0 0; opacity:0.75; font-size:1rem; }
.answer-box {
    background:#f0f7ff; border-left:4px solid #2563eb;
    border-radius:8px; padding:1.2rem 1.5rem;
    white-space:pre-wrap; line-height:1.75; font-size:0.95rem;
}
.badge {
    display:inline-block; background:#e0e7ff; color:#3730a3;
    border-radius:6px; padding:2px 10px;
    font-size:0.82rem; font-weight:600; margin-bottom:0.5rem;
}
.source-chunk {
    background:#fafafa; border:1px solid #e5e7eb;
    border-radius:8px; padding:0.9rem 1.1rem; margin-bottom:0.8rem;
    font-size:0.85rem; line-height:1.65; color:#374151;
}
.chunk-label {
    font-weight:700; color:#6b7280; font-size:0.75rem;
    text-transform:uppercase; letter-spacing:0.05em; margin-bottom:4px;
}
div[data-testid="stExpander"] { border-radius:10px; }
</style>
"""


# ══════════════════════════════════════════════════════════════
# 2. 資料模型
# ══════════════════════════════════════════════════════════════

@dataclass
class QAResult:
    """一次問答的完整結果"""
    question: str = ""
    strategy:  str = ""
    answer:    str = ""
    sources:   list[str] = field(default_factory=list)


# ══════════════════════════════════════════════════════════════
# 3. 文字處理工具
# ══════════════════════════════════════════════════════════════

def split_text(text: str, chunk_size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> list[str]:
    """將長文切分為帶重疊的片段"""
    chunks, start = [], 0
    while start < len(text):
        chunk = re.sub(r'\s+', ' ', text[start:start + chunk_size]).strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def extract_pdf_text(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    return "\n".join((page.extract_text() or "") for page in reader.pages), len(reader.pages)


# ══════════════════════════════════════════════════════════════
# 4. 向量索引
# ══════════════════════════════════════════════════════════════

class VectorStore:
    """封裝 FAISS 索引與 TF-IDF 矩陣"""

    def __init__(self, embedding_model: SentenceTransformer):
        self._model = embedding_model
        self.chunks: list[str] = []
        self._embeddings: np.ndarray | None = None
        self._faiss_index: faiss.IndexFlatL2 | None = None
        self._tfidf_vec: TfidfVectorizer | None = None
        self._tfidf_mat = None

    def build(self, chunks: list[str]) -> None:
        self.chunks = chunks
        self._embeddings = self._model.encode(
            chunks, convert_to_numpy=True, show_progress_bar=False
        )
        dim = self._embeddings.shape[1]
        self._faiss_index = faiss.IndexFlatL2(dim)
        self._faiss_index.add(self._embeddings.astype("float32"))

        self._tfidf_vec = TfidfVectorizer(max_features=1000)
        self._tfidf_mat = self._tfidf_vec.fit_transform(chunks)

    # ── 搜尋方法 ────────────────────────────

    def semantic_search(self, query: str, top_k: int) -> list[int]:
        """語意向量搜尋，回傳 chunk 索引"""
        qv = self._model.encode([query]).astype("float32")
        _, idxs = self._faiss_index.search(qv, top_k)
        return idxs[0].tolist()

    def tfidf_search(self, query: str, top_k: int) -> list[int]:
        """TF-IDF 搜尋，回傳 chunk 索引"""
        qv = self._tfidf_vec.transform([query])
        scores = (self._tfidf_mat * qv.T).toarray().flatten()
        return scores.argsort()[-top_k:][::-1].tolist()

    def embed_text(self, text: str) -> np.ndarray:
        return self._model.encode([text]).astype("float32")

    def build_temp_index(self, texts: list[str]):
        """建立臨時 FAISS 索引（父子文檔用）"""
        emb = self._model.encode(texts, convert_to_numpy=True,
                                 show_progress_bar=False).astype("float32")
        idx = faiss.IndexFlatL2(emb.shape[1])
        idx.add(emb)
        return idx, emb

    def tfidf_vectorizer(self):
        return self._tfidf_vec


# ══════════════════════════════════════════════════════════════
# 5. 檢索策略
# ══════════════════════════════════════════════════════════════

class Retriever:
    """8 種 RAG 檢索策略，依賴 VectorStore 與 Groq client"""

    def __init__(self, store: VectorStore, llm: Groq):
        self._store = store
        self._llm   = llm

    def _chunks_by_idx(self, idxs: list[int]) -> list[str]:
        return [self._store.chunks[i] for i in idxs]

    def _llm_complete(self, prompt: str, max_tokens: int = 200,
                      temperature: float = 0.7) -> str:
        resp = self._llm.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return resp.choices[0].message.content.strip()

    # ── 策略 1：基礎語意 ────────────────────

    def retrieve_basic_similarity(self, query: str, top_k: int) -> list[str]:
        return self._chunks_by_idx(self._store.semantic_search(query, top_k))

    # ── 策略 2：TF-IDF ──────────────────────

    def retrieve_tfidf(self, query: str, top_k: int) -> list[str]:
        return self._chunks_by_idx(self._store.tfidf_search(query, top_k))

    # ── 策略 3：混合搜尋 ────────────────────

    def retrieve_hybrid(self, query: str, top_k: int) -> list[str]:
        sem  = self._store.semantic_search(query, top_k * 2)
        tfidf = self._store.tfidf_search(query, top_k * 2)
        combined = list(dict.fromkeys(sem + tfidf))
        return self._chunks_by_idx(combined[:top_k])

    # ── 策略 4：重新排序 ────────────────────

    def retrieve_reranking(self, query: str, top_k: int) -> list[str]:
        candidates = self.retrieve_basic_similarity(query, top_k * 2)
        scored: list[tuple[str, float]] = []
        for chunk in candidates:
            prompt = (
                f"問題：{query}\n\n文本：{chunk[:200]}...\n\n"
                f"這段文本與問題的相關度(0-10)，只回覆數字："
            )
            try:
                raw  = self._llm_complete(prompt, max_tokens=10, temperature=0)
                nums = re.findall(r'\d+', raw)
                score = float(nums[0]) if nums else 0.0
            except Exception:
                score = 0.0
            scored.append((chunk, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [c for c, _ in scored[:top_k]]

    # ── 策略 5：多查詢擴展 ──────────────────

    def retrieve_multi_query(self, query: str, top_k: int) -> list[str]:
        try:
            raw = self._llm_complete(
                f"將以下問題改寫成3個相關但不同角度的問題，用換行分隔：\n{query}",
                max_tokens=200, temperature=0.7,
            )
            queries = [query] + raw.split('\n')[:3]
        except Exception:
            queries = [query]

        seen, results = set(), []
        for q in queries:
            for chunk in self.retrieve_basic_similarity(q, top_k=2):
                if chunk not in seen:
                    seen.add(chunk)
                    results.append(chunk)
        return results[:top_k]

    # ── 策略 6：上下文壓縮 ──────────────────

    def retrieve_contextual_compression(self, query: str, top_k: int) -> list[str]:
        chunks = self.retrieve_basic_similarity(query, top_k)
        compressed = []
        for chunk in chunks:
            try:
                result = self._llm_complete(
                    f"從以下文本中提取與問題「{query}」最相關的1-2句話：\n\n{chunk}",
                    max_tokens=150, temperature=0,
                )
                compressed.append(result)
            except Exception:
                compressed.append(chunk[:300])
        return compressed

    # ── 策略 7：父子文檔 ────────────────────

    def retrieve_parent_child(self, query: str, top_k: int) -> list[str]:
        full_text    = ' '.join(self._store.chunks)
        small_chunks = split_text(full_text, chunk_size=300, overlap=50)
        small_index, _ = self._store.build_temp_index(small_chunks)

        qv = self._store.embed_text(query)
        _, idxs = small_index.search(qv, top_k)

        results, seen = [], set()
        for idx in idxs[0]:
            snippet = small_chunks[idx]
            for big in self._store.chunks:
                if snippet in big and big not in seen:
                    seen.add(big)
                    results.append(big)
                    break
        return results[:top_k]

    # ── 策略 8：HyDE ────────────────────────

    def retrieve_hyde(self, query: str, top_k: int) -> list[str]:
        try:
            hypothetical = self._llm_complete(
                f"請對以下問題給出一個假設性的答案（即使不確定）：\n{query}",
                max_tokens=200, temperature=0.7,
            )
        except Exception:
            hypothetical = query
        return self._chunks_by_idx(
            self._store.semantic_search(hypothetical, top_k)
        )


# ══════════════════════════════════════════════════════════════
# 6. RAG 問答引擎（整合入口）
# ══════════════════════════════════════════════════════════════

class RAGEngine:
    """
    對外公開兩個動作：
      - load_pdf(path) → 狀態訊息字串
      - ask(query, strategy, top_k) → QAResult
    """

    def __init__(self, api_key: str):
        llm   = Groq(api_key=api_key)
        model = SentenceTransformer(EMBEDDING_MODEL)
        self._store     = VectorStore(model)
        self._retriever = Retriever(self._store, llm)
        self._llm       = llm
        self.page_count  = 0
        self.chunk_count = 0

    def load_pdf(self, pdf_path: str) -> str:
        try:
            full_text, self.page_count = extract_pdf_text(pdf_path)
            chunks = split_text(full_text)
            self._store.build(chunks)
            self.chunk_count = len(chunks)
            return (
                f"✅ 成功載入！共 **{self.page_count}** 頁，"
                f"分割為 **{self.chunk_count}** 個片段。"
            )
        except Exception as e:
            return f"❌ 載入失敗：{e}"

    def ask(self, query: str, strategy: str, top_k: int = 3) -> QAResult:
        if not self._store.chunks:
            return QAResult(question=query, answer="❌ 請先上傳 PDF 檔案！")

        method_name = STRATEGIES.get(strategy, "retrieve_basic_similarity")
        retriever_fn: Callable = getattr(self._retriever, method_name)
        sources = retriever_fn(query, top_k)

        context = "\n\n---\n\n".join(sources)
        prompt  = (
            "請根據以下上下文回答問題。如果上下文中沒有相關資訊，請說明無法回答。\n\n"
            f"上下文：\n{context}\n\n問題：{query}\n\n請用繁體中文詳細回答："
        )
        try:
            resp = self._llm.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": "你是專業的文件分析助手。"},
                    {"role": "user",   "content": prompt},
                ],
                max_tokens=MAX_ANSWER_TOKENS,
                temperature=0.3,
            )
            answer = resp.choices[0].message.content
        except Exception as e:
            answer = f"❌ 生成答案失敗：{e}"

        return QAResult(question=query, strategy=strategy,
                        answer=answer, sources=sources)


# ══════════════════════════════════════════════════════════════
# 7. Session State 管理
# ══════════════════════════════════════════════════════════════

def _init_state() -> None:
    defaults = {
        "engine":    None,
        "pdf_ready": False,
        "load_msg":  "",
        "result":    QAResult(),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ══════════════════════════════════════════════════════════════
# 8. UI 元件
# ══════════════════════════════════════════════════════════════

def render_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def render_hero() -> None:
    st.markdown("""
    <div class="hero">
      <h1>🤖 多策略 RAG PDF 問答系統</h1>
      <p>8 種檢索策略 × Groq Llama 3.1 × 語意向量搜尋 — 智能解析您的文件</p>
    </div>
    """, unsafe_allow_html=True)


def render_sidebar() -> tuple[str, str, int]:
    """回傳 (api_key, selected_strategy, top_k)"""
    with st.sidebar:
        st.markdown("## ⚙️ 系統設定")
        api_key = st.text_input(
            "Groq API Key", type="password", placeholder="gsk_...",
            help="前往 https://console.groq.com 取得免費 API Key",
        )

        st.markdown("---")
        st.markdown("## 📤 上傳 PDF")
        uploaded = st.file_uploader("選擇 PDF 檔案", type=["pdf"])

        if st.button("🚀 載入文件", use_container_width=True, type="primary"):
            _handle_pdf_upload(api_key, uploaded)

        if st.session_state.load_msg:
            if "✅" in st.session_state.load_msg:
                st.success(st.session_state.load_msg)
            else:
                st.error(st.session_state.load_msg)

        st.markdown("---")
        st.markdown("## 🎯 RAG 策略")
        strategy = st.selectbox("選擇策略", list(STRATEGIES.keys()), index=0)
        top_k    = st.slider("檢索片段數量 (Top-K)", 1, 10, 3)

        st.markdown("---")
        _render_strategy_table()

    return api_key, strategy, top_k


def _handle_pdf_upload(api_key: str, uploaded) -> None:
    if not api_key:
        st.error("請先輸入 Groq API Key")
        return
    if uploaded is None:
        st.warning("請先選擇 PDF 檔案")
        return

    with st.spinner("正在解析 PDF 並建立索引…"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name
        try:
            engine = RAGEngine(api_key=api_key)
            msg    = engine.load_pdf(tmp_path)
            if "✅" in msg:
                st.session_state.engine    = engine
                st.session_state.pdf_ready = True
            st.session_state.load_msg = msg
        finally:
            os.unlink(tmp_path)


def _render_strategy_table() -> None:
    st.markdown("""
### 📖 策略說明
| # | 名稱 | 方法 |
|---|------|------|
| 1 | 基礎語意 | 向量相似度 |
| 2 | TF-IDF | 詞頻統計 |
| 3 | 混合搜尋 | 語意＋關鍵詞 |
| 4 | 重新排序 | LLM 評分 |
| 5 | 多查詢 | 生成多角度問題 |
| 6 | 上下文壓縮 | LLM 提取摘要 |
| 7 | 父子文檔 | 小→大上下文 |
| 8 | HyDE | 先生成假設答案 |
""")


def render_question_area() -> tuple[str, bool]:
    """回傳 (question, should_ask)"""
    st.markdown("### 💬 提問")
    col_q, col_btn = st.columns([5, 1])
    with col_q:
        question = st.text_area(
            "輸入問題", placeholder="例如：這份文件的主要內容是什麼？",
            height=100, label_visibility="collapsed",
        )
    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        ask_clicked = st.button("🔍 提問", use_container_width=True, type="primary")

    st.markdown("**範例問題：**")
    cols = st.columns(len(EXAMPLE_QUESTIONS))
    for col, ex in zip(cols, EXAMPLE_QUESTIONS):
        if col.button(ex, use_container_width=True):
            question    = ex
            ask_clicked = True

    return question, ask_clicked


def render_result(result: QAResult) -> None:
    if not result.answer:
        return

    st.markdown("### 💡 AI 回答")
    st.markdown(
        f'<span class="badge">策略：{result.strategy}</span>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="answer-box">{result.answer}</div>',
        unsafe_allow_html=True,
    )

    if result.sources:
        with st.expander(f"📚 查看檢索到的 {len(result.sources)} 個文本片段",
                         expanded=False):
            for i, chunk in enumerate(result.sources, 1):
                st.markdown(
                    f'<div class="source-chunk">'
                    f'<div class="chunk-label">片段 {i}</div>'
                    f'{chunk}</div>',
                    unsafe_allow_html=True,
                )


# ══════════════════════════════════════════════════════════════
# 9. 主程式
# ══════════════════════════════════════════════════════════════

def main() -> None:
    st.set_page_config(
        page_title="多策略 RAG PDF 問答系統",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    render_css()
    _init_state()

    _, strategy, top_k = render_sidebar()

    render_hero()
    question, should_ask = render_question_area()
    st.markdown("---")

    if should_ask:
        if not question.strip():
            st.warning("⚠️ 請輸入問題")
        elif not st.session_state.pdf_ready or st.session_state.engine is None:
            st.error("❌ 請先在左側上傳並載入 PDF 文件")
        else:
            with st.spinner(f"使用「{strategy}」策略搜尋中…"):
                st.session_state.result = st.session_state.engine.ask(
                    question, strategy, top_k
                )

    render_result(st.session_state.result)


if __name__ == "__main__":
    main()
