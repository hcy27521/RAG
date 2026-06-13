import os
import re
import numpy as np
import faiss
from openai import OpenAI
from typing import List, Tuple, Optional
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ========== 配置 ==========
DEEPSEEK_API_KEY = "sk-26fba7a9de2748fea086c6c9b1f59f84"
PAPERS_DIR = "./papers"
CHUNK_SIZE = 1000        # 增大到 1000 字符
OVERLAP = 150            # 增加重叠
TOP_K = 5
CHAT_MODEL = "deepseek-chat"

# 初始化 DeepSeek 客户端
client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com/v1")

# 加载增强版 embedding 模型
print("加载 embedding 模型...")
# 可选：'BAAI/bge-large-en-v1.5' (英文优化) 或 'paraphrase-multilingual-MiniLM-L12-v2' (多语言)
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
print("模型加载完成")

# ========== 1. PDF 文本提取 ==========
def extract_text_with_pymupdf(pdf_path: str) -> str:
    """使用 pymupdf 提取文本（备用方案）"""
    try:
        import pymupdf
        text = ""
        doc = pymupdf.open(pdf_path)
        for page in doc:
            text += page.get_text()
        return text
    except ImportError:
        return ""

def extract_text_from_pdf(pdf_path: str) -> str:
    """增强版 PDF 提取：pdfplumber + pymupdf 双引擎"""
    import pdfplumber
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        print(f"pdfplumber 读取失败: {e}")
    
    # 如果提取失败或字符数太少，尝试 pymupdf
    if len(text) < 500:
        text = extract_text_with_pymupdf(pdf_path)
    
    return text

def fixed_chunking(text: str, chunk_size: int = 1500, overlap: int = 300) -> List[str]:
    """
    基于段落聚合的分块，保证每个块包含完整段落
    chunk_size: 目标字符数
    overlap: 块之间的重叠字符数
    """
    # 按两个以上换行符分割段落
    paragraphs = re.split(r'\n\s*\n', text)
    # 过滤太短的段落（如页码、单行标题、图表标记）
    paragraphs = [p.strip() for p in paragraphs if len(p.strip()) > 80]
    
    # 如果没有有效段落，则按字符直接切分（回退方案）
    if not paragraphs:
        return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]
    
    chunks = []
    current_chunk = []
    current_len = 0
    
    for para in paragraphs:
        para_len = len(para)
        if current_len + para_len <= chunk_size:
            current_chunk.append(para)
            current_len += para_len
        else:
            # 保存当前块
            if current_chunk:
                chunks.append("\n\n".join(current_chunk))
            # 重叠部分：取上一块末尾若干段落，总长度不超过 overlap
            overlap_paras = []
            overlap_len = 0
            for p in reversed(current_chunk):
                if overlap_len + len(p) <= overlap:
                    overlap_paras.insert(0, p)
                    overlap_len += len(p)
                else:
                    break
            current_chunk = overlap_paras + [para]
            current_len = overlap_len + para_len
    
    if current_chunk:
        chunks.append("\n\n".join(current_chunk))
    
    # 如果仍然只有一个块且太大，则强制按字符切分（避免无限递归）
    if len(chunks) == 1 and len(chunks[0]) > chunk_size * 1.5:
        long_text = chunks[0]
        forced_chunks = []
        step = chunk_size - overlap
        for i in range(0, len(long_text), step):
            forced_chunks.append(long_text[i:i+chunk_size])
        return forced_chunks
    
    return chunks

def load_and_chunk_papers(papers_dir: str) -> Tuple[List[str], List[str]]:
    all_chunks = []
    sources = []
    for filename in os.listdir(papers_dir):
        if filename.lower().endswith('.pdf'):
            path = os.path.join(papers_dir, filename)
            print(f"正在处理: {filename}")
            full_text = extract_text_from_pdf(path)
            if not full_text or len(full_text) < 200:
                print(f"警告: {filename} 提取文本过少 ({len(full_text)} 字符)，跳过。")
                continue
            print(f"  提取文本长度: {len(full_text)} 字符")
            chunks = fixed_chunking(full_text, chunk_size=1500, overlap=300)
            all_chunks.extend(chunks)
            sources.extend([filename] * len(chunks))
            print(f"  -> 语义分块: {len(chunks)} 个块")
    return all_chunks, sources

# ========== 2. 向量数据库构建 ==========
def get_embeddings(texts: List[str]) -> np.ndarray:
    embeddings = embedding_model.encode(texts, show_progress_bar=True, batch_size=32)
    return np.array(embeddings).astype('float32')

def build_vector_index(chunks: List[str]) -> faiss.IndexFlatL2:
    print(f"正在为 {len(chunks)} 个文本块生成向量...")
    embeddings = get_embeddings(chunks)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    print("向量索引构建完成")
    return index, embeddings

# ========== 3. 检索与生成 ==========
def retrieve(query: str, index: faiss.IndexFlatL2, chunks: List[str], top_k: int = TOP_K) -> List[str]:
    query_emb = get_embeddings([query])
    distances, indices = index.search(query_emb, top_k)
    return [chunks[i] for i in indices[0]]

def build_rag_prompt(query: str, contexts: List[str]) -> str:
    context_str = "\n\n---\n\n".join(contexts)
    return f"""请严格基于以下提供的论文片段回答问题。如果片段中没有相关信息，请明确说"文档中未提及"。不要编造信息。

=== 参考文档 ===
{context_str}

=== 问题 ===
{query}

=== 回答 ===
"""

def rag_answer(query: str, index: faiss.IndexFlatL2, chunks: List[str]) -> str:
    relevant = retrieve(query, index, chunks)
    
    # 调试输出：打印前两个检索到的块的前200字符
    print("\n[DEBUG] 检索到的块样例:")
    for i, ctx in enumerate(relevant[:2]):
        print(f"  块{i+1}: {ctx[:200]}...")
    print("-" * 40)
    
    prompt = build_rag_prompt(query, relevant)
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )
    return response.choices[0].message.content

def direct_llm_answer(query: str) -> str:
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": query}],
        temperature=0.3
    )
    return response.choices[0].message.content

# ========== 4. 主程序 ==========
if __name__ == "__main__":
    if not os.path.exists(PAPERS_DIR):
        os.makedirs(PAPERS_DIR)
        print(f"请将5篇PDF论文放入 {PAPERS_DIR} 文件夹后重新运行。")
        exit(1)

    print("="*60)
    print("Step 1: 加载PDF并语义分块")
    print("="*60)
    chunks, sources = load_and_chunk_papers(PAPERS_DIR)
    if len(chunks) == 0:
        print("未找到任何PDF或提取文本失败，请检查文件。")
        exit(1)
    print(f"\n共获得 {len(chunks)} 个文本块")

    print("\n" + "="*60)
    print("Step 2: 构建向量索引")
    print("="*60)
    index, _ = build_vector_index(chunks)

    test_questions = [
        "根据这五篇论文，多巴胺在决策过程中主要影响了哪些方面？",
        "论文中提到，精神分裂症和抑郁症患者在风险决策中存在哪些神经机制异常？",
        "什么是 effort-based decision-making？论文中介绍了哪些实验范式？",
        "感知决策中的 trial-to-trial variability 具有什么样的时间结构？",
        "决策的神经机制更支持中央执行器模型还是分布式异层级模型？"
    ]

    print("\n" + "="*60)
    print("Step 3: RAG 系统测试")
    print("="*60)

    results = []

    for i, q in enumerate(test_questions, 1):
        print(f"\n问题 {i}: {q}")
        print("-" * 40)
        rag_res = rag_answer(q, index, chunks)
        print(f"【RAG 回答】\n{rag_res}")
        print("-" * 40)
        direct_res = direct_llm_answer(q)
        print(f"【纯 LLM 回答】\n{direct_res}")
        print("="*60)
        results.append((q, rag_res, direct_res))

    # 保存结果
    output_file = "rag_results_optimized.md"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("# RAG 系统优化版测试结果\n\n")
        f.write(f"共 {len(test_questions)} 个问题\n")
        f.write(f"文本块总数: {len(chunks)}\n\n")
        for i, (q, rag_ans, direct_ans) in enumerate(results, 1):
            f.write(f"## 问题 {i}\n\n")
            f.write(f"**问题**: {q}\n\n")
            f.write(f"### RAG 回答\n\n{rag_ans}\n\n")
            f.write(f"### 纯 LLM 回答\n\n{direct_ans}\n\n")
            f.write("---\n\n")
    print(f"\n结果已保存到 {output_file}")