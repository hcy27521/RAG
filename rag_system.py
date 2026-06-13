import os
import re
import time
import numpy as np
import faiss
from openai import OpenAI
from typing import List, Tuple
import pdfplumber
from sentence_transformers import SentenceTransformer

# ========== 配置 ==========
DEEPSEEK_API_KEY = "sk-26fba7a9de2748fea086c6c9b1f59f84"   # 请确认是你自己的 key
PAPERS_DIR = "./papers"
CHUNK_SIZE = 800
OVERLAP = 100
TOP_K = 4
CHAT_MODEL = "deepseek-chat"

# 初始化 DeepSeek 客户端（仅用于对话生成）
client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com/v1")

# 加载本地 embedding 模型（首次会下载）
print("加载 embedding 模型...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
print("模型加载完成")

# ========== 1. PDF 文本提取 ==========
def extract_text_from_pdf(pdf_path: str) -> str:
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        print(f"读取 {pdf_path} 时出错: {e}")
    return text

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> List[str]:
    paragraphs = re.split(r'\n\s*\n', text)
    chunks = []
    current_chunk = ""
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if len(current_chunk) + len(para) + 1 <= chunk_size:
            if current_chunk:
                current_chunk += "\n\n" + para
            else:
                current_chunk = para
        else:
            if current_chunk:
                chunks.append(current_chunk)
            overlap_text = current_chunk[-overlap:] if len(current_chunk) > overlap else current_chunk
            current_chunk = overlap_text + "\n\n" + para if overlap_text else para
    if current_chunk:
        chunks.append(current_chunk)
    return chunks

def load_and_chunk_papers(papers_dir: str) -> Tuple[List[str], List[str]]:
    all_chunks = []
    sources = []
    for filename in os.listdir(papers_dir):
        if filename.lower().endswith('.pdf'):
            path = os.path.join(papers_dir, filename)
            print(f"正在处理: {filename}")
            full_text = extract_text_from_pdf(path)
            if not full_text:
                print(f"警告: {filename} 未提取到文本，跳过。")
                continue
            chunks = chunk_text(full_text)
            all_chunks.extend(chunks)
            sources.extend([filename] * len(chunks))
            print(f"  -> 提取了 {len(chunks)} 个文本块 (总字符: {len(full_text)})")
    return all_chunks, sources

# ========== 2. 向量数据库构建（使用本地 embedding）==========
def get_embeddings(texts: List[str]) -> np.ndarray:
    """使用本地 sentence-transformers 模型生成向量"""
    embeddings = embedding_model.encode(texts, show_progress_bar=True)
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
    return f"""请严格基于以下提供的论文片段回答问题。如果片段中没有相关信息，请明确说“文档中未提及”。不要编造信息。

=== 参考文档 ===
{context_str}

=== 问题 ===
{query}

=== 回答 ===
"""

def rag_answer(query: str, index: faiss.IndexFlatL2, chunks: List[str]) -> str:
    relevant = retrieve(query, index, chunks)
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
    print("Step 1: 加载PDF并分块")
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
        "根据这五篇论文，多巴胺在决策过程中主要影响了哪些方面？请结合具体论文内容说明。",
        "论文中提到，精神疾病（如精神分裂症、抑郁症）患者的风险决策存在哪些神经机制异常？",
        "什么是“effort-based decision-making”？论文中介绍了哪些实验范式来衡量个体对努力的敏感性？",
        "感知决策（perceptual decision-making）中的试次间变异性（trial-to-trial variability）具有什么样的时间结构？为什么这种结构很重要？",
        "综合这些论文，你认为决策的神经机制更支持“中央执行器”模型还是“分布式异层级”模型？请给出理由。"
    ]

    print("\n" + "="*60)
    print("Step 3: RAG 系统测试（共5个问题）")
    print("="*60)

    results = []  # 存储每个问题的结果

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

    # 保存结果到 Markdown 文件
    output_file = "rag_results.md"
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("# RAG 系统测试结果\n\n")
        f.write(f"**测试时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**文档数量**: 5篇PDF\n")
        f.write(f"**文本块总数**: {len(chunks)}\n\n")
        f.write("## 问题与回答\n\n")
        for i, (q, rag_ans, direct_ans) in enumerate(results, 1):
            f.write(f"### 问题 {i}\n\n")
            f.write(f"**问题**: {q}\n\n")
            f.write(f"#### RAG 回答\n\n{rag_ans}\n\n")
            f.write(f"#### 纯 LLM 回答\n\n{direct_ans}\n\n")
            f.write("---\n\n")
    print(f"\n结果已保存到 {output_file}")