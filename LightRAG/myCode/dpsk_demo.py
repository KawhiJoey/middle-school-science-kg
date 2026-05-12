
import os
import asyncio
import inspect
import shutil
import requests
import numpy as np
from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_complete_if_cache
from lightrag.utils import EmbeddingFunc

WORKING_DIR = "./dickens"

# 配置 Ollama 嵌入模型
OLLAMA_EMBED_MODEL = "nomic-embed-text"
OLLAMA_URL = "http://localhost:11434/api/embeddings"

# 模型维度
EMBED_DIM = 768

# 增量模式配置
INCREMENTAL_MODE = True
DOCUMENTS_TO_ADD = ["./p81.txt", "./p82.txt","./p9.txt","./c91.txt","./c92txt","./b71.txt","./b72.txt","./b81.txt","./b82.txt"]


# ----------------------
# LLM：DeepSeek Chat
# ----------------------
async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
    if system_prompt is None:
        system_prompt = """你是一个专业的文本分析助手，专门处理中文物理教材。
请始终用中文回答问题。
在提取实体和关系时，必须使用原文中的中文名称，不要翻译成英文。
实体名称保持原样（如"光的反射定律"、"入射角"等），关系描述使用中文。"""

    unsupported_params = ["response_format", "tools", "tool_choice", "seed", "logit_bias", "user"]
    for param in unsupported_params:
        kwargs.pop(param, None)

    supported_params = {
        "model": "deepseek-chat",
        "prompt": prompt,
        "system_prompt": system_prompt,
        "history_messages": history_messages,
        "api_key": "***",
        "base_url": "https://api.deepseek.com/v1",
        "temperature": 0.1,
        "max_tokens": 2048
    }

    for opt in ["top_p", "frequency_penalty", "presence_penalty"]:
        if opt in kwargs:
            supported_params[opt] = kwargs[opt]

    try:
        return await openai_complete_if_cache(**supported_params)
    except Exception as e:
        print(f"LLM API 错误: {e}")
        return "抱歉，我暂时无法回答这个问题。"


# ----------------------
# 嵌入函数：Ollama nomic-embed-text
# ----------------------
class OllamaEmbedding:
    def __init__(self, model_name, base_url, batch_size=3):
        self.model_name = model_name
        self.base_url = base_url
        self.batch_size = batch_size
        self.embedding_dim = EMBED_DIM

    async def __call__(self, texts):
        processed_texts = []
        for t in texts:
            if t is None or not str(t).strip():
                processed_texts.append(" ")
            else:
                text = str(t).strip()
                if len(text) > 2000:
                    text = text[:2000]
                processed_texts.append(text)

        print(f"📊 正在生成 {len(processed_texts)} 个文本的嵌入向量...")

        all_embeddings = []
        for i in range(0, len(processed_texts), self.batch_size):
            batch = processed_texts[i:i + self.batch_size]
            batch_embeddings = await self._get_batch_embeddings(batch)
            all_embeddings.extend(batch_embeddings)
            if i + self.batch_size < len(processed_texts):
                print(f"   进度: {min(i + self.batch_size, len(processed_texts))}/{len(processed_texts)}")

        print(f"✅ 嵌入生成完成")
        return np.array(all_embeddings, dtype=np.float32)

    async def _get_batch_embeddings(self, texts):
        loop = asyncio.get_event_loop()

        def get_single_embedding(text):
            try:
                response = requests.post(
                    self.base_url,
                    json={"model": self.model_name, "prompt": text},
                    timeout=60
                )
                if response.status_code == 200:
                    result = response.json()
                    embedding = result.get("embedding", [])
                    if len(embedding) != self.embedding_dim:
                        print(f"⚠️  维度不匹配: 期望{self.embedding_dim}, 实际{len(embedding)}")
                        if len(embedding) < self.embedding_dim:
                            embedding = embedding + [0.0] * (self.embedding_dim - len(embedding))
                        else:
                            embedding = embedding[:self.embedding_dim]
                    return embedding
                else:
                    print(f"⚠️  Embedding 请求失败 ({response.status_code}): {text[:50]}...")
                    return [0.0] * self.embedding_dim
            except Exception as e:
                print(f"⚠️  Embedding 错误: {e}")
                return [0.0] * self.embedding_dim

        tasks = [loop.run_in_executor(None, get_single_embedding, text) for text in texts]
        embeddings = await asyncio.gather(*tasks)
        return embeddings


# 全局嵌入实例
_embedding_instance = None


def get_embedding_func():
    global _embedding_instance
    if _embedding_instance is None:
        _embedding_instance = OllamaEmbedding(
            model_name=OLLAMA_EMBED_MODEL,
            base_url=OLLAMA_URL,
            batch_size=3
        )
    return _embedding_instance


async def embedding_func(texts):
    embedder = get_embedding_func()
    return await embedder(texts)


# ----------------------
# 初始化 RAG（每次都创建新实例）
# ----------------------
# 关键修复：不保存全局 RAG 实例，每次都创建新的
# 这样可以避免锁绑定到旧事件循环的问题

async def create_new_rag():
    """创建全新的 RAG 实例（不使用缓存）"""
    embedder = OllamaEmbedding(
        model_name=OLLAMA_EMBED_MODEL,
        base_url=OLLAMA_URL,
        batch_size=3
    )

    rag = LightRAG(
        working_dir=WORKING_DIR,
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=embedder.embedding_dim,
            max_token_size=8192,
            func=embedding_func
        )
    )
    await rag.initialize_storages()
    return rag


# 保留旧的函数以兼容其他代码
async def initialize_rag():
    return await create_new_rag()


# ----------------------
# 测试 Ollama 连接
# ----------------------
async def test_ollama_connection():
    try:
        loop = asyncio.get_event_loop()

        def test_request():
            response = requests.post(
                OLLAMA_URL,
                json={"model": OLLAMA_EMBED_MODEL, "prompt": "测试中文文本"},
                timeout=10
            )
            if response.status_code == 200:
                result = response.json()
                embedding = result.get("embedding", [])
                print(f"✅ Ollama 连接成功")
                print(f"   模型: {OLLAMA_EMBED_MODEL}")
                print(f"   维度: {len(embedding)}")
                return True
            else:
                print(f"❌ Ollama 响应异常: {response.status_code}")
                print(f"   请确保模型已下载: ollama pull {OLLAMA_EMBED_MODEL}")
                return False

        is_ok = await loop.run_in_executor(None, test_request)
        return is_ok

    except requests.exceptions.ConnectionError:
        print("❌ 无法连接到 Ollama，请确保 Ollama 正在运行")
        return False
    except Exception as e:
        print(f"❌ 连接测试失败: {e}")
        return False


# ----------------------
# 检查文档编码
# ----------------------
def check_document_encoding(doc_path):
    try:
        encodings = ['utf-8', 'gbk', 'gb2312', 'utf-16']
        for enc in encodings:
            try:
                with open(doc_path, 'r', encoding=enc) as f:
                    content = f.read()
                    if '�' not in content and len(content) > 0:
                        print(f"✅ 文档编码: {enc}")
                        return content, enc
            except:
                continue

        with open(doc_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
            print(f"⚠️  使用 utf-8 (忽略错误) 读取文档")
            return content, 'utf-8'
    except Exception as e:
        print(f"❌ 无法读取文档: {e}")
        return None, None


# ----------------------
# 显示 KG 统计信息
# ----------------------
def show_kg_stats():
    import json

    entities_file = os.path.join(WORKING_DIR, "full_entities.json")
    relations_file = os.path.join(WORKING_DIR, "full_relations.json")
    docs_file = os.path.join(WORKING_DIR, "full_docs.json")

    stats = {}
    if os.path.exists(entities_file):
        with open(entities_file, 'r', encoding='utf-8') as f:
            entities = json.load(f)
            stats['实体数'] = len(entities)

    if os.path.exists(relations_file):
        with open(relations_file, 'r', encoding='utf-8') as f:
            relations = json.load(f)
            stats['关系数'] = len(relations)

    if os.path.exists(docs_file):
        with open(docs_file, 'r', encoding='utf-8') as f:
            docs = json.load(f)
            stats['文档数'] = len(docs)

    print("\n📊 当前 KG 统计:")
    for key, value in stats.items():
        print(f"   {key}: {value}")


# ----------------------
# 输出流
# ----------------------
async def print_stream(stream):
    async for chunk in stream:
        if chunk:
            print(chunk, end="", flush=True)


# ----------------------
# 主程序
# ----------------------
async def main():
    print("=" * 50)
    print("LightRAG with DeepSeek + nomic-embed-text")
    print("中文物理教材知识图谱生成")
    print(f"模式: {'增量添加' if INCREMENTAL_MODE else '全新构建'}")
    print("=" * 50)

    if not INCREMENTAL_MODE and os.path.exists(WORKING_DIR):
        print(f"🗑️  清理旧数据: {WORKING_DIR}")
        shutil.rmtree(WORKING_DIR)

    os.makedirs(WORKING_DIR, exist_ok=True)

    if INCREMENTAL_MODE and os.path.exists(WORKING_DIR):
        print("\n📚 现有知识图谱状态:")
        show_kg_stats()

    if not await test_ollama_connection():
        return

    rag = None
    try:
        print("\n正在初始化 RAG...")
        rag = await create_new_rag()  # 使用新函数
        print(f"✅ RAG 初始化成功")
        print(f"   嵌入模型: {OLLAMA_EMBED_MODEL}")
        print(f"   嵌入维度: {get_embedding_func().embedding_dim}")

        successful_docs = []
        failed_docs = []

        for i, doc_path in enumerate(DOCUMENTS_TO_ADD, 1):
            print(f"\n{'=' * 50}")
            print(f"📄 处理文档 {i}/{len(DOCUMENTS_TO_ADD)}: {doc_path}")
            print('=' * 50)

            if not os.path.exists(doc_path):
                print(f"❌ 文档不存在: {doc_path}")
                failed_docs.append(doc_path)
                continue

            content, encoding = check_document_encoding(doc_path)
            if content is None:
                print(f"❌ 无法读取文档: {doc_path}")
                failed_docs.append(doc_path)
                continue

            print(f"📄 文档长度: {len(content)} 字符")
            print(f"📊 正在提取实体和关系...")
            await rag.ainsert(content)
            print(f"✅ 文档添加完成: {os.path.basename(doc_path)}")
            successful_docs.append(doc_path)

            if i < len(DOCUMENTS_TO_ADD):
                print("\n📊 当前 KG 状态:")
                show_kg_stats()

            await asyncio.sleep(2)

        print("\n" + "=" * 50)
        print("📊 添加完成统计:")
        print(f"   成功: {len(successful_docs)} 个文档")
        print(f"   失败: {len(failed_docs)} 个文档")
        if successful_docs:
            print("\n   成功添加的文档:")
            for doc in successful_docs:
                print(f"      - {os.path.basename(doc)}")
        if failed_docs:
            print("\n   失败的文档:")
            for doc in failed_docs:
                print(f"      - {doc}")
        print("=" * 50)

        print("\n📊 最终知识图谱统计:")
        show_kg_stats()

        query = "什么是光的反射定律？"
        print("\n" + "=" * 50)
        print(f"查询: {query}")
        print(f"模式: hybrid")
        print("=" * 50)

        try:
            resp = await rag.aquery(
                query,
                param=QueryParam(
                    mode="hybrid",
                    stream=True,
                    enable_rerank=False
                )
            )

            if inspect.isasyncgen(resp):
                await print_stream(resp)
            else:
                print(resp)
        except Exception as e:
            print(f"查询错误: {e}")
            resp = await rag.aquery(
                query,
                param=QueryParam(
                    mode="hybrid",
                    stream=False,
                    enable_rerank=False
                )
            )
            print(resp)

        print("\n" + "=" * 50)
        print("🎉 运行完成！")
        print(f"📂 KG 文件位置: {WORKING_DIR}")
        print("\n💡 提示：")
        print("   - 设置 INCREMENTAL_MODE = False 可以清空重建")
        print("   - 修改 DOCUMENTS_TO_ADD 列表可以添加更多文档")
        print("   - 已添加的文档会合并到同一个知识图谱中")
        print("=" * 50)

    except Exception as e:
        print(f"\n❌ 错误：{e}")
        import traceback
        traceback.print_exc()
    finally:
        if rag:
            await rag.finalize_storages()
            print("✅ 资源已清理")


if __name__ == "__main__":
    asyncio.run(main())