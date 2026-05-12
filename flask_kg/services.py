
from typing import Dict, Any, Optional, List
import threading
import uuid
import asyncio
import os
import re

import requests
from neo4j import GraphDatabase
from openai import OpenAI
from lightrag.llm.ollama import ollama_embed
from lightrag.llm.openai import openai_complete_if_cache
from lightrag.lightrag import LightRAG
from kg_query import KnowledgeGraphQuery
from kg_nlq import KGNaturalLanguageQuery

# Neo4j 配置
NEO4J_URI = os.getenv('NEO4J_URI', "bolt://localhost:7687")
NEO4J_USER = os.getenv('NEO4J_USER', "neo4j")
NEO4J_PASSWORD = os.getenv('NEO4J_PASSWORD', "***")

# DeepSeek 配置
DEEPSEEK_API_KEY = os.getenv('DEEPSEEK_API_KEY', "***")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"

# LightRAG 服务地址
LIGHTRAG_SERVICE_URL = "http://localhost:5005"

deepseek_client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)

# 全局单例
neo4j_driver = None
kg_queryer = None
kg_nlq = None

# 任务状态管理
processing_tasks = {}
task_lock = threading.Lock()


# ========== Neo4j 驱动 ==========
def get_neo4j_driver():
    global neo4j_driver
    if neo4j_driver is None:
        neo4j_driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=(NEO4J_USER, NEO4J_PASSWORD),
            max_connection_lifetime=3600,
            max_connection_pool_size=50,
            connection_acquisition_timeout=60
        )
        try:
            with neo4j_driver.session() as session:
                session.run("RETURN 1")
            print("Neo4j 连接成功")
        except Exception as e:
            print(f"Neo4j 连接失败: {e}")
            neo4j_driver = None
            raise
    return neo4j_driver


def get_kg_queryer():
    global kg_queryer
    if kg_queryer is None:
        kg_queryer = KnowledgeGraphQuery(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
    return kg_queryer


def get_kg_nlq():
    global kg_nlq
    if kg_nlq is None:
        kg_nlq = KGNaturalLanguageQuery(get_neo4j_driver(), deepseek_client)
    return kg_nlq


# ========== LightRAG 服务调用 ==========
def process_document_via_service(content: str, mode: str = "incremental") -> str:
    """通过 HTTP 调用 LightRAG 处理服务"""
    try:
        response = requests.post(
            f"{LIGHTRAG_SERVICE_URL}/process",
            json={"content": content, "mode": mode},
            timeout=10
        )
        if response.status_code == 202:
            return response.json()["task_id"]
        else:
            raise Exception(f"服务返回错误: {response.status_code}")
    except requests.exceptions.ConnectionError:
        raise Exception("LightRAG 处理服务未启动，请先运行 lightrag_service.py")


def check_processing_status(task_id: str) -> Dict:
    """查询处理状态"""
    try:
        response = requests.get(
            f"{LIGHTRAG_SERVICE_URL}/status/{task_id}",
            timeout=5
        )
        return response.json()
    except:
        return {"status": "error", "message": "无法连接到处理服务"}


# ========== 知识图谱查询 ==========
def translate_chinese_to_english(chinese_text: str) -> str:
    """中文术语翻译为英文"""
    if re.match(r'^[a-zA-Z\s\-_]+$', chinese_text.strip()):
        return chinese_text.strip()

    try:
        prompt = f"""请将以下中文知识概念翻译成对应的英文术语（只返回英文，不要任何解释）：

中文：{chinese_text}

要求：
1. 只返回一个最准确的英文术语
2. 如果是专有名词，保持首字母大写
3. 不要添加任何额外说明

英文："""
        response = deepseek_client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "你是一个专业术语翻译助手，只返回英文翻译结果。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=50
        )
        translated = response.choices[0].message.content.strip()
        translated = re.sub(r'[^\w\s\-]', '', translated)
        return translated if translated else chinese_text
    except Exception as e:
        print(f"翻译失败: {e}")
        return chinese_text


def query_knowledge_graph(user_question: str) -> Dict:
    """查询知识图谱"""
    try:
        nlq = get_kg_nlq()
        result = nlq.query(user_question)
        return {
            "has_data": result.get("has_data", False),
            "raw_data": result.get("raw_results", []),
            "formatted_text": result.get("formatted_text", ""),
            "question": user_question,
            "success": result.get("success", True)
        }
    except Exception as e:
        print(f"知识图谱查询错误: {e}")
        return {
            "has_data": False,
            "error": str(e),
            "formatted_text": f"知识图谱查询出错：{str(e)}"
        }


def build_prompt_with_context(user_question: str, kg_data: Dict) -> str:
    """构建带知识图谱上下文的提示词"""
    if kg_data.get("has_data"):
        context_section = f"""
【知识图谱查询结果】
用户问题：{user_question}

{kg_data.get('formatted_text', '无')}
"""
    else:
        context_section = """
【知识图谱查询状态】
当前查询未从知识图谱中检索到相关信息。
"""

    return f"""{context_section}

【用户问题】
{user_question}

【回答要求】
1. 回答要清晰、准确、有条理，适合中学生理解
2. 如果使用了知识图谱信息，用 📊 标记
3. 如果是你自己补充的知识，用 💡 标记
4. **数学公式必须使用标准 LaTeX 格式：**
   - 块级公式（独立成行）：用 \\[ 和 \\] 包裹
   - 行内公式：用 \\( 和 \\) 包裹
   - 希腊字母：\\rho, \\alpha, \\beta
   - 分数：\\frac{{分子}}{{分母}}
5. 回答可以适当分段，使用emoji增强可读性

【回答】
"""


def call_deepseek_api(prompt: str) -> str:
    """调用 DeepSeek API"""
    try:
        response = deepseek_client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": "你是一个专业的知识图谱问答助手。"
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=2000,
            stream=False
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"DeepSeek API调用失败: {e}")
        return f"抱歉，AI服务暂时不可用。错误信息：{str(e)}"