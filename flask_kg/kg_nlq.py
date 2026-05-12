
import json
import re
from typing import Dict, List, Any

class KGNaturalLanguageQuery:
    """使用大模型将自然语言转换为知识图谱查询"""

    def __init__(self, neo4j_driver, deepseek_client):
        self.driver = neo4j_driver
        self.deepseek = deepseek_client

    def get_schema_info(self) -> Dict:
        """获取知识图谱的schema信息"""
        with self.driver.session() as session:
            # 获取节点标签
            labels_result = session.run(
                "MATCH (n) RETURN DISTINCT labels(n) as label, count(*) as count LIMIT 20"
            )
            labels = []
            for record in labels_result:
                label_list = record["label"]
                if label_list:
                    labels.append({
                        "label": label_list[0],
                        "count": record["count"]
                    })

            # 获取关系类型
            rels_result = session.run(
                "MATCH ()-[r]->() RETURN DISTINCT type(r) as type, count(*) as count LIMIT 30"
            )
            relations = [{"type": record["type"], "count": record["count"]} for record in rels_result]

            # 获取示例实体
            entities_result = session.run(
                "MATCH (n:concept) RETURN n.id as id, n.displayName as name LIMIT 20"
            )
            examples = []
            for record in entities_result:
                name = record.get("name") or record.get("id")
                if name:
                    examples.append(name)

            return {
                "node_types": labels,
                "relation_types": relations,
                "example_entities": examples[:15],
                "node_properties": ["id", "displayName", "description", "entity_type"]
            }

    def natural_language_to_cypher(self, user_question: str, schema: Dict) -> Dict:
        """使用大模型将自然语言转换为Cypher查询"""
        prompt = f"""
你是一个知识图谱查询专家。请将用户的自然语言问题转换为Cypher查询语句。

【知识图谱Schema信息】
节点类型：concept（概念节点）
- 每个节点有这些属性：id (唯一标识符), displayName (显示名称), description (详细描述), entity_type (实体类型)
- 示例实体：{', '.join(schema.get('example_entities', [])[:10])}

关系类型：
{json.dumps(schema.get('relation_types', [])[:10], ensure_ascii=False, indent=2)}

【重要规则】
1. 节点标签是 'concept'
2. 搜索时使用 'n.id' 或 'n.displayName' 字段
3. 使用 CONTAINS 进行模糊匹配（不区分大小写）
4. 返回完整节点以便获取描述信息
5. 每个查询添加 LIMIT 20

【查询模板示例】
- 搜索概念：MATCH (n:concept) WHERE toLower(n.displayName) CONTAINS toLower('关键词') RETURN n LIMIT 20
- 按ID查找：MATCH (n:concept {{id: '具体ID'}}) RETURN n
- 查找所有概念：MATCH (n:concept) RETURN n LIMIT 20

【用户问题】
{user_question}

【任务】
生成1-2个Cypher查询语句。返回JSON格式：
{{
    "queries": [
        {{
            "cypher": "MATCH (n:concept) WHERE toLower(n.displayName) CONTAINS toLower('关键词') RETURN n LIMIT 20",
            "description": "搜索相关概念",
            "priority": 1
        }}
    ]
}}

请确保使用正确的属性名：id, displayName, description。
"""

        try:
            response = self.deepseek.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system",
                     "content": "你是知识图谱查询专家。节点标签是concept，属性有id、displayName、description。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.2,
                max_tokens=800
            )

            result_text = response.choices[0].message.content
            json_match = re.search(r'\{.*\}', result_text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            else:
                return {"error": "无法解析查询", "raw": result_text}

        except Exception as e:
            print(f"NLQ转换错误: {e}")
            return {"error": str(e)}

    def execute_cypher(self, cypher_query: str) -> List[Dict]:
        """执行Cypher查询并返回结果"""
        try:
            with self.driver.session() as session:
                result = session.run(cypher_query)
                records = []
                for record in result:
                    record_dict = {}
                    for key, value in record.items():
                        if hasattr(value, 'get') and hasattr(value, 'labels'):
                            node_dict = dict(value)
                            node_dict['_labels'] = list(value.labels)
                            record_dict[key] = node_dict
                        elif hasattr(value, 'get'):
                            record_dict[key] = dict(value)
                        else:
                            record_dict[key] = value
                    records.append(record_dict)
                return records
        except Exception as e:
            print(f"Cypher执行错误: {e}")
            return []

    def format_results_for_llm(self, results: List[Dict], user_question: str) -> str:
        """将查询结果格式化为适合LLM阅读的文本"""
        if not results:
            return "未找到相关知识图谱信息。"

        formatted = f"🔍 针对「{user_question}」，从知识图谱中找到以下相关信息：\n\n"

        for i, result in enumerate(results[:10], 1):
            node = result.get('n') or result.get('concept')
            if not node:
                for key, value in result.items():
                    if isinstance(value, dict) and '_labels' in value:
                        node = value
                        break

            if node and isinstance(node, dict):
                concept_id = node.get('id', '未知')
                display_name = node.get('displayName', concept_id)
                description = node.get('description', '')
                entity_type = node.get('entity_type', 'concept')

                formatted += f"**{i}. {display_name}** ({entity_type})\n"

                if description:
                    desc_parts = description.split('<SEP>')
                    main_desc = desc_parts[0].strip()
                    if len(main_desc) > 300:
                        main_desc = main_desc[:300] + "..."
                    formatted += f"   📝 {main_desc}\n"

                formatted += f"   🔗 ID: {concept_id}\n\n"

        return formatted

    def simple_search(self, keyword: str) -> Dict:
        """简单的关键词搜索"""
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (n:concept)
                WHERE toLower(n.displayName) CONTAINS toLower($keyword) 
                   OR toLower(n.id) CONTAINS toLower($keyword)
                RETURN n
                LIMIT 15
                """,
                keyword=keyword
            )

            results = [{"n": dict(record["n"])} for record in result]

            if results:
                formatted = self.format_results_for_llm(results, keyword)
                return {
                    "success": True,
                    "has_data": True,
                    "raw_results": results,
                    "formatted_text": formatted
                }
            else:
                return {
                    "success": True,
                    "has_data": False,
                    "raw_results": [],
                    "formatted_text": f"未找到与「{keyword}」相关的概念。"
                }

    def query(self, user_question: str) -> Dict:
        """主查询函数"""
        words = re.findall(r'[A-Za-z]+|[\u4e00-\u9fff]+', user_question)
        english_keywords = [w for w in words if w.isalpha() and (w[0].isupper() or len(w) > 3)]

        if english_keywords:
            keyword = english_keywords[0]
            simple_result = self.simple_search(keyword)
            if simple_result["has_data"]:
                return simple_result

        schema = self.get_schema_info()
        nlq_result = self.natural_language_to_cypher(user_question, schema)

        if nlq_result.get("error"):
            return {
                "success": False,
                "has_data": False,
                "error": nlq_result["error"],
                "formatted_text": "未能理解查询，请尝试输入英文概念名称。",
                "raw_results": []
            }

        all_results = []
        queries = nlq_result.get("queries", [])

        for query_info in queries[:2]:
            cypher = query_info.get("cypher", "")
            if cypher:
                results = self.execute_cypher(cypher)
                if results:
                    all_results.extend(results)
                    break

        if all_results:
            formatted_text = self.format_results_for_llm(all_results, user_question)
            return {
                "success": True,
                "has_data": True,
                "raw_results": all_results,
                "formatted_text": formatted_text,
                "used_queries": queries
            }
        else:
            with self.driver.session() as session:
                sample = session.run("MATCH (n:concept) RETURN n.displayName as name LIMIT 10")
                examples = [record["name"] for record in sample if record["name"]]

            return {
                "success": True,
                "has_data": False,
                "raw_results": [],
                "formatted_text": f"未找到相关信息。\n\n💡 知识图谱中包含：{', '.join(examples[:8])}",
                "used_queries": queries
            }