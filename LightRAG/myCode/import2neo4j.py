
import os
import json
import xml.etree.ElementTree as ET
from neo4j import GraphDatabase

# Constants
WORKING_DIR = "./dickens"
BATCH_SIZE_NODES = 500
BATCH_SIZE_EDGES = 100

# Neo4j connection credentials
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "***"


def xml_to_json(xml_file):
    """解析 GraphML 文件为 JSON，并去重"""
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()

        namespace = {"": "http://graphml.graphdrawing.org/xmlns"}

        # 使用字典去重节点（保留最后出现的版本）
        nodes_dict = {}

        for node in root.findall(".//node", namespace):
            node_id = node.get("id").strip('"')

            entity_type_elem = node.find("./data[@key='d1']", namespace)
            description_elem = node.find("./data[@key='d2']", namespace)
            source_id_elem = node.find("./data[@key='d3']", namespace)

            # 从 entity_type 中提取干净的标签名
            entity_type = entity_type_elem.text.strip('"') if entity_type_elem is not None else ""
            # 如果 entity_type 包含引号或特殊字符，清理它
            entity_type = entity_type.replace('"', '').strip()

            node_data = {
                "id": node_id,
                "entity_type": entity_type,
                "description": description_elem.text if description_elem is not None else "",
                "source_id": source_id_elem.text if source_id_elem is not None else "",
                "displayName": node_id,  # 添加 displayName
            }
            nodes_dict[node_id] = node_data

        # 使用集合去重边
        edges_set = set()
        edges = []

        for edge in root.findall(".//edge", namespace):
            source = edge.get("source").strip('"')
            target = edge.get("target").strip('"')

            # 只保留在节点中的边
            if source not in nodes_dict or target not in nodes_dict:
                continue

            weight_elem = edge.find("./data[@key='d5']", namespace)
            description_elem = edge.find("./data[@key='d6']", namespace)
            keywords_elem = edge.find("./data[@key='d9']", namespace)
            source_id_elem = edge.find("./data[@key='d8']", namespace)

            # 创建边的唯一标识（双向去重）
            edge_key = tuple(sorted([source, target]))
            if edge_key in edges_set:
                continue
            edges_set.add(edge_key)

            weight_text = weight_elem.text if weight_elem is not None else "0.0"
            try:
                weight = float(weight_text)
            except (ValueError, TypeError):
                weight = 0.0

            edge_data = {
                "source": source,
                "target": target,
                "weight": weight,
                "description": description_elem.text if description_elem is not None else "",
                "keywords": keywords_elem.text if keywords_elem is not None else "",
                "source_id": source_id_elem.text if source_id_elem is not None else "",
            }
            edges.append(edge_data)

        nodes = list(nodes_dict.values())
        print(f"解析完成: {len(nodes)} 个唯一节点, {len(edges)} 个唯一边")
        return {"nodes": nodes, "edges": edges}

    except ET.ParseError as e:
        print(f"XML 解析错误: {e}")
        return None
    except Exception as e:
        print(f"发生错误: {e}")
        import traceback
        traceback.print_exc()
        return None


def convert_xml_to_json(xml_path, output_path):
    """Converts XML file to JSON and saves the output."""
    if not os.path.exists(xml_path):
        print(f"错误: 文件未找到 - {xml_path}")
        return None

    json_data = xml_to_json(xml_path)
    if json_data:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)
        print(f"JSON 文件已创建: {output_path}")
        return json_data
    else:
        print("创建 JSON 数据失败")
        return None


def clear_all_data(tx):
    """清空所有节点和关系"""
    result = tx.run("MATCH (n) DETACH DELETE n")
    summary = result.consume()
    print(f"已删除: {summary.counters.nodes_deleted} 个节点, {summary.counters.relationships_deleted} 个关系")


def create_indexes_and_constraints(tx):
    """创建索引和约束"""
    try:
        tx.run("DROP CONSTRAINT entity_id_unique IF EXISTS")
    except:
        pass

    try:
        # 创建唯一约束 - 使用 concept 标签
        tx.run("CREATE CONSTRAINT concept_id_unique IF NOT EXISTS FOR (c:concept) REQUIRE c.id IS UNIQUE")
        print("✓ concept ID 唯一约束已创建")
    except Exception as e:
        print(f"创建约束时出错（可能已存在）: {e}")

    try:
        # 创建索引
        tx.run("CREATE INDEX concept_displayname IF NOT EXISTS FOR (c:concept) ON (c.displayName)")
        print("✓ displayName 索引已创建")
    except Exception as e:
        print(f"创建索引时出错: {e}")


def import_nodes_batch(tx, nodes, batch_size):
    """批量导入节点 - 使用 concept 标签"""
    query = """
    UNWIND $nodes AS node
    CREATE (c:concept {
        id: node.id,
        entity_type: node.entity_type,
        description: node.description,
        source_id: node.source_id,
        displayName: node.displayName
    })
    RETURN count(c) as created
    """

    total = 0
    for i in range(0, len(nodes), batch_size):
        batch = nodes[i:i + batch_size]
        result = tx.run(query, {"nodes": batch})
        total += result.single()["created"]
        print(f"  节点进度: {min(i + batch_size, len(nodes))}/{len(nodes)}")

    return total


def import_edges_batch(tx, edges, batch_size):
    """批量导入边"""
    query = """
    UNWIND $edges AS edge
    MATCH (source:concept {id: edge.source})
    MATCH (target:concept {id: edge.target})
    CREATE (source)-[r:RELATED {
        weight: edge.weight,
        description: edge.description,
        keywords: edge.keywords,
        source_id: edge.source_id
    }]->(target)
    RETURN count(r) as created
    """

    total = 0
    for i in range(0, len(edges), batch_size):
        batch = edges[i:i + batch_size]
        result = tx.run(query, {"edges": batch})
        total += result.single()["created"]
        print(f"  边进度: {min(i + batch_size, len(edges))}/{len(edges)}")

    return total


def get_current_stats(tx):
    """获取当前数据库统计"""
    result = tx.run("""
        MATCH (n:concept)
        RETURN count(n) as nodes
    """)
    nodes = result.single()["nodes"]

    result = tx.run("""
        MATCH ()-[r:RELATED]->()
        RETURN count(r) as rels
    """)
    rels = result.single()["rels"]

    return nodes, rels


def main():
    # Paths
    xml_file = os.path.join(WORKING_DIR, "graph_chunk_entity_relation.graphml")
    json_file = os.path.join(WORKING_DIR, "graph_data.json")

    print("=" * 60)
    print("开始导入知识图谱到 Neo4j")
    print("=" * 60)

    # Convert XML to JSON
    print(f"\n📄 读取文件: {xml_file}")
    if not os.path.exists(xml_file):
        print(f"❌ 文件不存在: {xml_file}")
        return

    json_data = convert_xml_to_json(xml_file, json_file)
    if json_data is None:
        return

    nodes = json_data.get("nodes", [])
    edges = json_data.get("edges", [])

    print(f"\n📊 数据统计:")
    print(f"   节点: {len(nodes)}")
    print(f"   边: {len(edges)}")

    # 连接 Neo4j
    print(f"\n🔗 连接 Neo4j: {NEO4J_URI}")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))

    try:
        with driver.session() as session:
            # 1. 查看当前状态
            print("\n📊 当前数据库状态:")
            current_nodes, current_rels = session.execute_read(get_current_stats)
            print(f"   现有节点: {current_nodes}")
            print(f"   现有关系: {current_rels}")

            # 2. 清空所有数据
            print("\n🗑️  清空现有数据...")
            session.execute_write(clear_all_data)

            # 3. 创建约束和索引
            print("\n📌 创建约束和索引...")
            session.execute_write(create_indexes_and_constraints)

            # 4. 导入节点
            print(f"\n📥 导入节点 ({len(nodes)} 个)...")
            nodes_created = session.execute_write(
                import_nodes_batch, nodes, BATCH_SIZE_NODES
            )
            print(f"✅ 节点导入完成: {nodes_created} 个")

            # 5. 导入边
            print(f"\n📥 导入边 ({len(edges)} 个)...")
            edges_created = session.execute_write(
                import_edges_batch, edges, BATCH_SIZE_EDGES
            )
            print(f"✅ 边导入完成: {edges_created} 个")

            # 6. 验证结果
            print("\n🔍 验证导入结果:")
            final_nodes, final_rels = session.execute_read(get_current_stats)
            print(f"   最终节点数: {final_nodes} (期望: {len(nodes)})")
            print(f"   最终关系数: {final_rels} (期望: {len(edges)})")

            if final_nodes == len(nodes) and final_rels == len(edges):
                print("\n✅ 导入成功！数据完全匹配！")
            else:
                print(f"\n⚠️  数据不完全匹配:")
                if final_nodes != len(nodes):
                    print(f"   节点差异: {final_nodes - len(nodes)}")
                if final_rels != len(edges):
                    print(f"   关系差异: {final_rels - len(edges)}")

    except Exception as e:
        print(f"\n❌ 发生错误: {e}")
        import traceback
        traceback.print_exc()

    finally:
        driver.close()
        print("\n🔌 Neo4j 连接已关闭")
        print("=" * 60)


if __name__ == "__main__":
    main()