
from neo4j import GraphDatabase
from typing import Dict, List, Any


class KnowledgeGraphQuery:
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def get_node_types(self) -> List[str]:
        """获取所有节点类型"""
        with self.driver.session() as session:
            result = session.run(
                "MATCH (n) RETURN DISTINCT labels(n) as types, count(*) as count"
            )
            return [record["types"][0] for record in result if record["types"]]

    def get_relation_types(self) -> List[str]:
        """获取所有关系类型"""
        with self.driver.session() as session:
            result = session.run(
                "MATCH ()-[r]->() RETURN DISTINCT type(r) as rel_type, count(*) as count"
            )
            return [record["rel_type"] for record in result]

    def get_entity_relations(self, entity_name: str) -> Dict:
        """获取实体的关系网络"""
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (n:concept)-[r]-(m:concept)
                WHERE toLower(n.displayName) CONTAINS toLower($entity_name) 
                   OR toLower(n.id) CONTAINS toLower($entity_name)
                RETURN n, r, m
                LIMIT 50
                """,
                entity_name=entity_name
            )

            nodes = {}
            relations = []

            for record in result:
                source_node = record["n"]
                target_node = record["m"]
                relationship = record["r"]

                source_labels = list(source_node.labels) if hasattr(source_node, 'labels') else []
                target_labels = list(target_node.labels) if hasattr(target_node, 'labels') else []

                source_name = source_node.get("displayName") or source_node.get("id") or str(source_node.id)
                target_name = target_node.get("displayName") or target_node.get("id") or str(target_node.id)

                source_id = source_node.get("id") or str(source_node.id)
                if source_id not in nodes:
                    nodes[source_id] = {
                        "id": source_id,
                        "name": source_name,
                        "displayName": source_node.get("displayName", source_name),
                        "labels": source_labels,
                        "category": source_labels[0] if source_labels else "concept"
                    }

                target_id = target_node.get("id") or str(target_node.id)
                if target_id not in nodes:
                    nodes[target_id] = {
                        "id": target_id,
                        "name": target_name,
                        "displayName": target_node.get("displayName", target_name),
                        "labels": target_labels,
                        "category": target_labels[0] if target_labels else "concept"
                    }

                rel_type = relationship.type if hasattr(relationship, 'type') else str(relationship.type)

                relations.append({
                    "source": source_id,
                    "target": target_id,
                    "type": rel_type,
                    "label": rel_type
                })

            return {
                "nodes": list(nodes.values()),
                "relations": relations,
                "total_nodes": len(nodes),
                "total_relations": len(relations)
            }

    def get_graph_statistics(self) -> Dict:
        """获取图谱统计信息"""
        with self.driver.session() as session:
            node_count = session.run("MATCH (n) RETURN count(n) as count").single()["count"]
            rel_count = session.run("MATCH ()-[r]->() RETURN count(r) as count").single()["count"]
            node_types = session.run(
                "MATCH (n) RETURN labels(n) as label, count(*) as count"
            ).data()
            rel_types = session.run(
                "MATCH ()-[r]->() RETURN type(r) as type, count(*) as count"
            ).data()

            return {
                "total_nodes": node_count,
                "total_relations": rel_count,
                "node_types": node_types,
                "relation_types": rel_types
            }