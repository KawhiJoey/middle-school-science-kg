import uuid
from datetime import datetime
from flask import Blueprint, render_template, request, jsonify, redirect, url_for
from flask_security import login_required, current_user, logout_user

from models import db, Conversation, Message
from services import (
    get_kg_queryer, get_kg_nlq, translate_chinese_to_english,
    query_knowledge_graph, build_prompt_with_context, call_deepseek_api,
    processing_tasks, process_document_via_service, check_processing_status
)

main_bp = Blueprint('main', __name__)

# ---------- 页面路由 ----------
@main_bp.route('/')
def index():
    return render_template('index.html')


@main_bp.route('/kg')
@login_required
def knowledge_graph():
    return render_template('kg.html', username=current_user.email)


@main_bp.route('/kg/visual')
@login_required
def knowledge_graph_visual():
    return render_template('kg_visual.html', username=current_user.email)


@main_bp.route('/upload', methods=['GET', 'POST'])
@login_required
def upload_file():
    if request.method == 'POST':
        if 'file' not in request.files:
            return jsonify({'error': '请选择文件'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': '未选择文件'}), 400

        if not file.filename.endswith('.txt'):
            return jsonify({'error': '仅支持 .txt 文件'}), 400

        try:
            content = file.read().decode('utf-8')
        except UnicodeDecodeError:
            try:
                file.seek(0)
                content = file.read().decode('gbk')
            except UnicodeDecodeError:
                return jsonify({'error': '文件编码不支持，请使用 UTF-8 或 GBK 编码'}), 400

        if len(content) > 5 * 1024 * 1024:
            return jsonify({'error': '文件大小不能超过 5MB'}), 400

        if not content.strip():
            return jsonify({'error': '文件内容为空'}), 400

        mode = request.form.get('mode', 'incremental')
        if mode not in ['new', 'incremental']:
            mode = 'incremental'

        task_id = str(uuid.uuid4())

        try:
            service_task_id = process_document_via_service(content, mode)
            processing_tasks[task_id] = {
                "service_task_id": service_task_id,
                "status": "processing",
                "message": "已提交到处理服务..."
            }
            return jsonify({
                'task_id': task_id,
                'message': '文件已接收，开始处理'
            }), 202
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    return render_template('upload.html', username=current_user.email)


@main_bp.route('/api/task/<task_id>')
@login_required
def task_status(task_id):
    task = processing_tasks.get(task_id)
    if not task:
        return jsonify({'error': '任务不存在'}), 404

    service_task_id = task.get("service_task_id")
    if service_task_id:
        status = check_processing_status(service_task_id)
        return jsonify(status)

    return jsonify(task)


@main_bp.route('/logout')
def logout():
    logout_user()
    return redirect(url_for('main.index'))


# ---------- 对话 API ----------
@main_bp.route('/api/chat', methods=['POST'])
@login_required
def chat():
    try:
        data = request.get_json()
        user_message = data.get('message', '').strip()
        if not user_message:
            return jsonify({'error': '消息不能为空'}), 400
        kg_data = query_knowledge_graph(user_message)
        prompt = build_prompt_with_context(user_message, kg_data)
        ai_response = call_deepseek_api(prompt)
        return jsonify({
            'success': True,
            'response': ai_response,
            'kg_used': kg_data.get('has_data', False)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ---------- 对话历史管理 ----------
@main_bp.route('/api/conversations', methods=['GET'])
@login_required
def get_conversations():
    conversations = Conversation.query.filter_by(user_id=current_user.id).order_by(Conversation.updated_at.desc()).all()
    return jsonify([{
        'id': c.id, 'title': c.title,
        'created_at': c.created_at.isoformat(),
        'updated_at': c.updated_at.isoformat()
    } for c in conversations])


@main_bp.route('/api/conversations', methods=['POST'])
@login_required
def create_conversation():
    data = request.get_json() or {}
    title = data.get('title', '新对话')
    conv = Conversation(user_id=current_user.id, title=title)
    db.session.add(conv)
    db.session.commit()
    return jsonify({
        'id': conv.id, 'title': conv.title,
        'created_at': conv.created_at.isoformat(),
        'updated_at': conv.updated_at.isoformat()
    }), 201


@main_bp.route('/api/conversations/<int:conversation_id>', methods=['PUT'])
@login_required
def rename_conversation(conversation_id):
    conv = Conversation.query.filter_by(id=conversation_id, user_id=current_user.id).first_or_404()
    data = request.get_json()
    conv.title = data.get('title', conv.title)
    db.session.commit()
    return jsonify({'status': 'ok'})


@main_bp.route('/api/conversations/<int:conversation_id>', methods=['DELETE'])
@login_required
def delete_conversation(conversation_id):
    conv = Conversation.query.filter_by(id=conversation_id, user_id=current_user.id).first_or_404()
    db.session.delete(conv)
    db.session.commit()
    return jsonify({'status': 'ok'})


@main_bp.route('/api/conversations/<int:conversation_id>/messages', methods=['GET'])
@login_required
def get_messages(conversation_id):
    conv = Conversation.query.filter_by(id=conversation_id, user_id=current_user.id).first_or_404()
    messages = Message.query.filter_by(conversation_id=conversation_id).order_by(Message.timestamp.asc()).all()
    return jsonify([{
        'role': m.role,
        'content': m.content,
        'timestamp': m.timestamp.isoformat()
    } for m in messages])


@main_bp.route('/api/conversations/<int:conversation_id>/messages', methods=['POST'])
@login_required
def save_message(conversation_id):
    conv = Conversation.query.filter_by(id=conversation_id, user_id=current_user.id).first_or_404()
    data = request.get_json()
    msg = Message(conversation_id=conversation_id, role=data['role'], content=data['content'])
    db.session.add(msg)
    conv.updated_at = datetime.utcnow()
    db.session.commit()
    return jsonify({'status': 'ok'}), 201


# ---------- 图谱 API ----------
@main_bp.route('/api/health')
def health_check():
    return jsonify({'status': 'ok', 'message': '服务运行正常'})


@main_bp.route('/api/graph/stats')
@login_required
def get_graph_stats():
    try:
        kg = get_kg_queryer()
        stats = kg.get_graph_statistics()
        return jsonify({
            'success': True,
            'stats': {
                'total_nodes': stats.get('total_nodes', 0),
                'total_relations': stats.get('total_relations', 0),
                'node_types': stats.get('node_types', []),
                'relation_types': stats.get('relation_types', [])
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@main_bp.route('/api/graph/total_count')
@login_required
def get_total_count():
    try:
        from services import get_neo4j_driver
        with get_neo4j_driver().session() as session:
            result = session.run("MATCH (n:concept) RETURN count(n) as total")
            total = result.single()["total"]
            return jsonify({'success': True, 'total': total})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@main_bp.route('/api/graph/query', methods=['POST'])
@login_required
def query_graph():
    try:
        data = request.get_json()
        query_type = data.get('type', 'sample')
        entity_name = data.get('entity', '')
        relation_type = data.get('relation', '')
        limit = min(data.get('limit', 50), 500)

        kg = get_kg_queryer()
        if query_type == 'entity' and entity_name:
            import re
            if re.search(r'[\u4e00-\u9fff]', entity_name):
                entity_name = translate_chinese_to_english(entity_name)
            result = kg.get_entity_relations(entity_name)
        elif query_type == 'relation' and relation_type:
            result = kg.query_by_relation_type(relation_type, limit)
        else:
            from services import get_neo4j_driver
            result = get_limited_graph(limit)

        formatted = format_for_echarts(result)
        return jsonify({
            'success': True,
            'data': formatted,
            'stats': {
                'nodes': len(formatted.get('nodes', [])),
                'edges': len(formatted.get('edges', []))
            }
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


# 辅助函数
def get_limited_graph(limit=100):
    from services import get_neo4j_driver
    if limit > 500: limit = 500
    with get_neo4j_driver().session() as session:
        nodes_result = session.run(
            "MATCH (n:concept) RETURN n.id as id, n.displayName as displayName, labels(n)[0] as label ORDER BY rand() LIMIT $limit",
            limit=limit
        )
        nodes = []
        node_ids = set()
        for record in nodes_result:
            nid = record['id']
            if nid and nid not in node_ids:
                node_ids.add(nid)
                nodes.append({
                    'id': nid,
                    'name': record['displayName'] or nid,
                    'displayName': record['displayName'] or nid,
                    'label': record['label'] or 'concept',
                    'category': record['label'] or 'concept'
                })
        edges = []
        if node_ids:
            id_list = list(node_ids)
            edges_result = session.run(
                """MATCH (n:concept) WHERE n.id IN $node_ids
                WITH collect(n) as matched_nodes
                UNWIND matched_nodes as source
                UNWIND matched_nodes as target
                MATCH (source)-[r]-(target)
                WHERE id(source) < id(target)
                RETURN DISTINCT source.id as source_id, target.id as target_id, type(r) as rel_type
                LIMIT 500""",
                node_ids=id_list
            )
            edge_set = set()
            for record in edges_result:
                source, target, rel = record['source_id'], record['target_id'], record['rel_type']
                if source != target and (source, target, rel) not in edge_set:
                    edge_set.add((source, target, rel))
                    edges.append({'source': source, 'target': target, 'type': rel, 'label': rel})
        return {'nodes': nodes, 'relations': edges}


def format_for_echarts(graph_data):
    nodes = graph_data.get('nodes', [])
    relations = graph_data.get('relations', [])
    if not nodes:
        return {'nodes': [], 'edges': [], 'categories': []}
    categories = {}
    for node in nodes:
        cat = node.get('category', node.get('label', 'concept'))
        if cat not in categories:
            categories[cat] = len(categories)
    node_id_set = set()
    formatted_nodes = []
    for node in nodes:
        nid = node.get('id', '')
        name = node.get('displayName') or node.get('name') or nid or '未知'
        node_id_set.add(nid)
        formatted_nodes.append({
            'id': nid, 'name': name, 'symbolSize': 35,
            'category': categories.get(node.get('category', 'concept'), 0),
            'label': {'show': True, 'formatter': name[:20] if len(name) > 20 else name}
        })
    formatted_edges = []
    edge_set = set()
    for rel in relations:
        source, target = rel.get('source'), rel.get('target')
        if source in node_id_set and target in node_id_set and source != target:
            key = f"{source}|{target}"
            if key not in edge_set:
                edge_set.add(key)
                formatted_edges.append({
                    'source': source, 'target': target,
                    'label': rel.get('type', rel.get('label', 'related')),
                    'lineStyle': {'curveness': 0.2, 'width': 1.5, 'color': '#aaa'}
                })
    category_list = [{'name': name} for name in categories.keys()]
    return {'nodes': formatted_nodes, 'edges': formatted_edges, 'categories': category_list}