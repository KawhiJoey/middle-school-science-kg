
from flask import Flask, request, jsonify
import asyncio
import os
import sys
import shutil
import uuid
import threading
import importlib
from dpsk_demo import create_new_rag, WORKING_DIR, get_embedding_func

app = Flask(__name__)

processing_tasks = {}
task_lock = threading.Lock()
rag_lock = threading.Lock()


# 关键：清理 LightRAG 内部模块的全局状态
def reset_lightrag_modules():
    """重新加载 LightRAG 相关模块，清除全局状态"""
    modules_to_reload = []

    # 找到所有 lightrag 相关的已加载模块
    for module_name in list(sys.modules.keys()):
        if module_name.startswith('lightrag'):
            modules_to_reload.append(module_name)

    # 按依赖顺序重新加载（先卸载子模块，再卸载父模块）
    modules_to_reload.sort(key=lambda x: x.count('.'), reverse=True)

    for module_name in modules_to_reload:
        if module_name in sys.modules:
            try:
                importlib.reload(sys.modules[module_name])
            except Exception as e:
                print(f"重新加载模块 {module_name} 失败: {e}")


@app.route('/process', methods=['POST'])
def process_document():
    """处理文档并导入 Neo4j"""
    data = request.json
    content = data.get('content', '')
    mode = data.get('mode', 'incremental')
    task_id = str(uuid.uuid4())

    with task_lock:
        processing_tasks[task_id] = {
            "status": "processing",
            "message": "开始处理..."
        }

    thread = threading.Thread(
        target=async_process_wrapper,
        args=(task_id, content, mode)
    )
    thread.start()

    return jsonify({"task_id": task_id}), 202


@app.route('/status/<task_id>', methods=['GET'])
def get_status(task_id):
    with task_lock:
        if task_id in processing_tasks:
            return jsonify(processing_tasks[task_id])
    return jsonify({"error": "任务不存在"}), 404


def async_process_wrapper(task_id, content, mode):
    """在单独的线程中运行异步处理"""
    # 每次处理都重新加载模块，清除全局状态
    with rag_lock:
        try:
            # 清理 LightRAG 模块的全局状态
            reset_lightrag_modules()

            # 重新导入必要的模块
            import dpsk_demo
            importlib.reload(dpsk_demo)

            # 创建全新的事件循环
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

            try:
                loop.run_until_complete(
                    process_document_async(task_id, content, mode)
                )
            finally:
                # 彻底清理事件循环
                try:
                    pending = asyncio.all_tasks(loop)
                    if pending:
                        for task in pending:
                            task.cancel()
                        loop.run_until_complete(
                            asyncio.gather(*pending, return_exceptions=True)
                        )
                except Exception:
                    pass
                finally:
                    loop.close()
                    asyncio.set_event_loop(None)

        except Exception as e:
            import traceback
            traceback.print_exc()
            with task_lock:
                processing_tasks[task_id] = {
                    "status": "error",
                    "message": str(e)
                }


async def process_document_async(task_id, content, mode):
    """异步处理文档"""
    try:
        # 重新导入以确保使用最新模块
        import dpsk_demo

        with task_lock:
            processing_tasks[task_id]["message"] = "初始化 LightRAG..."

        if mode == 'new' and os.path.exists(dpsk_demo.WORKING_DIR):
            shutil.rmtree(dpsk_demo.WORKING_DIR)

        os.makedirs(dpsk_demo.WORKING_DIR, exist_ok=True)

        # 创建新的 RAG 实例
        rag = await dpsk_demo.create_new_rag()

        with task_lock:
            processing_tasks[task_id]["message"] = "正在提取实体和关系..."

        chunks = split_document(content)

        for i, chunk in enumerate(chunks):
            with task_lock:
                processing_tasks[task_id]["message"] = f"处理第 {i + 1}/{len(chunks)} 块..."
            try:
                await rag.ainsert(chunk)
            except Exception as chunk_error:
                print(f"处理块 {i + 1} 时出错: {chunk_error}")
                raise

        with task_lock:
            processing_tasks[task_id]["message"] = "保存数据..."

        await rag.finalize_storages()

        # 清理 RAG 实例
        del rag

        with task_lock:
            processing_tasks[task_id]["message"] = "同步到 Neo4j..."

        sync_to_neo4j()

        with task_lock:
            processing_tasks[task_id] = {
                "status": "done",
                "message": "处理完成，知识图谱已更新"
            }

    except Exception as e:
        import traceback
        traceback.print_exc()
        with task_lock:
            processing_tasks[task_id] = {
                "status": "error",
                "message": str(e)
            }


def split_document(content, max_chunk=5000):
    return [content[i:i + max_chunk] for i in range(0, len(content), max_chunk)]


def sync_to_neo4j():
    """同步到 Neo4j"""
    import import2neo4j
    try:
        import2neo4j.main()
    except Exception as e:
        print(f"Neo4j 同步失败: {e}")


if __name__ == '__main__':
    print("LightRAG 处理服务启动在 http://localhost:5005")
    app.run(port=5005, debug=False)