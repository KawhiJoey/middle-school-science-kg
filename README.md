拉到本地后装好所需的依赖，需要检查：neo4j的配置、ollama的嵌入模型、deepseek的apikey。
之后运行app.py和lightrag_service.py即可。

flask项目结构
├── app.py                  # Flask 主应用入口
├── models.py               # 数据库模型（用户、对话、消息）
├── routes.py               # 路由和 API 接口
├── services.py             # 核心业务逻辑（Neo4j、DeepSeek、LightRAG 服务调用）
├── kg_query.py             # Neo4j 图查询封装
├── kg_nlq.py               # 自然语言转 Cypher 查询
├── templates/              # Jinja2 前端模板
│   ├── index.html          # 首页
│   ├── login.html          # 登录
│   ├── register.html       # 注册
│   ├── kg.html             # 知识问答聊天
│   ├── kg_visual.html      # 图谱可视化
│   └── upload.html         # 文档上传

lightrag项目结构
├── ......
├── myCode/                      
│   ├── dickens/                 # graphml和json数据文件夹
│   ├── dpsk_demo.py             # LightRAG 核心（LLM + 嵌入）
│   ├── lightrag_service.py      # Flask 处理服务（端口 5005）
│   └── import2neo4j.py          # GraphML → Neo4j 导入
│   └── xxxxx.txt                # 需要搭建知识图谱的文档可以放在这里
├── ......

项目一 (myCode)          	项目二 (Flask)
dpsk_demo.py      	→ 被 lightrag_service.py 动态导入
lightrag_service.py	→ 被 services.py 通过 HTTP 调用
import2neo4j.py	    → 被 lightrag_service.py 的 sync_to_neo4j() 调用

Web 框架 | Flask + Flask-Security
数据库 | SQLite (用户/对话)
图数据库 | Neo4j
知识图谱构建 | LightRAG
大模型 LLM | DeepSeek Chat API
嵌入模型 | nomic-embed-text (Ollama 本地部署)
前端 | Bootstrap 5 + ECharts + KaTeX
