# compliance_check

合同合规审查流水线：输入一份合同 PDF，自动拆解条款、提取审查点、检索关联法条、给出法律风险判断，并对判断结果做二次复核。

## 项目目标

用 LLM + 检索的组合，替代人工逐条比对合同条款与《民法典》等法律条文的过程，输出结构化的风险清单（哪条约定有风险、依据哪条法律、风险等级、修改建议）。

## 本地测试页面

FastAPI 提供唯一的服务入口，用来运行已有测试合同、查看
RiskAgent → Reviewer 的结论变化、保存轻量人工确认并导出报告。页面读取
`data/test_docs` 中的 PDF/TXT 和 `data/results` 中的 JSON，人工确认独立
保存在 `data/human_reviews`，不会覆盖 AI 原始输出。

支持导出：

- 合并人工意见后的 JSON；
- Markdown 审查报告；
- 打印友好的 HTML（可通过浏览器“打印 / 保存为 PDF”）。

安装 API 依赖并启动：

```powershell
D:\python\python.exe -m pip install -r requirements-api.txt
D:\python\python.exe -m backend.api.router
```

浏览器访问 `http://127.0.0.1:8000`，接口文档位于
`http://127.0.0.1:8000/docs`。

## MinerU（可选）

`DocParser` 同时支持新版 `mineru` CLI、旧版 `magic-pdf` 和纯文本回退。
为避免 MinerU 的模型依赖影响主项目环境，也避免 Windows 原生组件无法
读取中文虚拟环境路径，建议安装到项目所在盘符根目录的纯 ASCII 路径：

```powershell
uv venv D:\mineru_compliance_runtime --python <Python 3.10-3.12 路径>
uv pip install --python D:\mineru_compliance_runtime\Scripts\python.exe "mineru[pipeline]" six
```

解析器会自动发现与项目同盘符的
`mineru_compliance_runtime\Scripts\mineru.exe`。Windows 默认使用
ModelScope，并把模型放在同盘符的 `mineru_compliance_cache`。也可以用
环境变量 `MINERU_CLI`、`MINERU_MODEL_SOURCE`、`MODELSCOPE_CACHE`
覆盖这些位置，使用 `MINERU_BACKEND` 切换后端，使用
`MINERU_TIMEOUT_SECONDS` 调整首次模型下载和解析的超时时间。

## 现状说明（写这份 README 时的真实状态）

**已实现并跑通**：DocParser → ContractDispatcher → ClauseDecomposer → HybridRetriever → RiskAgent → ReviewerAgent 六阶段流水线；`backend/graph_pipeline.py` 提供 LangGraph SQLite 检查点和失败恢复，`backend/api/router.py` 是唯一服务入口，提供任务、恢复、报告和人工确认接口。

**仍是测试架构**：FastAPI 当前按单进程、单个 GPU 审查任务运行，没有 Redis/Celery、鉴权或 Vue 前端，不应直接作为生产服务部署。

## 数据流水线

```
PDF 合同
   │
   ▼
DocParser (ingestion/doc_parser.py)
   │  基于 MinerU 结构化解析，输出带类型/字体/位置标注的 region 列表
   │  （优先 Python API，退化到 CLI 子进程，再退化到纯文本按段落解析）
   ▼
ContractDispatcher (agents/dispatcher.py)
   │  按 MinerU 的区域结构属性（heading/list_item/paragraph + 字体）
   │  识别"条""款"边界，拆出 ClauseItem 列表（不用正则匹配文本）
   ▼
ClauseDecomposer (agents/decomposer.py)
   │  同一"条"下的款打包送 LLM，提取审查点：
   │  point / legal_query（法律化措辞）/ query_variants（同义扩展）/ concept_tag
   │  按"条"分组并行调用，不用深度思考（速度优先）
   ▼
HybridRetriever (agents/retriever_agent.py)
   │  BGE-m3 向量检索 + BM25 稀疏检索 + RRF 融合
   │  + 两路兜底扫描：合同通则（第三编·第一分编）、总则编（第一编）
   │    —— 这两路专门解决"专章条文表面相似词把通则性条款挤出候选池"的问题
   │  + bge-reranker-v2-m3 精排，score-gap 自适应截断
   │    —— 兜底候选单独走绝对分数保底通道，不与主候选竞争同一截断线
   ▼
RiskAgent (agents/risk_agent.py)
   │  条款原文 + 检索到的法条 → DeepSeek 深度思考 → 结构化 JSON：
   │  RISK_FOUND / NO_RISK / INSUFFICIENT_EVIDENCE
   │  标注 reasoning_basis（DIRECT/ANALOGY/PRINCIPLE），供下游重点复核
   ▼
ReviewerAgent (agents/reviewer_agent.py)
   │  复核 RiskAgent 的结论，而不是重新分析合同：
   │  - DIRECT 结论：直接沿用，不进入重点复核
   │  - ANALOGY/PRINCIPLE 结论：独立判断类推是否成立，不成立打回 INSUFFICIENT_EVIDENCE
   │  - INSUFFICIENT_EVIDENCE：先本地"宽检索"兜底（跳过截断，只按绝对分数过滤），
   │    找到新证据就据此重新出结论；仍不足时可按配置进行联网法律检索
   ▼
LangGraph SQLite checkpoint
   │  每个阶段完成后持久化；失败或服务重启后从最近节点恢复
   ▼
本地测试页：展示结果 → 人工确认/修改 → 导出 JSON/Markdown/打印版报告
```

## 目录结构

```
backend/
  ingestion/
    doc_parser.py       PDF → 结构化区域（MinerU）
    law_chunker.py       法律文本 → LawChunk（以"条"为原子单位，增量处理）
    embedder.py           BGE-m3 向量化 + ChromaDB 存储
  agents/
    dispatcher.py         区域列表 → ClauseItem（条款拆分）
    decomposer.py         ClauseItem → 审查点（LLM 提取）
    retriever_agent.py     审查点 → 检索到的法条（混合检索 + 精排 + 兜底）
    risk_agent.py          审查点 + 法条 → 风险判断（LLM）
    reviewer_agent.py       风险判断 → 复核结果（LLM + 本地兜底重检索）
    prompts.py             所有 agent 的 system/user prompt 模板集中管理
    state.py               LangGraph 状态、阶段耗时合并与完成阶段去重 reducer
  analysis/
    schema.py             RiskResult / ReviewResult 等 Pydantic 输出模型
  config/
    settings.py           路径、模型名、检索参数、API key 等全局配置
  api/
    router.py              FastAPI：任务、恢复、报告、人工确认和静态前端
  eval/
    benchmark.py            审查结果与 MinerU/条款拆分评测脚本
    labeled_cases/          三份测试合同的 35 个实体条款参考审查点
  graph_pipeline.py         LangGraph 编排、SQLite checkpoint 和任务恢复
  reporting.py              报告组装、文件访问、人工确认与导出
  test_graph_pipeline.py    检查点恢复与进程中断回归测试
  test_dispatcher.py / test_decomposer.py / test_retriever.py /
  test_risk_agent.py / test_pipeline.py
                            各阶段的手动验证脚本
frontend/
  index.html / app.js / styles.css
                            本地测试页面
data/
  laws/Civil Code.json     民法典结构化文本（law_chunker 的输入）
  chroma_db/                向量库持久化目录
  test_docs/                测试用合同 PDF
  results/                  AI 原始审查结果
  human_reviews/            人工确认记录（首次保存时自动创建）
  checkpoints/              LangGraph SQLite 状态与任务元数据（首次运行创建）
```

## 关键设计点

- **结构优先拆条款**：`dispatcher.py` 主要依赖 MinerU 给出的区域类型（heading/list_item/paragraph）和字体属性判断"条""款"边界；当整份文档没有任何条级 heading 时，才兜底识别“一、委托事项”这类中文短章节标题。正文中出现"第X条"引用不会误触发拆分。
- **检索兜底解决"专章条文挤占通则条款"问题**：违约金、解除权、免责等一般规则集中在合同通则（第三编·第一分编），意思表示生效、法律行为效力等规则在总则编（第一编），但这些条文词面上和融资租赁、保管等专章条文差异大，全库粗排容易被专章条文的表面相似词挤出候选池。解决方式是单独对这两个范围做全量检索，标记 `is_fallback`，精排截断时给它们一个独立于主候选的、按绝对分数门槛判断的保底名额，而不是和专章条文竞争同一个 score-gap 断崖。
- **reasoning_basis 三分类驱动复核重点**：RiskAgent 输出结论时必须标注该结论是 `DIRECT`（法条直接对应）、`ANALOGY`（类推相邻制度）还是 `PRINCIPLE`（依据诚信/公平等一般原则）。ReviewerAgent 据此决定复核力度：DIRECT 只做一致性检查，ANALOGY/PRINCIPLE 要独立判断类推是否真的成立。
- **本地优先、联网兜底**：对 `INSUFFICIENT_EVIDENCE` 的结果，ReviewerAgent 先尝试本地"宽检索"（跳过精排的 score-gap 截断，只用较低的绝对分数阈值过滤）。仍不足时可启用联网法律检索；涉及真实保密合同时应关闭该选项。
- **已知的非确定性**：decomposer 和 risk_agent 都用 `temperature=0.1` 采样，同一份合同多次跑会产出不同数量的审查点、不同的 INSUFFICIENT_EVIDENCE 数量。这是当前接受的状态（结果"大致正确、逐条比对没有意义"），不是 bug。

## 目前没做，需要注意的

1. **仍非生产服务**：FastAPI 和 LangGraph 检查点已经接入，但任务管理仍是单进程、单活动任务；没有鉴权、限流、Redis/Celery 或多机任务队列。
2. **`RETRIEVER_REACT_SYSTEM`（prompts.py 里已定义）没有任何调用点**：这是给低置信度检索结果做 query 重写回退用的，目前是"设计了但没接线"的状态，`RetrievalResult.needs_react` 标志位也没人消费。
3. **联网搜索需注意保密**：ReviewerAgent 已能执行联网证据兜底，但真实合同是否允许外发仍需由使用方决定；测试页提供了关闭联网搜索的选项。
4. **`RERANKER_GAP_THRESHOLD`（settings.py）是个孤立配置**：定义了但 `retriever_agent.py` 里实际用的是硬编码的 `0.3` 相对下降阈值，两者不一致，是遗留的小问题，还没清理。
5. **评测仍是轻量内部基准**：当前 `backend/eval` 有三份合同、35 个实体条款参考审查点，标签仍需法律专业人员二次确认。

## 检查点与恢复

FastAPI 创建任务后会返回 `job_id`，它同时也是 LangGraph 的
`thread_id`。每完成一个节点，状态写入：

```text
data/checkpoints/compliance.sqlite3
data/checkpoints/jobs/<job_id>.json
```

任务失败后可以在前端点击“从检查点恢复”，或者调用：

```http
POST /api/jobs/{job_id}/resume
```

服务异常退出时，原来处于 `RUNNING` 的任务会在下次启动时变为
`INTERRUPTED`，并允许从最近成功节点继续。为了避免同时加载多个 GPU
模型，当前只允许一个活动审查任务。

## 轻量评测

只评已有报告（不调用 API）：

```powershell
D:\python\python.exe backend\eval\benchmark.py
```

同时实测 MinerU 和条款拆分：

```powershell
D:\python\python.exe backend\eval\benchmark.py --run-parser
```

完整字段、标签口径和指标说明见 `backend/eval/README.md`。
