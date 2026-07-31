# 评测说明

当前评测集覆盖 `data/test_docs` 下的三份 PDF，共 35 个核心参考审查点：

- 租赁合同：18 个
- 借款合同：9 个
- 委托合同：8 个

参考答案位于 `labeled_cases/contracts_gold.json`。它是面向实习演示的初版人工
基准，不是穷尽所有潜在审查点的清单，也不是法律意见；若项目用于真实业务，
应再由法律专业人员逐条确认。

## 为什么不用 clause_id

MinerU、纯文本解析器或条款拆分逻辑调整后，`clause_0001` 之类编号可能变化。
因此每个案例用以下内容定位：

1. `clause_anchor`：原合同中的稳定短句；
2. `point_keywords`：同一条款包含多个审查点时用于消歧；
3. `case_id`：评测集自身的稳定编号。

## 标签口径

- 评测仅关注合同中已经明确表达的实体条款是否存在法律风险，不评估模板
  字段是否填写完整。
- 纯粹因为金额、期限、利率、比例、日期为空或者选项未勾选的问题不作为
  参考审查点；如果系统额外提示这些问题，也不纳入三分类准确率。
- `RISK_FOUND`：已明确表达的实体条款存在明确规则冲突、明显失衡的免责、
  权利限制或责任分配。
- `NO_RISK`：现有信息足以支持保留，不因为“还能写得更好”就判风险。
- `INSUFFICIENT_EVIDENCE`：必须依赖合同外部事实或当前语料之外的法律才能
  判断已经明确表达的实体条款。
- `acceptable_statuses`：确有争议时允许的软标签。评测同时输出严格准确率和
  宽容准确率，避免用软标签掩盖模型偏差。
- `forbidden_articles`：记录典型的法条错用。例如出租人断水断电不能以物业
  服务人的催缴规则作为依据。

## 使用

只评已有审查报告，不调用 API：

```powershell
D:\python\python.exe backend\eval\benchmark.py
```

输出逐案例详情和 JSON：

```powershell
D:\python\python.exe backend\eval\benchmark.py `
  --details `
  --output data\results\eval_summary.json
```

`--run-parser` 只是额外的 MinerU 自检，不属于默认 RAG/结论评测：

```powershell
D:\python\python.exe backend\eval\benchmark.py --run-parser
```

MinerU CLI 会为每份文档单独启动进程，连续评三份时可能需要数分钟。开发时可只
检查一份：

```powershell
D:\python\python.exe backend\eval\benchmark.py `
  --run-parser `
  --doc-id entrust_template
```

在自动化检查中使用严格模式：

```powershell
D:\python\python.exe backend\eval\benchmark.py --run-parser --strict
```

严格模式下，缺少任一合同的审查报告、解析结构不达标或参考案例未被匹配时，
程序返回非零退出码。

## 默认评测指标

默认只关注两组指标。

### 1. RAG 法条检索

- `hit_rate_at_1/3/5/10`：每个法律问题的前 K 条结果中，至少出现一条参考
  法条的比例。
- `macro_recall_at_1/3/5/10`：每个问题召回的参考法条比例，再对问题取宏平均。
- `mrr`：第一条相关法条排名倒数的平均值，相关法条越靠前越好。
- `retrieval_data_coverage`：报告中实际保存了完整排序候选的参考问题比例。

RAG 使用独立的 `retrieval_relevant_articles` 多法条集合，不再把 RiskAgent
最终采用的单条证据直接当成唯一检索答案。当前集合仍未穷尽“所有也可以相关”
的法条，因此不计算 Precision@K，
避免把合理的补充法条误判为不相关。当前 LangGraph 流水线会在每条结果的
`retrieval_result.hits` 中保存候选法条、排名和 reranker 分数；旧版报告需
重新运行流水线后才能获得 RAG 指标。

### 2. 最终三分类

- `risk_agent_status_accuracy`：Reviewer 介入前，RiskAgent 原始三分类准确率。
- `final_status_accuracy`：Reviewer 介入后的最终三分类准确率。
- `final_relaxed_status_accuracy`：确有法律争议的案例允许落入预先标注的相邻
  状态，用于显示合理评分区间，不替代严格准确率。
- `reviewer_accuracy_delta`：最终准确率减去 RiskAgent 准确率；同时输出复核
  改善、恶化和状态变化数量。
- `*_status_per_class` / `*_status_macro_f1`：三类各自的 precision、recall、
  F1 及宏平均。
- `risk_agent_confusion_matrix` / `final_confusion_matrix`：分别查看复核前后
  RISK、KEEP、进一步审查之间如何误判。

`reference_point_recall` 仅用于确认参考样本能否在模型输出中定位，是计算上述
指标的覆盖率，不作为单独的业务质量结论。条款被 MinerU 拆分或合并不会直接
判错，定位不使用 clause_id。
