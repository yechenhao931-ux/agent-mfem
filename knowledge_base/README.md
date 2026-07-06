# 热仿真领域知识库

这里保存可审计、可版本化的**知识卡**,而不是把整份 PDF/网页直接塞进向量库。

## 目录

- `cards/`:一份 JSON 一张语义完整的知识卡。
- `eval/`:检索问题、目标卡和阶段标签,用于 Recall@K/MRR。
- `manifest.json`:知识库 schema、索引与 embedding 约定。
- `.rag_store/`:可重建索引,位于项目根目录且不进 Git。

## 知识卡原则

1. `source` 必须能定位到仓库文件、官方文档或公开资料的具体章节。
2. 材料属性必须带单位、适用温度/状态与来源;只能作为候选值,不能无确认覆盖用户输入。
3. 失败修复卡必须给出 `dsl_fields`、禁忌动作和验证条件。
4. MFEM API 代码不由 RAG 生成;执行真源仍是 `agent_mfem/dsl/render.py`。

## 构建

```bash
python scripts/build_knowledge_index.py \
  --query "not_converged max_iter" --stage repair
python scripts/evaluate_knowledge_retrieval.py --top-k 3
```

安装可选稠密检索依赖后:

```bash
pip install -e '.[rag]'
python scripts/build_knowledge_index.py --dense \
  --query "线性迭代不收敛应该怎么修" --stage repair
```
