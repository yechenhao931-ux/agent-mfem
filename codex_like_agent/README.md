# Codex-like 自循环 Agent

这个目录是一版用于对比 `agent_mfem` 强流程 Agent 的自由循环编码 Agent。

它复用现有工程里的两件核心基础设施:

- `agent_mfem.llm.LLMClient`: 模型、base_url、API key、tool-calling 方式都和原项目一致。
- `agent_mfem.observability.RunLogger`: LLM 往返、工具调用、工具结果继续写 `logs/*.jsonl` 和 `logs/*.log`。

## 和强流程 Agent 的区别

`agent_mfem/flow` 是静态 Flow: 节点、条件边、修复面都被显式限定，LLM 只在节点内部做局部决策。

`codex_like_agent` 是自由自循环: LLM 每轮自己决定读文件、搜索、写文件、运行 Bash、继续修复或最终回答。它更接近 Codex/Claude Code 这类通用编码 Agent，适合拿来做对照实验。

## 工具

内置工具:

- `bash`: 在 workspace 内运行 Bash 命令。
- `list_dir`: 列目录。
- `find_files`: glob 找文件。
- `search_text`: 用 `rg` 搜索文本，缺少 `rg` 时回退 Python 搜索。
- `read_file`: 带行号读文件。
- `write_file`: 创建或覆盖文件。
- `append_file`: 追加文件。
- `replace_in_file`: 精确字符串替换。

所有路径默认都限制在 workspace 内。`bash` 默认会拒绝少数高风险命令；确实需要时用 `--dangerous` 或设置 `CODEX_AGENT_ALLOW_DANGEROUS=1`。

## 直接运行

```bash
python3 -m codex_like_agent.cli \
  --workspace . \
  "阅读 agent_mfem/agent/react.py，写一个简短说明文件到 workspace/react_notes.md"
```

指定模型和日志:

```bash
python3 -m codex_like_agent.cli \
  --model gpt-4o-mini \
  --log logs/codex_compare_001 \
  --workspace . \
  "在 workspace 下创建 hello.py，运行它并确认输出"
```

## 通过 MCP 运行

```bash
python3 -m codex_like_agent.cli \
  --use-mcp \
  --workspace . \
  "列出项目里的 Python 文件，并总结 LLM 调用入口"
```

也可以单独启动 MCP stdio server:

```bash
CODEX_AGENT_WORKSPACE=. python3 -m codex_like_agent.mcp_server
```

## 环境变量

沿用原项目的 LLM 配置:

- `ECNU_API_KEY` / `OPENAI_API_KEY`
- `ECNU_BASE_URL` / `OPENAI_BASE_URL`
- `ECNU_MODEL` / `OPENAI_MODEL`
- `ECNU_VERIFY_SSL`

新增:

- `CODEX_AGENT_WORKSPACE`: MCP server 的 workspace 根目录。
- `CODEX_AGENT_ALLOW_DANGEROUS=1`: 允许 `bash` 执行默认拦截的高风险命令。
