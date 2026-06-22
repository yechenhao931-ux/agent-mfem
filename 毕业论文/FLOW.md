# 面向 MFEM 热仿真的强流程规划 Agent — 设计稿

## 0. 一句话定位

LLM 不直接生成 MFEM C++ 代码,而是**辅助填写一份热仿真专用 DSL**;C++ 由固定模板从 DSL 渲染;当编译/运行出错时,错误信号被**反向定位到 DSL 字段**,由 Agent 在 DSL 层修复后重新渲染。整套流程由**静态 Flow + 条件边路由**编排,LLM 仅在节点内部做局部决策。

---

## 1. 问题与动机

### 1.1 用户在 MFEM 仿真中实际会踩的错误类别

| 类别 | 表现 | 信号来源 |
| --- | --- | --- |
| C++ 语法错误 | 编译失败 | `g++` stderr |
| MFEM API 误用 | 编译/链接失败 | `g++`/`ld` stderr |
| 瞬态 CFL 违反 | 数值爆炸 / NaN | 运行输出 |
| 线性求解器/预条件器失效 | 不收敛 / 残差停滞 | solver iteration log |
| 边界条件冲突 | 矩阵奇异 / 物理错 | 运行报错 + 结果反常 |

### 1.2 为什么"通用 ReAct 重写 C++"不够

- LLM 生成的 MFEM 代码很容易因 API 细节 (类名、命名空间、签名变更) 出错,且错误**不会被通用 g++ 信息很好地反推**为"模型层面的概念问题"。
- 一次 ReAct 把整段 C++ 重写,**修复粒度过粗**,容易引入新错误。
- 错误类别天然有**因果顺序** (编译 → 运行 → 数值),应当用 Flow 显式编排,而不是让 LLM 自由选择。

### 1.3 决策(本次对话敲定)

| 决策 | 选择 | 理由 |
| --- | --- | --- |
| 代码生成方式 | **DSL + 固定模板渲染** | 避免 LLM 写错 MFEM API,把"自由度"收束到论文可控范围 |
| 修复粒度 | **逐字段修复 DSL**,不重写整个 C++ | 粒度细、可解释、可追踪 |
| 规划方式 | **静态 Flow + 条件边** | 可控、可复现、可写实验表 |
| MFEM API 知识 | **写死在模板里**,不做 RAG | 论文聚焦点在 DSL + Agent 闭环,而非检索 |
| 评测 | **暂不做** | 后续再补 benchmark |

---

## 2. DSL 设计 (示意)

DSL 是 Agent 与模板之间的契约,也是修复操作的对象。以热传导为例:

```yaml
problem:
  type: transient_heat        # transient_heat | steady_heat
geometry:
  mesh_file: square.msh
  refine: 2
material:
  density: 8000               # ρ  [kg/m^3]
  cp: 500                     # 比热 [J/(kg·K)]
  k: 50                       # 导热系数 [W/(m·K)]
boundary_conditions:
  - attr: 1
    type: dirichlet
    value: 100
  - attr: 2
    type: neumann
    value: 0                  # 绝热
initial_condition:
  type: uniform
  value: 20
time:
  dt: 0.01
  t_end: 10
  scheme: implicit_euler      # explicit_euler | implicit_euler | rk4
solver:
  type: cg                    # cg | gmres | bicgstab
  preconditioner: jacobi      # none | jacobi | ilu | amg
  tol: 1.0e-8
  max_iter: 1000
output:
  visit: true
  monitor: [max_T, min_T]
```

DSL Schema 必须显式声明:
- **字段类型 + 值域**:`time.dt > 0`,`solver.type ∈ {cg, gmres, bicgstab}`
- **互斥与依赖**:`scheme == explicit_euler` 时 `dt` 必须满足 CFL
- **覆盖约束**:`boundary_conditions` 的 `attr` 集合必须等于网格中所有 boundary attribute 的集合
- **字段 ↔ 模板段** 双向映射 (反向定位的依据,见 §5)

---

## 3. Flow 总图

```
              ┌──────────────────────────────────────────┐
              │            用户自然语言 intent             │
              └────────────────────┬─────────────────────┘
                                   ▼
                          ┌─────────────────┐
                          │  intent_parser  │  NL → 初版 DSL (LLM 子 Agent)
                          └────────┬────────┘
                                   ▼
              ┌─────────────────────────────────────────┐
              │  dsl_validator   静态检查(类型/值域/覆盖)  │◀──┐
              └────────┬────────────────────────┬───────┘   │
                  pass │                  invalid│          │
                       ▼                        ▼           │
              ┌─────────────────┐    ┌───────────────────┐  │
              │template_renderer│    │  dsl_fixer (LLM)  │──┘
              │   DSL → .cpp    │    │ 按 schema 报错指引  │
              └────────┬────────┘    └───────────────────┘
                       ▼                        ▲
                  ┌─────────┐                   │
                  │ compile │──fail─┐           │
                  └────┬────┘       ▼           │
                       │ok    ┌─────────────┐   │
                       │      │ compile_diag│   │
                       │      │ 错误行→字段   │   │
                       │      └──────┬──────┘   │
                       │             ▼          │
                       │      ┌──────────────┐  │
                       │      │dsl_field_loc │──┘
                       │      └──────────────┘
                       ▼
                  ┌──────────┐
                  │ run_mfem │──crash/NaN/不收敛──┐
                  └────┬─────┘                   ▼
                       │ok                ┌──────────────┐
                       │                  │ runtime_diag │
                       │                  │ 分类:cfl/bc/  │
                       │                  │   solver/... │
                       │                  └──────┬───────┘
                       │                         ▼
                       │                  ┌──────────────┐
                       │                  │dsl_field_loc │──┐
                       │                  └──────────────┘  │
                       │                                    │
                       ▼                                    │
                  ┌──────────┐                              │
                  │ validate │  物理合理性 (温度范围/能量)      │
                  └────┬─────┘                              │
                       ▼                                    │
                      END                                   │
                       ▲                                    │
                       └──── (修复多次仍失败时:超预算告警) ◀────┘
```

### 节点职责

| 节点 | 类型 | 输入 | 输出 | 用 LLM? |
| --- | --- | --- | --- | --- |
| `intent_parser` | LLM 子 Agent | `intent` | `dsl` (yaml) | 是 |
| `dsl_validator` | 纯规则 | `dsl` | `validation_errors` | 否 |
| `template_renderer` | 模板引擎 | `dsl` | `code (.cpp)` + `field_map` | 否 |
| `compile` | 探针 | `code` | `{ok, log}` | 否 |
| `compile_diag` | 规则 + LLM | `compile_log` | `error_lines` | 可选 |
| `run_mfem` | 探针 | `exe` | `{stdout, stderr, nan, returncode}` | 否 |
| `runtime_diag` | 规则 + LLM | `run_output` | `{class, evidence}` | 是 |
| `dsl_field_locator` | 规则 (查 `field_map`) | `error_lines` 或 `class` | 受疑 DSL 字段集合 | 否 |
| `dsl_fixer` | LLM 子 Agent | `dsl` + `受疑字段` + `证据` | `dsl'` | 是 |
| `validate` | 规则 | 输出文件 + 监控量 | `physically_ok` | 否 |

---

## 4. State Schema (Flow 节点间流动的账本)

```python
state = {
    # 入口
    "intent": str,

    # DSL 与产物
    "dsl": dict,                      # 当前 DSL (会随修复被覆盖)
    "dsl_history": list[dict],        # 每次修复前的快照,供论文 trace
    "code": str,                      # 渲染出的 .cpp
    "field_map": dict,                # {dsl_path: [(file, line_start, line_end)]}

    # 编译 / 运行
    "compile_ok": bool,
    "compile_log": str,
    "run_ok": bool,
    "run_stdout": str,
    "run_stderr": str,
    "nan_detected": bool,
    "solver_iters": list[tuple[int, float]],   # (iter, residual)

    # 诊断
    "diag": {"phase": "compile|runtime|validate",
             "class": "syntax|api|cfl|bc|solver|...",
             "evidence": str,
             "suspect_fields": list[str]},     # dsl 字段路径

    # 预算与控制
    "attempts": {"total": int, "compile": int, "cfl": int, "bc": int, "solver": int},
    "max_attempts": {"total": 10, "per_class": 3},

    # 论文用
    "trace": list[dict],              # 每次状态转移
}
```

---

## 5. 核心机制:错误信号 → DSL 字段的反向定位

这是整套架构的灵魂,也是论文最容易讲清楚的工程贡献点。

### 5.1 编译错误反向定位

模板渲染时**同步产出 `field_map`**:每个 DSL 字段记录它影响的 C++ 行区间。

```
field_map = {
  "solver.type":            [("main.cpp", 87, 89)],
  "solver.preconditioner":  [("main.cpp", 91, 93)],
  "time.dt":                [("main.cpp", 64, 64)],
  "boundary_conditions[0]": [("main.cpp", 110, 117)],
  ...
}
```

`compile_diag` 解析 `g++` 错误行号 → 反查 `field_map` → 给出 `suspect_fields`。

### 5.2 运行时错误反向定位

按错误类别直接映射到 DSL 字段子集 (不依赖行号,因为运行时错误没有行号):

| 错误类别 | 触发条件 | suspect_fields |
| --- | --- | --- |
| `cfl` | NaN/Inf 出现在前 N 步 | `time.dt`, `time.scheme`, `geometry.refine` |
| `solver` | 残差曲线不下降 / 达到 max_iter | `solver.type`, `solver.preconditioner`, `solver.tol` |
| `bc` | 矩阵奇异 / 物理结果异常 | `boundary_conditions`, `initial_condition` |
| `physical` | 温度超出合理区间 | `material.*`, `boundary_conditions` |

### 5.3 修复的边界

- `dsl_fixer` 只能修改 `suspect_fields` 圈出的字段,**不能改其他字段**。这避免修复时漂移。
- 每类错误有独立预算 (e.g. `attempts.cfl < 3`),超出后向上层告警 (`intent_parser` 是否理解错了)。

---

## 6. 与现有代码的对应关系

仓库已经有的部件,基本可以直接复用:

| 现有 | 对应新架构的角色 |
| --- | --- |
| `agent_mfem/flow/flow.py` | 主 Flow 引擎 (静态节点 + 条件边) |
| `agent_mfem/agent/react.py` | `intent_parser` / `dsl_fixer` / `runtime_diag` 的内部实现 |
| `agent_mfem/llm/` | ECNU LLM 客户端 |
| `agent_mfem/tools/` | 编译/运行/解析 等探针的承载层 |
| `pipeline_demo.py` | 当前仅覆盖"编译错误→重写 C++"的 baseline,新架构上线后可作为对照实验 |

需要新增:
1. `dsl/schema.py` — DSL 字段定义 + 校验规则 + 默认值
2. `dsl/template.py` — Jinja2(或类似) 渲染器,**同时产出 `field_map`**
3. `dsl/locator.py` — 编译错误行号 / 运行错误类别 → `suspect_fields` 的映射
4. `agent/dsl_fixer.py` — 只能改受疑字段的修复 Agent (system_prompt + 字段白名单)
5. `tools/run_mfem.py` — 执行 MFEM 可执行文件,捕获 NaN / 解析求解器日志

---

## 7. 论文可讲清楚的贡献点

| 贡献 | 对应实现 |
| --- | --- |
| **DSL + 模板**:将 LLM 与 MFEM API 解耦,把不确定性收束到 DSL 字段 | §2 + `dsl/` |
| **强流程规划**:错误按因果分级,显式 Flow 编排 | §3 Flow 图 |
| **错误反向定位**:由 `field_map` 与错误分类规则共同把 C++/运行错误映射回 DSL 字段 | §5 |
| **逐字段修复**:`dsl_fixer` 只能改受疑字段,可控、可解释 | §5.3 |
| **可解释轨迹**:`state.trace` + `dsl_history` 完整记录决策序列 | §4 |

---

## 8. 待确认 / 下一步

1. **DSL 范围如何收口**:是只覆盖热传导 (steady + transient),还是预留多物理场 (热-力耦合) 的扩展位?直接影响 schema 的层级深度。
2. **模板技术选型**:Jinja2 / Mako / 自写 mini-template?需要支持"渲染时同步产出 `field_map`"这一非标准能力。
3. **`dsl_fixer` 的字段白名单是硬约束还是软提示**:硬约束更安全 (代码强制),软提示更灵活 (prompt 里写)。倾向硬约束 + LLM 输出 patch 后由代码 apply,只允许命中白名单的字段生效。
4. **物理合理性 `validate` 节点的判据**:温度上下界由 DSL 提供,还是从材料/BC 自动推断?这影响 `validate` 是不是"自带智能"。
5. **是否允许修复回退到 `intent_parser`**:多次修复仍失败时,可能是 NL → DSL 这一步就错了。是否允许 Agent 回到入口重读 intent。倾向允许,但要打告警。

---

## 9. 决策记录 (Conversation Log)

- 2026-06-22:确定走 DSL + 固定模板路线,不让 LLM 直接写 C++。
- 2026-06-22:规划方式定为静态 Flow + 条件边,不做 LLM 动态 planning。
- 2026-06-22:不读取 MFEM API,模板写死;Agent 的核心价值是 DSL 填写 + 纠错闭环。
- 2026-06-22:暂不做评测,先把闭环跑通。
