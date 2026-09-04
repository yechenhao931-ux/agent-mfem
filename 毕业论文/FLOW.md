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
| MFEM API 知识 | **版本锁定在确定性模板中,RAG 不生成 API 代码** | 合法 DSL 必须稳定渲染,不能让检索文本破坏编译可靠性 |
| 领域决策知识 | **状态机按阶段调用 RAG** | 为问题模板、材料/边界范式、数值选型与失败恢复提供带来源的证据 |
| 评测 | **离线检索 + 端到端消融分层评测** | 区分“检索是否命中”和“命中知识是否改善 Agent” |

### 1.4 RAG 的职责边界

RAG 不是 MFEM 代码生成器,而是 **LLM 决策前的只读证据服务**。其输出只能进入
`PARSE`、`SANITY_REPAIR`、`DIAGNOSE(LLM)`、`REPAIR` 的提示上下文,不能直接修改 DSL,
更不能绕过 schema、`suspect_fields` 白名单或 `CONFIRM`。确定性节点
`VALIDATE/RENDER/MESH/COMPILE/RUN/PHYS_CHECK` 不调用 RAG。

- **模板是执行真源**:MFEM 4.8 API、弱形式与积分器组合继续固化在 `dsl/render.py`;一份合法
  DSL 若编译失败仍判 C 类框架 bug,不允许 LLM 用检索结果把 DSL 改畸形去迁就代码生成器。
- **知识库是决策证据**:收录典型热问题模板、材料热物性及适用条件、边界条件范式、网格/时间步/
  求解器经验、失败特征与修复卡、能力边界。材料参数只能作为带单位和来源的候选值,须经用户确认。
- **状态机决定何时检索**:LLM 不自由选择“要不要搜”;Flow 根据当前阶段、规则诊断和合法后继构造
  查询,使检索可复现、可消融、可统计。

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

## 3.5 运行状态机:状态清单 + 状态转移表

> §3 是数据流总图,本节把它收成一台**有限状态机 (FSM)**:每个阶段是一个状态,边由"事件 / 错误分类"触发。整个 Agent 的运行就是这台机器从 `START` 跑到 `DONE` 或 `HALT`。核心不变量:**所有下游错误最终都汇回 DSL 这唯一一个修复面**(LLM 只改 DSL,代码永远是 render 出来的、从不手改),所以循环可收敛、可复现、可写 trace。
>
> (注:§2 的 yaml 示例、§6 的 Jinja2/mesh_file 写法是 06-22 初稿,现已演进为 **JSON DSL + 纯 Python render + gmsh 命名材料块 + 内嵌 DIAG-JSON**;本节按现状描述。)

### 3.5.1 状态清单

| 状态 | 含义 | 用 LLM | 失败时去向 |
| --- | --- | --- | --- |
| `PARSE` | NL→DSL,工具调用增量填写 | 是 | 单字段校验错→自回灌 LLM;缺必要量→`ASK_USER` |
| `ASK_USER` | 向用户批量追问缺失物理量 | — | 用户放弃→`HALT` |
| `VALIDATE` | pydantic 类型/值域 + 跨字段 + tiling 共形检查 | 否 | →`DIAGNOSE` |
| `RENDER` | DSL→cpp + `field_map`(确定性,无 LLM) | 否 | 能力缺口→`HALT(capability)` |
| `MESH` | gmsh:geo→msh(仅 gmsh 后端;builtin 跳过) | 否 | gmsh 失败→`DIAGNOSE` |
| `COMPILE` | cpp→可执行 | 否 | 编译失败→`DIAGNOSE` |
| `RUN` | 执行,抓 DIAG-JSON / stderr / exit / 超时 | 否 | 崩溃/abort/超时→`DIAGNOSE` |
| `PHYS_CHECK` | 据 DIAG 判物理合理性(收敛/温度有界/无 NaN) | 否 | 不合理→`DIAGNOSE` |
| `DIAGNOSE` | 定位出错阶段 + 分类(A/B/C)+ 反查 `suspect_fields` | 可选 | 按分类分流(见 3.5.3) |
| `REPAIR` | `dsl_fixer` 产出**定向 patch**(限白名单字段) | 是 | →`CONFIRM` |
| `CONFIRM` | 用户确认 DSL 改动 | — | 同意→`VALIDATE`;拒绝→`REPAIR` |
| `DONE` | 物理合理,产物(cpp + msh + 结果)可交付 | — | **终态** |
| `HALT` | 需用户介入,带 `reason`(能力缺口/预算耗尽/框架 bug/用户放弃) | — | **终态** |

入口:`START → PARSE`。

### 3.5.2 状态转移表

| 当前状态 | 事件 / 条件 | 动作 | 下一状态 |
| --- | --- | --- | --- |
| `START` | 收到 NL intent | 初始化 state | `PARSE` |
| `PARSE` | 工具参数单字段校验错 | 错误回灌 LLM 重填 | `PARSE` |
| `PARSE` | `missing_required` 非空 | 生成问题清单 | `ASK_USER` |
| `PARSE` | `finalize` 成功 | 产出候选 DSL | `VALIDATE` |
| `ASK_USER` | 用户答复 | 注入 state | `PARSE` |
| `ASK_USER` | 用户放弃 | — | `HALT(user_abort)` |
| `VALIDATE` | 通过 | — | `RENDER` |
| `VALIDATE` | 跨字段 / tiling 校验失败 | 记错误 + suspect | `DIAGNOSE` |
| `RENDER` | 成功 | 产出 cpp + `field_map` | gmsh→`MESH` / builtin→`COMPILE` |
| `RENDER` | 抛 `NotImplemented`(B 能力缺口) | — | `HALT(capability)` |
| `MESH` | gmsh 成功 | 产出 `.msh` | `COMPILE` |
| `MESH` | gmsh 失败(A 几何) | 抓 gmsh stderr | `DIAGNOSE` |
| `COMPILE` | 成功 | 产出可执行 | `RUN` |
| `COMPILE` | 失败(行号) | 抓 stderr + 行号 | `DIAGNOSE` |
| `RUN` | 正常退出且有 DIAG | 解析 DIAG-JSON | `PHYS_CHECK` |
| `RUN` | 崩溃 / abort / 超时 / 非有限 | 抓 stderr / exit | `DIAGNOSE` |
| `PHYS_CHECK` | 收敛 + 温度有界 + 无 NaN | — | `DONE` |
| `PHYS_CHECK` | 不收敛 / 越界 / NaN(A) | 记证据 | `DIAGNOSE` |
| `DIAGNOSE` | 分类 A 且预算未尽 | `field_map`/DIAG → `suspect_fields` | `REPAIR` |
| `DIAGNOSE` | 分类 B(能力缺口) | — | `HALT(capability)` |
| `DIAGNOSE` | 分类 C(render/框架 bug) | — | `HALT(bug)` |
| `DIAGNOSE` | 预算耗尽 / 同错复现(震荡) | — | `HALT(budget)` |
| `REPAIR` | LLM 产出定向 patch | 仅命中白名单字段才 apply + 存快照 | `CONFIRM` |
| `CONFIRM` | 用户同意 | 覆盖 DSL,`dsl_history` 入栈 | `VALIDATE` |
| `CONFIRM` | 用户拒绝 / 追加提示 | 反馈带回 | `REPAIR` |
| `CONFIRM` | 用户接管 | — | `HALT(user)` |

每次转移追加一条 `state.trace`(见 §4),论文里就是一条完整的"诊断→修复"决策链。

### 3.5.3 错误分类:不是所有错误都"返回 DSL"

`DIAGNOSE` 的第一职责是**分类**,不同类走不同出口——把这三类混为一谈是这类闭环系统翻车的头号原因:

| 类 | 含义 | 例子 | 出口 |
| --- | --- | --- | --- |
| **A 可改 DSL** | 错因落在 DSL 字段上,改字段能修 | 校验错、几何拼不上、不收敛、温度越界、NaN | 进 `REPAIR` 循环 |
| **B 能力缺口** | DSL 表达了模板/求解器还不支持的东西 | 请求了未实现的物理/单元组合 | `HALT(capability)`,告诉用户,**别让 LLM 瞎改 DSL 绕** |
| **C 框架 bug** | **校验过的 DSL 却编译不过 ⇒ 几乎一定是 render.py 模板 bug,不是 DSL 错** | 渲染出的 cpp 语法/API 错 | `HALT(bug)`,标给开发者,**绝不让 LLM 把 DSL 改畸形迁就 codegen** |

> 关键判据:**DSL 已过 `VALIDATE` 时,COMPILE 失败应优先怀疑 C 而非 A。** 因为 render 是确定性的,一份合法 DSL 理应总能编译;编译错通常是模板问题。

终止与防震荡:每类错误有独立预算(`attempts.per_class < 3`),总预算 `attempts.total < 10`;"同一错误连续两次"即判震荡 → `HALT(budget)`。`CONFIRM` 这道用户闸天然防跑飞。

### 3.5.4 Node 表(节点 ↔ 机制实现 ↔ 是否用 LLM / Tools ↔ 现状)

每个 FSM 状态对应一个 **Node**(`flow/node.py` 的 `Node`/`FnNode`):节点很薄,只做 `state→state` 适配,真正的能力在"机制实现"列的纯函数里(`render`/`mesh_build`/`runner`/`diagnose`)。"用 Tools"指节点内部是否驱动 LLM 工具调用(`tools/` 里的 `Tool`)。

| 节点(状态) | 机制实现(落点) | 用 LLM | 用 Tools | 现状 |
| --- | --- | --- | --- | --- |
| `RAG_PARSE` | `knowledge/` 阶段查询 + 混合检索 | 否 | 否(由 Flow 强制调度) | 🟡 检索骨架已就位,待接 Flow |
| `PARSE` | `agent/intent_parser.py`(`_FillSession`) | 是 | `set_fields`·`set_boundary`·`add_region`·`use_geo_file`·`ask_user`·`finalize` | ✅ |
| `ASK_USER` | `console_ask`(可插拔 `ask_user`) | — | — | ✅ |
| `VALIDATE` | `dsl/schema.py`(pydantic)+ `dsl/tiling.py` | 否 | — | ✅ |
| `RENDER` | `dsl/render.py` → cpp + `field_map` | 否 | — | ✅ |
| `MESH` | `dsl/geo.py` + `dsl/mesh_build.py`(gmsh `-format msh22`) | 否 | — | ✅ |
| `COMPILE` | `runner.compile_cpp` | 否 | — | ✅ |
| `RUN` | `runner.run_binary` + `parse_diag`(消费内嵌 DIAG-JSON) | 否 | — | ✅ |
| `PHYS_CHECK` | `diagnose.phys_check`(收敛 / 有限 / 最大值原理界) | 否 | — | ✅ |
| `RAG_SANITY` / `RAG_FAILURE` | `knowledge/` 元数据过滤 + BM25/dense/RRF | 否 | 否(由 Flow 强制调度) | 🟡 检索骨架已就位,待接 Flow |
| `DIAGNOSE` | `diagnose.diagnose`(规则基线)+ `agent/diagnoser.refine_diagnosis`(可选 LLM 增强) | 规则 + 可选 LLM¹ | `refine_diagnosis`(可选) | ✅(规则基线 + 可选 LLM 层) |
| `REPAIR` | `agent/dsl_fixer.py`(`repair`/`apply_patch`) | 是 | `patch_dsl`(点路径修改,限 `suspect_fields` 白名单) | ✅ |
| `CONFIRM` | `ask_user` 交互 | — | — | 机制已有 |

¹ 两层:规则基线(`diagnose`)恒定执行,确定性、可复现、零成本,只看结构化 DIAG-JSON / `field_map`,适合按类别评测;`llm_diagnose=True` 时再叠 `refine_diagnosis`——读**完整上下文(DSL + 几何 .geo + DIAG + stderr)**,能重判 A/B/C、识别几何语义错(region.box 重叠/留缝、命名面与 Physical 组不符、退化几何)、给一句话根因。**LLM 给的 `suspect_fields` 直接成为 REPAIR 白名单(放开设计)**:护栏从静态字段表换成 `from_dict` 重校验 + 用户 CONFIRM。LLM 不调用工具/参数错/超 N 轮则回退规则基线(只增强不阻断)。规则基线另存 `state["rule_diagnosis"]` 供 ablation。
² `REPAIR` 用单个 `patch_dsl(changes=[{path,value}], rationale)` 工具 + 路径前缀白名单 + `from_dict` 重校验,而非直接复用 `set_fields/...`:按点路径改既有字段、白名单按前缀判定更直接,且 schema 约束(k>0、维度↔单元…)在重校验时同样生效。

**节点产物契约**(供 `DIAGNOSE`/`REPAIR` 消费):
- `runner.RunReport(ok, phase∈{compile,run,done}, compile_log, returncode, timed_out, stdout, stderr, diag)`
- `diagnose.PhysCheck(ok, failures, expected_bounds)`
- `diagnose.Diagnosis(phase, category∈{A,B,C}, klass, evidence, suspect_fields, root_cause)` —— `suspect_fields` 即 `REPAIR` 唯一可改的字段白名单;`root_cause` 由可选 LLM 诊断层填写(规则基线留空),进 REPAIR 提示与 CONFIRM 展示。

> `runner.probe_dsl(dsl, workdir)` 把 RENDER+MESH+COMPILE+RUN 串成一体化探针(`flow` 的 runner 节点);`compile_and_run`/`run_binary`/`compile_cpp` 为分粒度入口。MFEM 路径 `$MFEM_DIR`(默认 `~/Desktop/mfem-4.8`)。

### 3.5.5 Flow 路由表(节点级;与 §3.5.2 事件级转移表互补)

| 节点 | 正常 → | 失败 → |
| --- | --- | --- |
| `START` | `PARSE` | — |
| `PARSE` | `VALIDATE` | `ASK_USER`(缺信息) / 自环(单字段错回灌) |
| `ASK_USER` | `PARSE` | `HALT`(用户放弃) |
| `VALIDATE` | `RENDER` | `DIAGNOSE` |
| `RENDER` | gmsh→`MESH` / builtin→`COMPILE` | `HALT(capability, B)` |
| `MESH` | `COMPILE` | `DIAGNOSE` |
| `COMPILE` | `RUN` | `DIAGNOSE`(多半判 C) |
| `RUN` | `PHYS_CHECK` | `DIAGNOSE`(崩溃 / 超时) |
| `PHYS_CHECK` | `DONE` | `DIAGNOSE`(physical) |
| `DIAGNOSE` | `REPAIR`(A 类) | `HALT`(B 能力缺口 / C 框架 bug / 预算耗尽) |
| `REPAIR` | `CONFIRM` | — |
| `CONFIRM` | `VALIDATE` | `REPAIR`(用户拒绝) / `HALT`(用户接管) |

### 3.5.6 现状结论(回答"框架能否支持")

**闭环的全部节点能力已就位,且端到端自愈已验证。** `PARSE → VALIDATE → RENDER → MESH → COMPILE → RUN → PHYS_CHECK → DIAGNOSE → REPAIR` 各态均有落点:runner 产 `RunReport`,`diagnose` 判 `PhysCheck`/`Diagnosis`+`suspect_fields`,`dsl_fixer` 据此提白名单内的定向 patch、重校验后产候选 DSL'。

闭环自愈集成验证(确定性,假 LLM 顶替修复决策):故意把 `solver.max_iter=2` → `RUN` 得 `converged=False` → `DIAGNOSE` 判 `not_converged`(suspect=solver)→ `REPAIR` 把 `max_iter` 改 1000 → 重跑 `converged=True`、温度有界 → `PHYS_CHECK` 通过、`DIAGNOSE` 返回 None → `DONE`。一圈 `RUN→DIAGNOSE→REPAIR→RUN` 走通。

**编排已落地(含全链)**:`agent_mfem/flow/pipeline.py` 的 `build_flow(with_parse=)` 用 `Flow`+`FnNode` 把 `[parse →] run/phys_check/diagnose/repair/confirm/done/halt` 按 §3.5.5 路由表连成图(`run` 节点=`runner.probe_dsl`,涵盖 RENDER+MESH+COMPILE+RUN;`parse` 节点=`parse_intent`,自带 ASK_USER),含 `CONFIRM` 钩子与 `max_attempts` 预算。入口:`run_repair_loop(dsl,...)`(从 DSL 起)/`run_from_intent(intent,...)`(从 NL 起,全链)。Flow 引擎实跑通:① 有效修复→`DONE`;② 无效修复+预算=1→`HALT(budget_exhausted)`;③ **全链 NL→DSL→RUN→`DONE`**;④ **全链含自愈**:NL→DSL(max_iter=2)→RUN 不收敛→DIAGNOSE→REPAIR→CONFIRM→RUN 收敛→`DONE`。demo:`demo/flow_demo.py`(NL 文本走全链 / .json 走闭环 / 无参注入故障演示自愈)。
两条反查通道(编译期 `field_map`、运行期 DIAG)——闭环承重墙——均已就位验证。

**后续硬化(非阻塞)**:`CONFIRM` 接真用户交互(demo 已用 `read_line` 控制台确认);防震荡(同错签名连续两次即停,现仅预算计数);如需更细的失败定位,可把 `run` 拆成 RENDER/MESH/COMPILE/RUN 独立节点。

### 3.6 S1 领域知识库与阶段化 RAG

#### 3.6.1 技术选型

第一版采用**本地混合检索**,不引入独立向量数据库:

1. **知识表示**:`knowledge_base/cards/*.json` 中一条 JSON 对应一张语义完整的知识卡,不按固定
   token 长度盲切。卡片显式记录 `kind/stages/applicability/dsl_fields/guidance/
   contraindications/verification/source`。
2. **关键词召回**:SQLite FTS5 `trigram` tokenizer + BM25。它能保留 `not_converged`、
   `physics.boundary`、MFEM 类名等精确错误特征,对中英文混合语料也可做子串匹配。
3. **语义召回**:Sentence Transformers + `BAAI/bge-small-zh-v1.5` 生成归一化向量;
   语料规模预计远小于 1 万张卡,直接精确余弦扫描即可,暂不使用 FAISS/Qdrant/Chroma。
4. **融合**:关键词排名与稠密排名用 Reciprocal Rank Fusion (RRF) 合并;先按
   `stage/problem_type/dim/mesh_backend/error_class` 过滤,再取 Top-K。后续只有在语料和延迟
   数据证明有必要时才加入 CrossEncoder reranker。
5. **持久化**:卡片和来源清单进 Git;可重建的 SQLite/向量索引写入 `.rag_store/`,不进 Git。

选择这套方案的原因是:语料小、中文和 MFEM 精确标识符并存,需要同时保留词法命中和语义召回;
本地索引无服务依赖,便于复现实验、记录每一路分数并做“仅 BM25 / 仅 dense / hybrid”消融。

#### 3.6.2 在强流程中的调用点

```
用户 intent
    → RAG_PARSE → PARSE(LLM) → VALIDATE → SANITY_CHECK
                                           ├─ ok → RUN → PHYS_CHECK → DONE
                                           └─ issue → RAG_SANITY
                                                     → SANITY_REPAIR(LLM)
                                                     → CONFIRM → SANITY_CHECK

RUN/PHYS_CHECK 失败
    → DIAGNOSE_RULE
    → RAG_FAILURE
    → DIAGNOSE_LLM(可选)
    → REPAIR(LLM)
    → CONFIRM → SANITY_CHECK
```

| 检索节点 | 触发条件 | 查询由哪些确定性字段组成 | 结果消费者 |
| --- | --- | --- | --- |
| `RAG_PARSE` | 进入 `PARSE` 前;用户补充导致问题类型变化时可重查 | intent、problem type、dim、source type、missing fields | `intent_parser` |
| `RAG_SANITY` | `SANITY_CHECK` 产生 warning/error | issue code、metric、threshold、DSL 字段和当前值 | `SANITY_REPAIR` |
| `RAG_FAILURE` | 规则诊断非空 | phase、A/B/C、klass、错误签名、backend、suspect_fields、历史尝试 | `DIAGNOSE_LLM` 与 `REPAIR` |

`RAG_FAILURE` 是首要落地点:规则层先把自由文本错误压缩成稳定的 `klass + suspect_fields`,
检索再只返回相关失败卡,最后仍由 `apply_patch` 白名单、`from_dict` 重校验和用户 `CONFIRM`
控制修改。B 类能力缺口和 C 类框架 bug 可检索解释/开发建议,但不进入 DSL 自动修复。

#### 3.6.3 检索产物与可观测性

每次检索写入 `state["retrieval_history"]`,至少记录:

```python
{
    "purpose": "parse|sanity|failure",
    "query": str,
    "filters": dict,
    "hits": [{"card_id": str, "score": float, "source": str}],
    "index_version": str,
    "latency_ms": float,
    "consumed_by": "PARSE|SANITY_REPAIR|DIAGNOSE_LLM|REPAIR",
}
```

提示上下文只携带少量 Top-K 卡片,每张以稳定的 `[KB:<card_id>]` 标识并附来源。论文评测同时报告
离线检索 `Recall@K/MRR` 和端到端指标(诊断分类准确率、首次修复成功率、修复轮数、无效 patch
占比、额外时延)。

#### 3.6.4 与 S4 工具预取的关系

RAG 是低风险、只读、可取消的首选预取工具。`DIAGNOSE_RULE` 完成后,运行时可一边让 LLM
细化诊断,一边按规则 `klass` 投机预取修复卡;若最终诊断签名一致就提交,否则丢弃并重查。
预取命中判据为 `(phase, klass, suspect_fields, DSL fingerprint)` 一致,命中/丢弃均进入 trace。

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

    # S1 知识检索
    "retrieval_context": dict[str, str],       # purpose → 注入 LLM 的带来源上下文
    "retrieval_history": list[dict],           # query/filter/hit/score/latency/index version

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
| `agent_mfem/knowledge/` | S1 知识卡模型、SQLite 索引、混合检索与上下文组装 |
| `knowledge_base/cards/` | 可审计、可版本化的领域知识卡 |
| `pipeline_demo.py` | 当前仅覆盖"编译错误→重写 C++"的 baseline,新架构上线后可作为对照实验 |

S1 当前准备状态:
1. `knowledge/models.py` — 知识卡、阶段查询、检索命中与 trace 契约。
2. `knowledge/store.py` — SQLite FTS5/BM25 与可选稠密向量、RRF 融合。
3. `knowledge/service.py` — 检索服务与带 `[KB:id]` 来源上下文组装。
4. `scripts/build_knowledge_index.py` — 从 `knowledge_base/cards/` 重建 `.rag_store/` 索引。
5. `scripts/evaluate_knowledge_retrieval.py` — 在 `knowledge_base/eval/` 上计算 Recall@K/MRR。
6. 下一步只需在 `flow/pipeline.py` 加 `RAG_PARSE/RAG_SANITY/RAG_FAILURE` 薄节点,并让对应
   LLM prompt 接收 `retrieval_context`;不把知识库做成 LLM 可自由调用的通用 Tool。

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
- 2026-06-23:DSL 落地为 **JSON + 纯 Python render**(非 yaml/Jinja2);几何从 mesh_file 演进为 **命名面 + builtin Cartesian / gmsh 双后端**(多材料用 gmsh 命名材料块,§2/§6 初稿据此过时)。
- 2026-06-23:生成的 cpp 内嵌 **DIAG-JSON**(收敛/温度/属性/NaN),作为 `RUN`→`PHYS_CHECK`/`DIAGNOSE` 的运行期信号源。
- 2026-06-23:补 §3.5 **运行状态机(状态清单 + 状态转移表 + A/B/C 错误分类)**;明确"校验过的 DSL 编译不过 ⇒ 怀疑 render bug(C)而非改 DSL(A)";确认唯一缺失环节是 COMPILE/RUN runner → DIAGNOSE 分类 → REPAIR。
- 2026-06-23:落地 `agent_mfem/runner.py`(COMPILE/RUN 探针):`probe_dsl`/`compile_and_run`/`run_binary`/`compile_cpp` → `RunReport(ok,phase,compile_log,returncode,timed_out,stdout,stderr,diag)`,`phase∈{compile,run,done}` 对接转移表;四分支(done/编译错/运行崩溃 rc≠0/超时)均已验证。剩 DIAGNOSE 分类 + PHYS_CHECK + REPAIR + flow 编排。
- 2026-06-23:落地 `agent_mfem/diagnose.py`(PHYS_CHECK + DIAGNOSE):`phys_check(diag,dsl)`→`PhysCheck`(收敛/有限/无源时最大值原理界);`diagnose(report,dsl,phys)`→`Diagnosis(phase,category A/B/C,klass,evidence,suspect_fields)`,编译错经 `field_map` 反查、运行/物理错按类→字段。补 §3.5.4 Node 表(含用 LLM/Tools 列)+ §3.5.5 Flow 路由表。剩 REPAIR(dsl_fixer)+ flow 编排。
- 2026-06-23:落地 `agent_mfem/agent/dsl_fixer.py`(REPAIR):`repair(llm,dsl,diag)` 用单工具 `patch_dsl`(点路径)提定向修改,`apply_patch` 按前缀白名单(`suspect_fields`)+`from_dict` 重校验双重守卫,产候选 `RepairResult.dsl`。假 LLM 验证:一轮修复/出界回灌/非法值重校验回灌。**端到端闭环自愈验证通过**(max_iter=2 不收敛→诊断→修复→重跑收敛→DONE)。机制层零缺口,仅剩用 `flow/` 编排成图 + CONFIRM + 预算计数。
- 2026-06-23:落地基础编排 `agent_mfem/flow/pipeline.py`:`build_flow()` 七节点(run/phys_check/diagnose/repair/confirm/done/halt)按 §3.5.5 路由表连图,`run_repair_loop()` 入口;Flow 引擎实跑通 DONE 路径与 HALT(budget_exhausted) 路径。
- 2026-06-23:接入 `PARSE` 节点(`build_flow(with_parse=True)` + `run_from_intent`),全链 NL→DSL→Run→Diagnose→Repair 打通;Flow 引擎实跑 NL→DONE 与「NL→max_iter=2 不收敛→自愈→DONE」。demo `demo/flow_demo.py`(NL/JSON/无参三态)。剩硬化:真 CONFIRM(demo 已接)/防震荡/细分 RENDER·MESH·COMPILE·RUN。
- 2026-06-24:gmsh `generate` 支持**基体+内嵌块**(matrix+inclusions):放宽 `tiling.grid_cells`——`boxes` 中 `None` 项=单个可选背景 region,未被任何内嵌块覆盖的格子归背景(内嵌块优先、互不重叠仍报 overlap、无背景时缺格仍报 gap=严格拼块向后兼容)。schema `_check_backend` 允许 generate 下至多一个省略 box 的背景 region;`geo.py` **零改**(本就 `boxes=[r.box for r in regions]` 含 None、按 `c.region` 分物理组)。render 也零改(背景只是又一个 region,PWConst 向量天然覆盖)。新例 `examples/steady_heat_inclusions_3d.json`(5³ 立方体钢基体 + 两个铜热源块)端到端验证:gmsh→MFEM 编译运行,num_materials=3、CG 收敛、无 NaN、T∈[21,127]℃(热源 127℃、边界冷却近 20℃)。负例(重叠/留缝/双背景)与旧拼块例子回归全过;intent_parser 提示加"基体+内嵌块"排布(顺带删掉已过时的"3D 不支持自动几何"),假 LLM 驱动 NL→DSL 通。
- 2026-06-24:`DIAGNOSE` 叠**可选 LLM 增强层** `agent_mfem/agent/diagnoser.py`:`refine_diagnosis(llm,report,dsl,rule,*,geo_text)` 读完整上下文(DSL + 几何 .geo + DIAG + stderr),重判 A/B/C、识别规则看不到的几何语义错(region.box 重叠/留缝、命名面↔Physical 组不符、退化几何)、产 `root_cause`;**LLM 的 `suspect_fields` 直接作 REPAIR 白名单**(护栏改为 `from_dict` 重校验 + CONFIRM),失败回退规则基线(只增强不阻断)。`Diagnosis` 加 `root_cause` 字段;`_diagnose` 节点先算规则基线(存 `state["rule_diagnosis"]` 供 ablation)再按 `llm_diagnose` 开关叠 LLM;入口 `run_repair_loop/run_from_intent(..., llm_diagnose=False)`,`demo/flow_demo.py` 默认开。几何取数 `pipeline._geo_text`(file 模式读、generate 模式 `build_geo` 现生成、builtin→None)。假 LLM 冒烟全过:细化/无工具回退/A 类空白名单回退/B 类留空/节点开关两态。
- 2026-06-24:**瞬态热**(structural 级,minimal 范围):`render()` 按 `problem.type` 分派,`render_steady`(改名,函数体不变)+ 新增 `_render_transient`。瞬态 `ρc∂T/∂t=∇·(k∇T)+f`,后向欧拉;数值方案=**抬升消元**:`T=w+T_D`(`T_D` 常定温抬升,`w≡0` 于 essential),每步解 SPD `(M+dt·K)w^{n+1}=M·w^n+dt(b−K·T_D)`,齐次 Dirichlet 一次对称消元、无逐步抬升。先手写原型对照稳态极限验证(`max|瞬态_∞−稳态|~1e-7`)再接渲染器。schema 加 `problem.type='transient_heat'`、`material/region.density+specific_heat`(→ρc)、`physics.initial_temperature`、`numerics.time{t_end,dt,scheme}`、`output.save_every`,跨字段校验(瞬态必填 time/初温/ρc;瞬态放宽"必须有定温/对流"——初值已定解)。新例 `transient_heat_2d`(对照稳态 [0,100] 精确吻合)、`transient_heat_inclusions_3d`(基体+双热源,从 20℃ 加热)。
- 2026-06-24:**修复稳态渲染器既有悬垂指针 bug**(瞬态验证时发现):稳态 Neumann/Robin 把 `Array<int> mk` 和 `ConstantCoefficient` 声明在逐面 `{}` 块内,但 `Assemble()` 在块外——积分器存的是指针,Assemble 时已析构=UB,**多对流面时给出错误结果**(如内嵌块稳态曾报 T_max=127℃,实为 191℃)。修法:按瞬态写法把 marker/系数提到函数作用域(`_render_steady` 加"边界 marker+系数"段)。验证:① builtin 对流+源 稳态 1.2845 == 瞬态 1.2845(差 0);② 内嵌块稳态修复后 [58,191] == 瞬态 [58,191];③ 4 个纯导热例子逐字节零回归、仅 2 个含对流例子变化(=修复)。旧日志里内嵌块"T∈[21,127]℃"为修复前的错误值,正确值 T∈[58,191](瞬态)/稳态 T_max=191。
- 2026-06-25:**高斯体热源(静态/移动)**。先短暂探索过"掩模受热=扫描狭缝面热流"(reading B),但用户回退、改做更通用的**高斯体热源**(W/m³,`physics.source`,经 `DomainLFIntegrator` 进 RHS)。选型要点同前:热源按**是否随时间变**分而非按形状——静态高斯 = 一个固定 `f(x)`,**装配一次,稳态+瞬态都能用**;移动高斯 `center(t)=center+velocity·t` 时变 → 仅瞬态、每步重装配。schema:`Source` 由单 `{value}` 升级为判别联合 **`ConstantSource | GaussianSource`**(`type` 鉴别,与 BC 同款),`Physics.source` 加 `@field_validator(mode="before")` 把旧 `{value:…}` 注入 `type=constant`=**完全向后兼容**;`GaussianSource{amplitude,center,sigma,velocity?}`;`_check_source` 校验 center/velocity 长度==dim、移动⇒必瞬态、高斯仅 builtin(多材料 gmsh 用分区常数源,拒绝叠加)。render:抽共享 `_source_coef_lines`(constant→`ConstantCoefficient`;gaussian→发一段高斯的 `FunctionCoefficient` lambda,**仅移动时带 `double t` 时变签名**,`exp` 故 `#include <cmath>`),稳态/瞬态共用;移动时瞬态循环里建 `LinearForm bsrc`(域积分版)每步 `f_coef.SetTime(n·dt)`→`bsrc.Assemble()`→`geff=g+bsrc`→`r.Add(dt,geff)`。**改动全在 `if moving`/`if gaussian` 守卫内 ⇒ 8 个旧例子 old-vs-new 逐字节全等**(git-stash 验证)。intent_parser 加 `set_gaussian_source`(给 velocity 即自动转瞬态)+ 系统提示"高斯/移动热源"段 + finalize 的"无源"假设修正(高斯不再误报)。新例 `gaussian_source_steady_2d`(定温 20 壁 + 中心热点,T∈[20,52.6]℃ 干净局部峰)、`gaussian_source_moving_2d`(绝热、热点 0.08m/s 扫过,T∈[20,27.4]℃ 带尾迹,前方仍 20)。验证:静态/稳态、静态/瞬态(装配一次)、移动/瞬态、3D 移动(T∈[20,198])全编译运行收敛有界有限;负例 移动+稳态/center 长度错/高斯+regions 均拒;真 ECNU LLM 的 NL 测试 `scripts/nl_test_gaussian.py`(激光热点扫过)通过。**范围外**:高斯叠多材料(需 `SumCoefficient`)、各向异性 σ、面热流版(掩模 reading B 留待需要时再做)。
- 2026-06-26:**移动高斯热源支持自定义路径**(折线/扫描/拐弯)。把"custom path"落为**分段线性路点**(最标准的结构化任意轨迹表示;不做参数曲线/表达式 codegen=避免任意 C++ 注入)。schema:`GaussianSource` 加 `path: list[Waypoint]`(`Waypoint{t, point}`),`center` 改为可选——位置三选一**互斥**:① center(静态)② center+velocity(匀速直线)③ path(路点折线);`_check_source` 校验 path 与 center/velocity 互斥、≥2 路点、t 严格递增、各 point 长度==dim、path⇒必瞬态。render:`_is_moving` 对 path 也返 True(故**自动复用**已有的移动机制 bsrc/geff/`SetTime`+每步重装配,时间循环零改);新增 `_gaussian_path_lines` 发一段时变 `FunctionCoefficient`——内联 `ts[N]`/`cs[dim][N]` 常量数组,运行时**分段线性插值** `xc(t)`(端点外 clamp,`while` 找区间段),`exp` 故 `#include <cmath>`。intent_parser:`set_gaussian_source` 加 `path`(复用 `schema.Waypoint`)、`center` 改可选、handler 三模式分派 + 系统提示"自定义路径"条。新例 `gaussian_source_path_2d`(L 形:[0.02,0.02]→[0.08,0.02]→[0.08,0.08],T∈[20,25.7]℃ 带 L 尾迹)。验证:render+compile+run 收敛有界、路点数组与插值 C++ 正确;负例 path+center/单路点/t 非增/path 维度错/path+稳态 全拒;静态高斯回归 ACCEPT、8 旧例 + 2 高斯例渲染零回归;intent_parser 直驱(无 LLM)path→finalize 出 `GaussianSource.path`;真 ECNU LLM 的 NL 测试 `scripts/nl_test_gaussian_path.py`(激光按折线扫过)通过(正确出 3 路点、center/velocity=null)。**顺带修 bug**:`diagnose._has_source` 原写死 `source.value`,GaussianSource 无 `.value` → AttributeError(用户实测命中),改 `isinstance(GaussianSource)→amplitude else value`。
- 2026-07-06:**S1 RAG 技术路线确定**。MFEM API 与弱形式继续由版本锁定模板持有,RAG 不生成
  代码;知识检索由状态机在 LLM 决策前强制调度。第一版采用结构化 JSON 知识卡 +
  SQLite FTS5 trigram/BM25 + `BAAI/bge-small-zh-v1.5` 稠密向量 + RRF,小语料精确余弦扫描,
  不引入独立向量数据库。首要接入链为
  `DIAGNOSE_RULE → RAG_FAILURE → DIAGNOSE_LLM/REPAIR`,随后补 `RAG_PARSE` 与 `RAG_SANITY`。
- 2026-09-02:**三维薄板移动狭缝面热流**。新增独立于 boundary 的
  `physics.surface_sources[]/SlitSurfaceSource{face,peak_flux,length,width,angle_deg,
  edge_smoothing,center,velocity,active_time}`；`peak_flux` 采用进入固体为正的 W/m²，
  通过 `BoundaryLFIntegrator` 加入 RHS，可与同面 convection 及 gmsh 多材料叠加。移动/时间窗
  载荷归入统一 `bdynamic`，每个后向欧拉步 `SetTime→Assemble`；schema 拒绝 2D、错误面内
  维数、移动稳态及 Dirichlet 同面冲突。NL 增 `set_slit_surface_source`，sanity 增狭缝切向
  网格和单步扫描距离检查。例 `moving_slit_surface_3d` / case7 用石英薄板顶面有限曝光扫描，
  独立 MFEM 参考程序验证吸收 1.92 J、内能增加 1.92 J、相对守恒误差约 7e-13；加密后
  RMS 变化约 1.44%、Max 约 7.76%。硬边缘模式保留(`edge_smoothing=0`)，基准用有限 tanh
  边缘过渡降低移动不连续载荷的网格敏感性。
