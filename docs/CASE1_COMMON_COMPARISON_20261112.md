# case1 共同验收与真实双组联调（2026-11-12）

本次工作补齐 case1 的共同验收，并执行一轮原始自然语言双组测试。
这是开发阶段联调，不作为稳定成功率或架构优势的结论。运行目录使用 UTC 时间戳。

## 验收依据

- 原始需求保持 `case/case1/prompt.txt` 不变；两组输入字节及 SHA256 一致。
- 二维 0.1 m 方板，导热系数 50 W/(m·K)、体热源 4e6 W/m³，左右 100/20 ℃、上下绝热。
- 独立解析参考：`T(x,y)=100+3200*x-40000*x*x`；不读取参考 GF、不调用被测 DSL 渲染器。
- 在独立 41×41 背景网格中心处读取实际 native GF，保存 RMS、Max 与采样参考量程。
- Max/采样参考量程上限预先固定为 2%；它是项目工程门槛，不是官方允差或连续区域误差界。
- 同时核查执行、物理声明、实际网格、原生场、ASCII VTK 引用完整性及最终 VTK/GF 一致性。
- 网格拓扑、密度、有限元阶次和求解器没有额外统一限制；ZZ 不参与外部精度评分。

契约见 [case1.json](/Users/ych/Desktop/GraduationProject/agent-mfem/benchmark/contracts/comparison/case1.json)，
参考实现见 [case1_reference.py](/Users/ych/Desktop/GraduationProject/agent-mfem/scripts/case1_reference.py)。

## 联调中修正的采样问题

独立手写 MFEM/Gmsh 参考程序生成的 native 场正确，但其 VTK 按单元重复顶点：
738 个导出点中只有 144 个唯一坐标。仅依赖 `Mesh::FindPoints` 的邻接搜索会漏掉
97/1681 个实际内部采样位置，从而误报 VTK 不覆盖计算域。

`tools/probe_field.cpp` 现在保留原有定位结果，仅对未定位位置检查其他候选单元，
通过 MFEM 逆变换确认其确实在单元内部。线性几何使用顶点包围盒筛选；曲线几何不采用该筛选。
没有焊接或重新剖分网格，也没有调整温度误差门槛。三角形包围盒内、实际单元外的点仍被拒绝。

## 本地验证

- Agent-MFEM 完整测试：407 项通过，95.582 秒；日志 `out/case1_full_tests_20261112.log`。
- Codex 对照侧完整测试：75 项通过，20.455 秒；日志 `out/case1_codex_full_tests_20261112.log`。
- 新增 case1 解析参考测试 5 项、真实独立 MFEM/Gmsh 验收测试 8 项。
- 独立参考正例完整通过，native 固定点 Max 误差约 6.78e-11 K。
- 错误边界/热源声明、错误单位、10 K 温度偏移、损坏 PVD 和缺失 GF 均被拒绝。
- 同一真实结果经 repeat、Agent 和 Codex 三种目录适配，检查状态与数值指标一致。

## 真实运行配置

模型按用户确认记录为 DeepSeek V4，服务请求别名 `ecnu-max`；两组思考关闭、不显式指定 temperature。
两边 API 协议和系统提示不同，不能只根据服务别名推断所有推理配置完全一致。
Agent 使用当前快照和 adaptive ZZ；Codex 配置工具包 1.1.1、MCP 服务及工作流提示。
实际使用 MCP 还是终端工具，以调用日志为准。每组独立总预算 900 秒，串行运行。

```bash
cd /Users/ych/Desktop/GraduationProject/codex-deepseek
./run_comparison.sh case1 -k 1 --timeout 900 --codex-mcp
```

该命令会调用模型。契约与参考文件不复制给候选系统；外部验收在任务结束和进程清理后执行。

本轮目录：
[双组记录](/Users/ych/Desktop/GraduationProject/codex-deepseek/workspace/comparison_two_arm/case1/20261111T170720Z_1900e827)。

## 真实运行结果

| 组别 | 执行与共同验收 | 总时间 | API tokens | 最终阶次 / DOF | native 固定点 Max |
| --- | --- | ---: | ---: | --- | ---: |
| Agent-MFEM 快照＋ZZ | COMPLETED / PASS | 8.623 s | 18,876，完整 | P2 / 4,225 | 1.735e-8 K |
| Codex＋工具配置 | TIMEOUT / FAIL | 900 s 截止，含清理 900.232 s | 未知，不完整 | P3 / 56,644（额外诊断） | 1.076e-9 K（额外诊断） |

Agent 初始 P1 的 ZZ 为 2.954%，由 LLM 选择升至 P2 并实际重算，最终 ZZ 比值为 3.589e-9。
普通故障修复为 0 次，数值精度改进为 1 次；本例没有执行网格加密。该行为不使用外部解析误差。

Codex 在截止时缺少 `output/metadata.json` 和 `RESULT.md`，共同验收未能适配完整提交。
没有 `turn.completed`，因此不能给出完整 token 成本；900 s 也不能当作真实完成时间计算加速倍数。
两组进程清理均完成，Codex 清理记录无存活任务进程。

在进程停止后，额外读取 Codex 已留存的 mesh/GF 和 VTK：native RMS=3.008e-10 K、
Max=1.076e-9 K；导出 VTK Max=0.01602 K，最终 VTK/GF 差异 Max=0.01602 K。
温度单位按源码边界声明为摄氏度读取，因元数据缺失仍需明确这一假设。
这些文件本身具有很好的采样精度；额外诊断不填补候选元数据，也不把超时提交改为 PASS。

Codex 原始轨迹有 159 个已完成终端请求项，其中 139 completed、18 failed、2 declined；
这些数值不是模型调用数或修复次数。实际 MCP 模型调用为 0；3 条 native 工具进程请求均在
启动前因 `ps` 权限失败。模型使用过工具包的 C++ 辅助函数，但运行主要通过直接终端命令完成。

机器记录见 [本轮证据](/Users/ych/Desktop/GraduationProject/agent-mfem/docs/results/case1_common_comparison_20261112.json)，
额外场诊断见 [诊断记录](/Users/ych/Desktop/GraduationProject/agent-mfem/docs/results/case1_codex_artifact_diagnostics_20261112.json)。

## 执行环境问题

本轮 Codex 终端工具的进程登记需要查询进程身份，`ps` 在其 workspace-write 执行环境内返回 EPERM。
doctor 被自动审批拒绝；日志明确记录审批请求返回 ECNU 401「获取第三方元数据失败」。
这不是已经确认的仿真物理错误，也不能据此认定用户模型凭据失效。
实验控制器没有在运行过程中修改提示或候选程序，也没有代替候选执行或放宽被拒绝的环境检查。
模型自身的修改与重算由原始日志保留。

因此，本轮属于工具接入受环境限制的预实验。独立验收仍如实报告候选产物，
但不能用本轮耗时或失败证明工具正常可用条件下的系统优势。
当前工作区也不具备严格的读取隔离。后续正式对照前，仍需解决工具进程登记和审批接口问题，
验证工具实际可用，再冻结提示、预算和验收；本轮记录完整保留，不并入健康工具基线的正式成功率。
