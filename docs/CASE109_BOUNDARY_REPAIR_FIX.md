# case109：热流误判与错误修复修正

2026-10-16。已修正导致底部 20 W 加热被删除的检查规则，并增加热边界保护。
本次使用固定 DSL、本地 MFEM/Gmsh 和模拟工具调用验证，远程 LLM 调用为 0；
此前 Codex/Agent-MFEM 对比的失败记录保留，本报告不替代那次实验。

## 修改

- `diagnose.py`：非零 Neumann 通量（输入或输出）使环境温度包络不再适用。
  此时 `expected_bounds=null`，保留收敛、非有限节点和异常巨大温度检查。
  零通量无源问题仍执行原来的温度范围检查。
- `dsl_fixer.py`：在 schema 校验后比较修复前后的实际对象，保护边界条件、
  体热源、面热源、初始温度，以及区域热源的名称、作用范围和强度。
  替换整个 `physics` 对象也不能绕过保护。确定性 D/H 修复经过同一检查。
  数值参数和白名单内的材料属性修正仍可进行；改变既定载荷需要修正输入。
- `pipeline.py`：自然语言入口将原始需求传给修复器，拒绝原因保留在失败结果中。
- `intent_parser.py`：文件几何在 finalize 前必须显式填写全部命名面；遗漏的四侧
  不再静默补成绝热。提示词要求按原始需求与标签处理“其余全部表面对流”。
  明确绝热或不存在的标签可显式填零通量；普通内建网格的省略默认规则不变。

该保护以已解析 DSL 为基准，不能证明自然语言解析本身完全正确。
逐面填写也不能证明每个标签都选对了边界类型，仍需独立几何和物理审计。

## 验证

完整测试：`venv/bin/python -m unittest discover -s tests -v`，246 项通过。
随后补充体热源/面热源保护用例，专项 13 项全部通过：

```bash
venv/bin/python -m unittest discover -s tests -p 'test_heat_boundary_repair.py' -v
venv/bin/python scripts/verify_case109_boundary_repair.py
```

专项覆盖正确参考温度、正负及零通量、异常结果仍被拒绝、错误补丁退回、
父对象替换、确定性修复路径、原始需求传递，以及文件几何漏面后重新填写。
模型工具调用均为明确标注的模拟序列，不是新一轮模型成功率实验。

实际 MFEM 使用原始四面体/P1 网格：4912 单元，1523 自由度，172 次迭代。

| 指标 | 修正后固定 DSL 验证 |
| --- | ---: |
| 温度范围 | 82.774190–84.071814 ℃ |
| 底部输入功率 | 20.000000 W |
| 对流散热功率 | 20.000000 W |
| 相对热量不平衡 | 2.91e-14 |
| 对冻结 P2 参考场的最大采样误差 | 0.059997 K |
| RMS 采样误差 | 0.014420 K |
| 实体内采样点数 | 3763（17³ 背景采样） |
| 错误物理修复次数 | 0 |
| PVD 与 GF 抽样最大差异 | 4.99e-5 K |

PVD/PVTU/VTU 已生成并重新读取。现有求解器 ASCII 输出为六位有效数字，
因此约 83 ℃ 温度的导出舍入步长为 1e-4 K；导出一致性检查使用 1e-4 K。
第一次验证误用了参考程序十二位输出的 1e-6 K 容差，只有导出检查失败；
修正验证脚本的输出精度假设后通过。没有改变物理误差阈值、参考场或候选求解器。

仍保留一个独立限制：ZZ 梯度能量指标约 14.27%，高于原来的 2% 目标；
原需求锁定网格与阶次，流程因此仍为 `HALT: accuracy_actions_locked_by_requirement`。
物理检查通过及 0.060 K 的采样误差不等于 ZZ 达标，两者定义不同。
本次没有放宽精度目标或改变原题来让流程显示 DONE。

- [机器可读记录](results/case109_boundary_repair_fix.json)
- [原始验证结果](../out/case109_boundary_fix_xafyjt5b/verification.json)
- [完整测试日志](../out/case109_boundary_fix_xafyjt5b/unit_tests.log)
- [ParaView PVD](../out/case109_boundary_fix_xafyjt5b/candidate/case109/case109.pvd)
- [修正实现](../agent_mfem/diagnose.py)
- [热边界修复保护](../agent_mfem/agent/dsl_fixer.py)
- [专项测试](../tests/test_heat_boundary_repair.py)
- [真实 MFEM 验证脚本](../scripts/verify_case109_boundary_repair.py)
