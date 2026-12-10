# 时变温度、热流与对流边界

## 使用

自然语言需求（NL）可以直接用LaTeX数学格式，例如：

\[
T_R(t)=100\sin\left(\frac{\pi t}{40}\right),\qquad
q_{\mathrm{in}}(t)=1000+500t,\qquad
T_{\infty}(t)=20+2t.
\]

两个`.txt`示例已采用LaTeX，包含单位、分式、隐式乘法和上下标。
LLM负责理解数学含义，并通过工具将公式转换为DSL中的受限表达式，例如`100*sin(pi*t/40)`。
用户无需填写DSL或C++。这是自然语言解析能力，不是任意LaTeX公式的确定性符号解析器；
DSL仍使用下述表达式语法及校验，不能将原始LaTeX直接填入`expression`。

LaTeX版两个示例均已用真实`ecnu-max`验证：各两轮解析，公式、单位与输入热流符号转换正确，
随后MFEM求解完成并生成GF、mesh和PVD。定温示例固定离散化进行对照，测点结果与原表达式版本一致；
热流/对流示例也与原版本一致。相关22项测试通过。
两次均为report模式，此验证不代表空间ZZ达标或时间精度已评估。
报告：[latex_boundary_real_agent_smoke.json](results/latex_boundary_real_agent_smoke.json)。

瞬态 Dirichlet 边界的 `temperature` 支持摄氏度数值、时间公式或时空公式。下面是只含时间的写法。

```json
"right": {
  "type": "dirichlet",
  "temperature": {"type": "expression", "expression": "100*sin(pi*t/40)"}
}
```

`t` 的单位为秒，三角函数采用弧度。`flux/h/t_inf` 使用时间表达式，支持数字、`t`、`pi`、括号、四则运算及单参数 `sin/cos/exp`。
定温 `temperature` 还支持全局坐标，例如 `20+5*y+2*t`。此时会用指定面的坐标范围校验公式，瞬态求解每步重新投影定温场。空间公式也可用于稳态定温。详见 [时空定温示例](../examples/heat_longer.json)。

热流与对流示例：

```json
"left": {"type": "neumann", "flux": {"expression": "-(1000+500*t)"}},
"right": {"type": "convection", "h": {"expression": "20+5*t"},
          "t_inf": {"expression": "20+2*t"}}
```

`flux`单位为W/m²，沿外法线为正，负值表示输入实体；`h`单位为W/(m²·K)，
整个计算区间内必须严格为正；`t_inf`单位为℃。公式校验同时检查`h*T_inf`与`dt*h`不会溢出。

自然语言解析工具`set_boundary`也使用同一模型，默认工具schema和提示词已经包含公式对象。
解析快照保存完整公式，不能在最终时刻求值后用一个常数替代。
不需要新增启用开关。

```bash
# 固定DSL本地验证，不调用模型：
venv/bin/python scripts/verify_time_boundary.py

# 自然语言示例，调用现有模型；记录ZZ，不自动反复升阶/加密：
venv/bin/python demo/flow_demo.py \
  --prompt examples/transient_heat_time_boundary_3d.txt \
  --yes --dump-solution --accuracy-mode report
```

完整固定DSL：`examples/transient_heat_time_boundary_3d.json`。

热流与对流的完整示例为`examples/transient_heat_time_loads_3d.json`和对应`.txt`。
离线运行不需要API：

```bash
venv/bin/python scripts/verify_time_boundary_loads.py

venv/bin/python demo/flow_demo.py \
  examples/transient_heat_time_loads_3d.json --yes --dump-solution --accuracy-mode report
```

自然语言端到端测试将上面的JSON位置参数改为
`--prompt examples/transient_heat_time_loads_3d.txt`，使用现有模型配置。

## 校验和求解

`agent_mfem/dsl/time_function.py`使用Python AST白名单校验并生成表达式C++，不使用`eval/exec`，
也不把原始公式字符串直接拼入C++。拒绝属性访问、导入、索引、自定义函数等语法，限制文本和AST大小。
区间运算检查整个仿真区间的潜在除零与非有限值；它是保守检查，含有相互抵消项的合法表达式
也可能被拒绝，此时应先化简表达式。生成程序每步还检查边界lift的有限性。

时间相关边界使用T=w+Td(t)，对自由自由度执行后向Euler：

\[
(M+\Delta t K^{n+1})w^{n+1}
=Mw^n+\Delta t[b^{n+1}-K^{n+1}T_d^{n+1}]
-M(T_d^{n+1}-T_d^n).
\]

最后一项是边界变化引起的质量项修正，不能只更新最终显示温度。
Neumann载荷每步在新时刻求值；对流载荷使用`h(t)*T_inf(t)`，Robin刚度使用`h(t)`。
当`h(t)`变化时，重新装配刚度和隐式系统矩阵，并更新求解器及Jacobi预条件器的算子。
仅热流或环境温度变化时只重装配载荷，保留原矩阵。
固定边界的原有路径保留；时变边界可与已有移动热源或时间窗面热源共同使用。
无热源时，物理温度包络使用初温及**整个边界历史**的保守范围，而不是仅用最终边界值。
这可以避免把先升后降的边界导致的合法内部温度误判为越界。

## 验证

基准：[NAFEMS T3 / Abaqus官方说明](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-t3.htm)。
100 mm长、10 mm×10 mm截面金属棒，k=35、ρ=7200、cp=440.5，初温0℃，
左端0℃，右端100sin(πt/40)℃，侧面绝热，至32 s。
官方目标：x=0.08 m处36.60℃。本例用三维实体网格复现沿长度变化的问题。

独立傅里叶级数由T=(x/L)g(t)+w推导，对w的正弦模态积分得到，未使用Agent模板计算参考。
验证比较2048/4096项截断、固定网格下三种时间步、整个长度采样误差及最终边界值。
细时间步的场误差和官方测点误差各要求<0.05 K，此阈值为项目自行设定。
单元测试另用已知精确均匀解T=20+2t、体热源ρcp×2，分别验证二维和三维的一致质量边界修正，
并核对动态面热源与时变lift同时存在的路径。

ZZ仍然只是空间指标，不能证明公式的时间采样已经充分。
本功能也没有扩展稳态专用的`--llm-result-review`到瞬态。

## 2026-10-29 实测

完整回归340项通过（98.885 s），其中新增9项覆盖表达式、工具解析和实际MFEM求解。
固定三维网格40×2×2、二阶H1，三种时间步结果如下：

| dt / s | x=0.08 m测点 / ℃ | 相对独立级数的采样Max误差 / K |
| --- | ---: | ---: |
| 0.4 | 36.404556 | 0.321650 |
| 0.1 | 36.553300 | 0.083059 |
| 0.025 | 36.590609 | 0.023230 |

独立级数在测点给出36.603116℃，官方公布36.60℃；2048→4096项的最大变化6.85×10⁻⁷ K。
三种配置的最终边界值均为58.778525℃，与32 s公式值一致。
这是零API的固定DSL时间步验证，报告见
[time_boundary_verification.json](results/time_boundary_verification.json)。

另运行一次真实`ecnu-max`功能测试：完整自然语言需求加上指定网格、二阶、dt=0.1 s的测试条件，
未提供官方目标温度。模型用两轮工具调用保留`100*sin(pi*t/40)`表达式；
随后MFEM求解320步、正常生成GF，测点36.553301℃、最终边界58.778525℃。
API usage完整报告16101 tokens，解析与求解合计约9.17 s。
该次按report模式运行，全步最坏ZZ约6.85%，未达到2%；这不是已完成空间自适应或时间精度自动修复的结论。
报告：[time_boundary_real_agent_smoke.json](results/time_boundary_real_agent_smoke.json)。
原始日志及产物位于`out/time_boundary_real_agent_623utywx/`。

## 热流和对流的独立校验

`scripts/verify_time_boundary_loads.py`包含五个实际MFEM求解检查：

- 二维、三维线性时变输入热流：通过单元内Gauss积分计算体积平均温度，
  与后向Euler各步输入总能量比较，验证载荷的时间更新及正负号。
- 二维四边`h(t)=1+2t`、环境0℃的冷却：用NumPy独立组装Q1质量、刚度及Robin矩阵并逐步求解，
  与GF中的九个节点比较。另算冻结`h=1`的结果，确保检查能够区分错误的恒定矩阵实现。
- 二维、三维均匀升温精确解`T=20+2t`：时变定温与时变环境温度同时存在，
  三维还改变`h(t)`，核验边界lift、质量修正和Robin矩阵的组合。

这些是功能正确性检查，不是LLM多轮自愈实验，也不用于证明时间步已经收敛。

2026-10-29扩展后的实测：五组独立检查全部通过，温度差均小于2×10⁻¹⁴ K。
其中正确更新`h(t)`与冻结`h=1`的独立计算结果相差约1.935 K，说明矩阵校验可以检出冻结错误。
报告：[time_boundary_loads_verification.json](results/time_boundary_loads_verification.json)。
原NAFEMS T3时间步收敛验证重跑通过；完整回归346项通过（91.671 s）。

真实`ecnu-max`使用新增`.txt`示例完成三轮API调用，保留`flux/h/t_inf`全部公式，
40个时间步求解成功，生成最终GF、mesh及ParaView时间序列。API usage完整报告25044 tokens，
解析与求解合计约29.74 s。示例固定网格与时间步，采用report模式；最坏空间ZZ约21.65%，
没有据此执行精度修复，也没有评估时间离散误差。
报告：[time_boundary_loads_real_agent_smoke.json](results/time_boundary_loads_real_agent_smoke.json)。
原始产物：`out/time_load_real_agent_il8ia3od/`。
