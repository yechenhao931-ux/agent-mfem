# CPU 封装、台阶凹槽与翅片散热器：case108–110

这三例用于验证复杂几何和材料分布下的**三维稳态导热**。所有参数为理想化试验参数，
不是商业 CPU 数据。它们不求解电路、电磁场、空气流动或流固耦合。

| 用例 | 结构与载荷 | 主要验证点 | 输入 |
| --- | --- | --- | --- |
| case108 | 40×40×6 mm 封装，四块芯粒分别发热 12/8/6/4 W，含基板、均热盖、四层 TIM 与封装材料，共 11 个区域 | 功率到体热源换算、多材料贴合、内部热点 | [自然语言](../case/case108/prompt.txt) · [DSL](../examples/steady_heat_cpu_chiplets_3d.json) |
| case109 | 50×40×8 mm 均热块，两个顶部开口盲槽，其中一个有二级下沉台阶，底面输入 20 W | 真正移除槽内体积、最薄 2 mm 底板、槽底/槽壁对流 | [自然语言](../case/case109/prompt.txt) · [DSL](../examples/steady_heat_stepped_pockets_3d.json) · [CAD](../case/case109/geometry.geo) |
| case110 | 50×40×4 mm 底座，六片 3 mm 厚、14 mm 高翅片，底面输入 30 W | 连通实体、开放间隙、翅片全部暴露面散热 | [自然语言](../case/case110/prompt.txt) · [DSL](../examples/steady_heat_finned_sink_3d.json) · [CAD](../case/case110/geometry.geo) |

CPU 采用现有 DSL 多材料几何自动生成。台阶槽和翅片采用随附的**人工编写 Gmsh 文件**，
由现有 `geometry=file` 接口导入；这不意味着 Agent 已能从自然语言自动构造任意 CAD。
三例都假定理想接触、常数导热系数和给定对流系数，无辐射或额外接触热阻。

case109 的 Neumann 热输入误判、错误边界修复和文件几何漏面检查已修正，
本地回归结果与尚存的 ZZ 精度限制见 [修正记录](CASE109_BOUNDARY_REPAIR_FIX.md)。

## 运行与输出

在仓库根目录运行，需要现有 Python 虚拟环境、已构建的 MFEM 与 Gmsh：

```bash
venv/bin/python scripts/verify_electronics_cases.py
# 也可只运行一个案例：
venv/bin/python scripts/verify_electronics_cases.py --case 109
# 生成并验收后，将加密 P2 参考场保存到 case108–110，供比较脚本读取：
venv/bin/python scripts/verify_electronics_cases.py --save-reference
```

脚本每次创建独立的 `out/electronics_<随机标识>/`，不覆盖历史输出；不调用 LLM。
`--save-reference` 会在对应 case 目录保存 `ref.gf`、`ref.mesh`、`ref.meta`、
`reference_values.json` 和 `reference_series/` ParaView 结果文件夹。
只有全部校验通过才保存；若已有不同的参考场，保留旧场并报错。
温度表包含加密参考场的节点温度范围、关键位置温度、加密差异和文件 SHA-256。
这些输出按现有规则被 Git 忽略，新环境需要运行上述命令重新生成。
每个 `caseNNN/` 中包含：

- `candidate/`：真实网格、生成的求解器、MFEM 温度场、ParaView 输出。
- `result.html`：用项目已有导出器生成的交互式表面温度场，可用浏览器打开。
- case108 另有 `chiplet_slice.html`：z=2.25 mm、穿过四块芯粒中心的温度切片。
  切片来自实际求解场的 41×41 次采样，范围为 xy 网格单元中心，边缘略缩进；不是示意温度。
  外表面图看不到封装内部芯粒，判断内部热点应查看切片或 ParaView 体场。
- `candidate_audit/`、`reference/`、`reference_fine/`：独立组装校验和两级二阶参考场。
- `verification.json`：几何、能量平衡、采样误差、关键位置温度与验收结论。
- `negative_control.log`：将温度场整体人为增加 10 K 后，热平衡检查拒绝结果的记录。

输入 DSL 的 `.geo` 相对路径以仓库根目录为基准；验证脚本会转为绝对路径。
自定义 `.geo` 的网格由 `lc` 控制，初始为 2.5 mm、参考加密为 1.75 mm。
仅修改 DSL 的 `resolution` 不会加密这些文件几何。

## C++ 源码与单独运行

三个可编译入口分别为 [case108/reference.cpp](../case/case108/reference.cpp)、
[case109/reference.cpp](../case/case109/reference.cpp)、
[case110/reference.cpp](../case/case110/reference.cpp)。每个入口选择对应物理数据，
共用 [完整参考求解实现](../tools/electronics_reference.cpp)，包含材料设置、
几何校验、弱形式组装、CG 求解、热平衡检查及参考场导出。

`verify_electronics_cases.py` 直接编译这三个入口，分别生成各 case 目录下的
`reference` 可执行文件；生成的候选求解代码位于每次运行的
`out/electronics_<随机标识>/caseNNN/candidate/solver.cpp`，同样经过编译和实际求解。
编译日志保存在对应运行目录的 `reference_compile.log`；报告记录参考入口和共享实现的 SHA-256。

2026-10-16 已直接编译并测试全部三个入口及候选求解器，结果为 3/3 通过。
本轮重新算出的加密参考 `ref.gf/ref.mesh/ref.meta` 与各 case 中已保存的文件逐字节一致。
详见 [C++ 实测记录](results/electronics_cpp_test.json)。

一键验证后，也可在独立输出目录手动运行已编译的参考程序。例如从仓库根目录：

```bash
mkdir -p out/manual_case108
cd out/manual_case108
../../case/case108/reference -m ../../case/case108/ref.mesh -o 2
```

程序接受 Gmsh 或 MFEM 网格，参考输出写入当前运行目录。
正常求解后自动导出 `reference_series/`：

```text
reference_series/
├── reference_series.pvd
└── Cycle000000/
    ├── data.pvtu
    └── proc000000.vtu
```

在 ParaView 中打开 `.pvd`，点击 Apply，选择 `temperature_C` 着色即可。
三例均为稳态结果，只有一帧；P2 温度场按二阶细分采样输出到可视化网格。
验证脚本会读取完整 PVD→PVTU→VTU 链，并抽查导出点温度与原始 GF 相差不超过 1e-6 K。
2026-10-16 三例已生成并保存，详见 [ParaView 导出校验](results/electronics_paraview_test.json)。

带 `-g <温度场.gf>` 时仅执行几何及热平衡审计；该模式不重新求解，
也不能单凭热平衡证明输入温度场已经满足离散方程。

## 边界与物理约定

三维边界属性沿用项目约定：bottom=1、front=2、right=3、back=4、left=5、top=6。
在 case109/110 中，属性 6 是其余暴露面的合并组，包含槽内竖壁、槽底、翅片侧面等，
不是只指外包络最高处的水平面。全部非底面均使用相同的对流系数，所以可以这样分组。
若要给不同槽壁或翅片施加不同边界条件，需要重新设计物理分组与 DSL 映射。

环境均为 25 ℃。case108 顶部 h=600、底部 h=25、四侧 h=10 W/(m²·K)；
case109 非底面 h=80，case110 非底面 h=50。case109/110 底面向内热流分别为
10000/15000 W/m²，DSL 的**向外通量**分别填写 -10000/-15000。

理论固体体积分别为 9.6e-6、12.032e-6、18.08e-6 m³。
按属性 1→6 排列的理论边界面积（m²）：

| 用例 | bottom | front | right | back | left | top 合并组 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 108 | .0016 | .00024 | .00024 | .00024 | .00024 | .0016 |
| 109 | .002 | .0004 | .00032 | .0004 | .00032 | .002848 |
| 110 | .002 | .000452 | .00016 | .000452 | .00016 | .00872 |

## 验收方法与研究范围

[参考程序](../tools/electronics_reference.cpp)硬编码物理参数并独立组装 MFEM 方程，
不读取候选 DSL。检查区域体积、边界面积与位置、CPU 材料位置、收敛和能量平衡：

`输入功率 = ∫Ω q dV + ∫底面 q_in dS = ∫对流面 h(T−25) dS`。

相对热量不平衡须小于 1e-6。参考为同一基础网格上的 P2 与更细网格上的 P2；
CPU 加密密度提示从 [20,20,4] 改为 [30,30,6]。
在 13³ 空间采样点外增加薄芯粒/TIM、槽底、翅片与空隙探针；固体/空隙判定必须与解析几何一致。
预设参考加密差异预算 2%，候选相对加密参考预算 5%，归一化分母均为**参考最大采样温升 T−25**，
不是摄氏温度本身，也不是场的最大最小温差。报告同时保留绝对 K 误差，避免近等温场掩盖梯度差异。

这是一组固定 DSL 的可复现实验基线。参考程序和候选共用 MFEM、CAD 定义，
一次空间加密与有限采样不能构成严格误差界；参考场是数值解，非解析真值。
负例是人为校验器测试，不能作为自然发生的 Agent 错误或自主修复成功案例。
自然语言解析成功率、自动选择求解器、调整迭代上限和网格修复仍需单独运行并留存日志。
现有 `repeat_case.py` 使用不同的温度量程归一化，不能直接套用这里的 5% 阈值。

本次实测数值与运行目录见 [验证记录](results/electronics_cases_verification.json)。

## 2026-10-16 本地实测

| 用例 | P1 自由度 | P1 最高节点温度 / ℃ | 最大采样差异 / K | 最大差异 / 参考温升 | P2 加密变化 / 参考温升 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 108 | 4704 | 75.394 | 1.9382 | 3.8069% | 0.4665% |
| 109 | 1523 | 84.072 | 0.0547 | 0.0926% | 0.0836% |
| 110 | 2519 | 86.941 | 0.1114 | 0.1798% | 0.2241% |

三例相对热量不平衡均小于 3e-13；加 10 K 的人为负例均被拒绝。
case108 的四块芯粒中心温度依次为 75.134、67.081、62.888、58.362 ℃。
各例载荷、尺寸、材料及对流系数不同，不能直接以此表比较三种设计的散热优劣。

本机交互结果文件：

- [CPU 外表面](../out/electronics_d0fywc61/case108/result.html) · [芯粒高度切片](../out/electronics_d0fywc61/case108/chiplet_slice.html)
- [台阶盲槽](../out/electronics_d0fywc61/case109/result.html)
- [六片翅片](../out/electronics_d0fywc61/case110/result.html)

这些生成文件位于被 Git 忽略的 `out/`，新环境须重新执行脚本。HTML 已导出，
本次浏览器工具限制打开本地文件，未完成交互预览检查。

## 已保存的参考值（2026-10-16）

已运行 `--save-reference`，来源为 `out/electronics_ujbwfzn7/`。
下面是**加密 P2 参考场**，与上面的 P1 候选结果不同；节点极值不保证等于连续场的全局极值。

| 用例 | 参考自由度 | 参考最低节点温度 / ℃ | 参考最高节点温度 / ℃ |
| --- | ---: | ---: | ---: |
| 108 | 98415 | 50.517927 | 75.909950 |
| 109 | 23054 | 82.767192 | 84.108292 |
| 110 | 34606 | 84.129742 | 87.034945 |

完整温度值和校验摘要见 [参考值记录](results/electronics_reference_values.json)。
已用现有 `compare_fields.py` 成功读取三个 case 目录并比较实际候选场，例如：

```bash
venv/bin/python scripts/compare_fields.py case/case108 out/electronics_ujbwfzn7/case108/candidate/case108.gf
```

该脚本默认 17³ 采样、按参考温度**量程**归一化，三个 P1 候选的 Max 分别为
6.8051%、4.8091%、4.3051%；因此不能把前面的温升预算通过解释为
`repeat_case.py` 默认 2% 量程阈值通过，也不应为获得通过率事后提高阈值。
