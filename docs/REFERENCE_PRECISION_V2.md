# 温度场参考解 v2

v2 覆盖 case1–9 和 case100–119，共 29 个用例。27 个用例更新了参考场，case103 和 case112 的原解析场在抽样处已达到浮点精度，继续沿用同一套文件。所有参考场仅用于本地评估。记录包括新旧文件哈希、自由度、物理终止时间、公共采样点上的温差以及已有的解析验证数据。[逐例验证清单](../benchmark/references/v2.json)

## 构建参数

在项目根目录使用 MFEM 4.8 编译各自的参考源码。Gmsh 输入使用 `msh22`。在独立目录执行编译后的程序，把同次生成的 `ref.mesh`、`ref.gf` 和瞬态 `ref.meta` 一起带入对应 case。Gmsh 版本和浮点运算顺序可能影响输出字节。复现实验时以清单中的 SHA-256 确认参考版本。

| 用例 | v2 构建方法 |
| --- | --- |
| 1、4、5 | 各自 GEO 的默认网格，运行 `reference.cpp`。依次使用 P2、P1、P1。在独立离散求解的自检通过后，将解析多项式投影到对应空间。case5 保留材料界面贴体网格。 |
| 2 | 对 `block.geo` 做三维划分，`-setnumber lc 0.0013`，运行 `reference.cpp -m block.msh -o ref -o2 2` 的已编译程序。 |
| 3 | 编译运行 `reference_analytic.cpp`，将 300 s 的傅里叶级数投影到 400×4 的 Q4 网格。原 `reference.cpp` 仍用于独立时间步验证。 |
| 6 | `moving_gaussian.geo` 使用 `-clscale 0.7`，P2，`-dt 0.0025`。 |
| 7、107 | 编译运行 case107 的 `reference.cpp`，参数 `-n 80 -dt 0.00125`。case107 使用旋转后的 `ref.mesh`。case7 使用同次输出的 `reference_local.mesh` 作为 `ref.mesh`，温度系数与时间元数据共享。 |
| 8 | `scripts/verify_case8.py` 输出 `refined_reference/`，Gmsh `-clscale 0.7`，P2。 |
| 9、100、102 | `scripts/verify_case9.py` 输出 `space_time_refined/`，Gmsh `-clscale 0.7`，P2，`dt=0.25 s`。三例使用同一物理参考场。需要时序时，对同一网格追加 `-vis 1`。 |
| 101 | `scripts/verify_case101.py` 输出 `space_time_refined/`，Gmsh `-clscale 0.7`，P2，`dt=0.0125 s`。需要时序时，对同一网格追加 `-vis 1`。 |
| 103、104 | `scripts/verify_case103_104.py`，依次取 `reference/` 的分段解析场和 `reference_refined/` 的傅里叶解析场。case104 用 Q4、64×32 网格。 |
| 105、106 | `scripts/verify_case105_107.py`。case105 使用 `reference_refined/` 中贴合材料分区的 `-n 8` Q2 网格。case106 使用 `reference_translated/`，将 case9 的网格平移，保持 GF 自由度顺序及终止时间。 |
| 108–111 | `scripts/verify_electronics_cases.py --save-reference`。case108 的网格分辨率为 36×36×8，case109 和 case110 的 Gmsh 特征长度分别为 1.25 mm 和 0.9 mm，均为 P2。case111 与 case110 共享物理解。 |
| 112 | 运行原 `reference.cpp`，将线性解析解投影到 32×12×4 的 Q1 网格。 |
| 113–116 | 各用例运行对应的 `scripts/verify_caseNNN.py`。case113 为 144×240 Q2，case114 为 240×240 Q2，case115 为独立 SciPy 组装的 3200×24 Q1，case116 为 800×2 Q4 傅里叶解析场。 |
| 117–119 | 运行 `scripts/prepare_references.py --case 117 --case 118 --case 119`，安装各自独立解析解的细网格导出，并生成带哈希的 `reference.json`。 |

运行 `scripts/repeat_case.py` 后，`experiment.json` 记录实际使用的参考文件 SHA-256。比较两个实验批次时，先核对参考场版本。当前工作区的 v1 文件备份在 `workspace/reference_versions/`，目录名使用 v1 的 case110 GF 哈希。v1 归档结果继续使用当时的评分。

## 校验结果

解析用例的误差取逐点温差最大值。数值参考场只报告在共同坐标采样得到的版本差异，连续域真误差需要独立验证。case2 的自由度由 1,837,841 增至 2,827,394，几何及热平衡自检通过。case105 依次比较 `n=4/6/8` 三档，公共点最大差值从约 0.0621 K 降至 0.0202 K。case106 和 case107 的坐标映射分别与新版母算例核对。

case111 对同一组三个候选用两个参考版本独立复评。v1 的最大温差从小到大为 P3、P4、加密，v2 为加密、P4、P3。v2 下 P4 和加密的最大温差为 0.00751 K 与 0.00620 K，而 v1 到 v2 的参考场最大差为 0.01895 K。这组动作的精度排序对参考分辨率敏感。

```bash
venv/bin/python scripts/replay_case111_decision.py --reference-version v1
venv/bin/python scripts/replay_case111_decision.py --reference-version v2
```
