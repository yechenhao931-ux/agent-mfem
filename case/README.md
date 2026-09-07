编译：
cd /Users/ych/Desktop/GraduationProject/agent-mfem/case/case8 && M=$(cd ../.. && venv/bin/python -c "from agent_mfem.runner import mfem_dir; print(mfem_dir())") && c++ -std=c++11 -O3 -DNDEBUG -I $M/build -I $M reference.cpp $M/build/libmfem.a -o reference


用例重复运行测试：
cd /Users/ych/Desktop/GraduationProject/agent-mfem && venv/bin/python scripts/repeat_case.py case/case1 -k 5 --tol 0.0834 --temperature 1.0

cd /Users/ych/Desktop/GraduationProject/agent-mfem && venv/bin/python scripts/repeat_case.py case/case8 -k 5 --tol 0.0834 --temperature 1.0

## case8：三维薄板上下贯穿长方体孔

薄板尺寸 `0.2 × 0.1 × 0.02 m`，移除 `[0.08,0.03,0]` 到
`[0.12,0.07,0.02] m` 的长方体，沿 z 方向上下贯穿，不保留顶部和底部封盖。
固体导热系数为 `50 W/(m·K)`，无体热源；左面 `100 ℃`，右面 `20 ℃`，
其余外表面和四个孔侧壁均绝热。孔内无材料、不求解空气传热。

- `case8/prompt.txt`：完整自然语言需求。
- `case8/cavity.geo`：手写带矩形孔口的上下表面及八个侧壁，用一个 Surface Loop 定义体积，
  独立于 DSL 的 OpenCASCADE 布尔差生成器。默认网格特征长度 `0.005 m`。
- `case8/reference.cpp`：独立 P2 参考求解器。先检查剩余体积 `0.000368 m³`、
  孔侧壁面积 `0.0032 m²`、顶/底实体表面面积各 `0.0184 m²`、边界位置/编号、
  孔内无单元且孔口无封盖，再检查收敛与热量平衡。
  通过后保存 `ref.gf`、`ref.mesh`、`ref.meta`。该温度场是数值参考解，不是解析解。
- 对应 DSL：`examples/steady_heat_box_through_hole_3d.json`，采用较粗的 P1 网格。

从仓库根目录一键生成参考解、加密参考解并验证 DSL 结果（不调用 LLM）：

```bash
venv/bin/python scripts/verify_case8.py
```

参考 `.gf/.mesh` 保存到 `case/case8/`，其他验证输出位于 `out/case8_through_hole/`。
脚本比较 P2 参考解与网格尺寸缩小到 `0.7` 倍的 P2 解，再用加密参考解比较 DSL 的 P1 解。
Max 工程回归预算分别为参考采样量程的 `1%` 和 `2%`，不代表已标定的 NL 实验判错阈值。
“漏挖孔洞”和“封闭空腔冒充贯穿孔”负例都必须被几何检查拒绝；仅调用 `compare_fields.py` 不能替代此检查，
因为通用温度比较只检查采样点：两侧实体内/外判定不一致时拒绝打分，但未采到的小孔
仍可能漏检；体积和边界检查提供更强的几何证据。

已有参考程序和网格时，可单独重新保存参考场：

```bash
cd case/case8
./reference
```

检查候选网格可执行 `./reference -m /绝对路径/候选.msh -check 1`，该模式不输出或覆盖温度场。

自然语言解析器通过 `add_box_void(name, min, max)` 填写 `domain.voids`，不能以低导热
材料代替移除体积。生成参考场后可运行上面的 `repeat_case.py case/case8` 命令；
几何采样不一致的运行会标为 FAIL，原因记录在 `summary.json` 的 `score_error`。
`domain.voids` 也纳入物理字段一致性统计，而不是自由选择的数值参数。
case8 现已改为上下贯穿孔，旧版 `z=0.005～0.015` 封闭空腔的参考场及历史重复运行
不是同一个算例，不得混用或沿用旧成功率。封闭空腔 DSL 仍保留在
`examples/steady_heat_box_void_3d.json`，但不能再用当前 case8 的参考场给它打分。
网格、可执行文件与 `.gf/.mesh/.meta` 均由现有 `.gitignore` 排除，保留在本地。
