# 故意出错的样例（flow_demo 可复现用例）

这里放**故意注入错误**的 NL / DSL 样例，用 `demo/flow_demo.py` 跑完整闭环，
检验强流程 Agent 能否**检测 → 修复 → 重跑 → DONE**。每个样例对应一条检测规则。

完整闭环需要 `.env`（LLM 凭据，用于 PARSE / SANITY_REPAIR）+ 本机 MFEM（RUN）。
只想看**检测**是否触发时，用 `--sanity-only`（不需 LLM/MFEM）。

---

## L1 · R1 材料参数量程（单位错误）

**错在哪**：导热系数填成 `50000 W/(m·K)`，比任何固体高约 100×（典型区间 0.01–500），
是把 `50` 误填成 `50000` 的单位滑移。SANITY_CHECK 的 `material_out_of_range` 应报 `warning`。

**预期修正**：SANITY_REPAIR 让 LLM 据"偏离倍数/典型区间"把 `conductivity` 重标定回量程内
（实测 LLM 修为 `50.0`，即钢的真实量级），复检通过后 RUN 收敛 → DONE。

### DSL JSON 样例

文件：[`L1_material_unit_error.json`](L1_material_unit_error.json)（0.1m 见方钢板，`conductivity=50000`）

```bash
# 只看检测（不需 LLM/MFEM）
python demo/flow_demo.py --sanity-only demo/faulty/L1_material_unit_error.json
# 完整闭环：检测 → 修复 → 重跑 → DONE（需 .env + MFEM）
python demo/flow_demo.py --yes demo/faulty/L1_material_unit_error.json
```

### NL 样例

把同一个单位错写进自然语言（PARSE 会忠实产出 `k=50000`，随后被 SANITY 捕获）：

```bash
python demo/flow_demo.py --yes \
  "二维0.1米见方钢板，导热系数50000 W/(m·K)，左边100摄氏度，右边0摄氏度，上下两边绝热，求稳态温度分布"
```

### 预期闭环轨迹（完整闭环）

```
1. (NL 时) PARSE → DSL built
2. SANITY_CHECK → errors=0 warnings=1 suggestions=0   # material_out_of_range 被检出
3. SANITY_REPAIR #1 → [('physics.material.conductivity', 50.0)]   # LLM 重标定单位
4. SANITY_CONFIRM → True
5. SANITY_CHECK → ok                                  # 复检通过
6. RUN → phase=done converged=True
7. PHYS_CHECK → ok=True []
8. DONE ✅
```

判定"修正成功"：轨迹出现 `SANITY_REPAIR` 且随后 `SANITY_CHECK → ok`，最终 `DONE`；
`workspace/flow_out/healed.json` 里 `conductivity` 已在量程内。

---

## L1 · R2 时间步精度（Fourier 数）

**错在哪**：瞬态铜板把时间步长设成 `dt=50s`，比合理值大约 100×（本想 `0.5s`）。
网格 Fourier 数 `Fo = α·dt/h² = 362`（α=k/ρc 热扩散率），远超警告阈值 200——
后向欧拉虽**无条件稳定**（不会数值爆炸），但一步扩散跨越约 √Fo≈19 个网格，
瞬态过程被完全抹平（末态稳态解不受影响）。SANITY_CHECK 的 `time_step_underresolved` 应报 `warning`。

**预期修正**：R2 能反解出建议步长 `dt = Fo_target·h²/α ≈ 1.38s`（目标 Fo≈10），
SANITY_REPAIR 直接采纳该值（比 R1 更确定——R1 只标记不代填），复检通过后 RUN 收敛 → DONE。

### DSL JSON 样例

文件：[`L1_time_step_error.json`](L1_time_step_error.json)（0.1m 铜板瞬态，`dt=50`，左 500℃ / 右 20℃）

```bash
# 只看检测（不需 LLM/MFEM）
python demo/flow_demo.py --sanity-only demo/faulty/L1_time_step_error.json
# 完整闭环：检测 → 修复 → 重跑 → DONE（需 .env + MFEM）
python demo/flow_demo.py --yes demo/faulty/L1_time_step_error.json
```

### NL 样例

把同一个时间步错误写进自然语言（PARSE 会忠实产出 `dt=50`，随后被 SANITY 捕获）：

```bash
python demo/flow_demo.py --yes \
  "二维0.1米见方铜板，导热系数400 W/(m·K)，密度8960 kg/m³，比热容385 J/(kg·K)，左边固定500摄氏度，右边固定20摄氏度，上下两边绝热，初始温度20摄氏度，做瞬态热仿真，总时长100秒，时间步长50秒"
```

### 预期闭环轨迹（DSL 完整闭环）

```
1. SANITY_CHECK → errors=0 warnings=1 suggestions=0   # time_step_underresolved 被检出
2. SANITY_REPAIR #1 → [('numerics.time.dt', 1.3798400000000002)]   # 反解 Fo≈10 的建议步长
3. SANITY_CONFIRM → True
4. SANITY_CHECK → ok                                  # 复检通过
5. RUN → phase=done converged=True
6. PHYS_CHECK → ok=True []
7. DONE ✅
```

判定"修正成功"：轨迹出现 `SANITY_REPAIR` 且随后 `SANITY_CHECK → ok`，最终 `DONE`；
`workspace/flow_out/healed.json` 里 `dt` 已使 Fo≤25（LLM 采纳的具体值随网格而变——
NL 里若选了更细网格，dt 会更小，如 ≈0.84，同样收敛）。

---

## L1 · R3 移动热源步长（每步位移 vs σ）

**错在哪**：光斑半径 σ=0.005m 的高斯热源以 0.02 m/s 扫过钢板，时间步却设成 `dt=1s`——
每步位移 `0.02×1=0.02m ≈ 4σ`，远超警告阈值 3σ。移动热点一步跳过 4 个光斑宽，
沉积的热斑互不重叠，扫描轨迹会断成**一串珠子**（bead/alias），而非连续尾迹。
SANITY_CHECK 的 `moving_source_understepped` 应报 `warning`。

**预期修正**：R3 反解出建议步长 `dt = 0.5σ/speed = 0.5×0.005/0.02 = 0.125s`（每步 ~0.5σ），
SANITY_REPAIR 直接采纳，复检通过后 RUN 收敛 → DONE。修 `dt` 不修 σ（σ 是用户的物理光斑宽）。

### DSL JSON 样例

文件：[`L1_moving_source_step_error.json`](L1_moving_source_step_error.json)（0.1m 钢板，移动高斯源 v=0.02、σ=0.005、`dt=1`，网格 100×100 已够解析 σ，故只触发 R3）

```bash
# 只看检测（不需 LLM/MFEM）
python demo/flow_demo.py --sanity-only demo/faulty/L1_moving_source_step_error.json
# 完整闭环：检测 → 修复 → 重跑 → DONE（需 .env + MFEM）
python demo/flow_demo.py --yes demo/faulty/L1_moving_source_step_error.json
```

### NL 样例

把同一个移动步长错误写进自然语言（PARSE 产出移动高斯源 + `dt=1`，随后被 SANITY 捕获）：

```bash
python demo/flow_demo.py --yes \
  "二维0.1米见方钢板，导热系数50 W/(m·K)，密度7850 kg/m³，比热490 J/(kg·K)，一个高斯热源（光斑半径0.005米，峰值1e8 W/m³）从坐标(0.01,0.05)以0.02米每秒沿x正方向移动，初始温度20摄氏度，做瞬态热仿真，总时长4秒，时间步长1秒"
```

### 预期闭环轨迹（DSL 完整闭环）

```
1. SANITY_CHECK → errors=0 warnings=1 suggestions=0   # moving_source_understepped 被检出
2. SANITY_REPAIR #1 → [('numerics.time.dt', 0.125)]   # 反解 0.5σ/步 的建议步长
3. SANITY_CONFIRM → True
4. SANITY_CHECK → ok                                  # 复检通过
5. RUN → phase=done converged=True
6. PHYS_CHECK → ok=True []
7. DONE ✅
```

判定"修正成功"：轨迹出现 `SANITY_REPAIR` 且随后 `SANITY_CHECK → ok`，最终 `DONE`。
注：NL 版里 LLM 常默认较粗网格（32×32），会**额外**触发已有的高斯空间分辨率检查
（`gaussian_underresolved`），于是一次修复同时把 `resolution` 和 `dt` 都补上——空间与时间分辨率一起解决。
