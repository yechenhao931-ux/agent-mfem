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
