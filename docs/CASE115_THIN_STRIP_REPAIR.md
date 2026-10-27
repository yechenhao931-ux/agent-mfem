# case115：稳态薄导热带的网格分配与多轮修复对照

本例为二维稳态问题，暂不扩展为瞬态。它是经过筛选的自建开发样本，
没有注入运行异常，也没有把初次迭代上限压到个位数；但初始网格经过困难样本筛选，
不能称为未经筛选的真实用户任务或公开标准基准复现。

## 物理模型

矩形 `[0,0.1] × [0,0.00001] m`，即100 mm长、10 μm厚，导热系数200 W/(m·K)，无体热源。
左端100°C，右端20°C，下表面绝热，上表面以h=10 W/(m²·K)向20°C环境散热。
全程保留完整二维实体，不用一维鳍片模型替代。

初始Cartesian四边形400×8、P1、CG/Jacobi、tol=1e-8、max_iter=1000。
允许调整网格数量和求解器设置，但禁止改变物理、有限元阶数或放宽容差。
自然语言只给起始条件和修改权限，不提供最终400×1网格或参考场答案。

选题依据：[COMSOL线性稳态求解指导](https://www.comsol.de/support/learning-center/article/guidance-for-solving-linear-stationary-models-151542)
讨论细长几何、网格、数值条件性和求解器选择；
[有限元网格与条件性研究](https://arxiv.org/abs/1201.3651)讨论网格及Jacobi缩放的影响。
这些资料支持问题背景，不能证明本例必然产生某条修复轨迹；具体结果由本项目实测得到。

## 文件与参考解

- `case/case115/prompt.txt`：给Agent的需求。
- `examples/steady_heat_thin_strip_2d.json`：固定初始DSL，供隔离数值实验使用。
- `scripts/verify_case115.py`：独立参考求解、四配置实测和验收，不调用LLM。
- `case/case115/export_reference.cpp`：只负责把独立求解的节点温度转成MFEM文件，**不是PDE求解器**。
- `case/case115/ref.mesh/ref.gf`：验证后的成对数值参考，随用例保存。

参考求解位于Python脚本的`solve_reference`。它用SciPy独立组装二维Q1矩阵：

`A = k(My ⊗ Kx + Ky ⊗ Mx) + h(Etop ⊗ Mx)`。

温度减去环境20°C后，Robin载荷为零，左/右Dirichlet值为80/0。
精确消去约束自由度，采用稀疏直接求解。该参考不调用Agent渲染器或MFEM线性求解器。
使用800×8与1600×16两级网格：独立参考残差须<=1e-10，6561个采样点的
两级最大温差须<=0.01 K；导出mesh/GF后的采样温差须<=1e-8 K。
仅所有检查通过才把细参考复制到case目录。GF不能脱离配套mesh使用。

## 一键复现实验

```bash
cd /Users/ych/Desktop/GraduationProject/agent-mfem
venv/bin/python scripts/verify_case115.py
```

需要已有MFEM 4.8构建和Python环境中的NumPy/SciPy，不需要Gmsh或API配置。
新环境可用 `venv/bin/python -m pip install -e '.[verification]'` 安装可选验证依赖。
脚本创建新`out/case115_*/`，包含独立参考NPZ、导出后的mesh/GF、参考/候选ASCII PVD、
各轮CPP、DSL、运行诊断、SANITY警告、`attempts.json`和`verification.json`。
可执行文件名为`solve`，与ParaView目录`case115/`分开。

四配置是固定离线对照，并非“每次失败后LLM自主选择补丁”。
初始网格的SANITY检查会产生警告；脚本记录该警告，但直接调用runner以隔离数值行为，
不会把这个过程冒充默认Flow行为。没有强制修改求解器返回值或制造异常。

## 固定验收与实测

候选同时要求：程序完成、求解器内部收敛、温度有限且满足基本物理范围、
独立重算`||Ax-b||₂/||b||₂ <= 1e-8`，以及对细参考的采样最大误差<=0.4 K。
0.4 K相当于固定边界温差80 K的0.5%，是工程采样门槛，不是严格误差上界。
独立残差对应消去Dirichlet后的MFEM系统；参考的残差单独针对自由自由度系统。
不同网格的矩阵范数不同，因此网格修改后必须另验温度场，不能只比残差大小。

| 配置 | 实际迭代 | 独立相对残差 | 对细参考最大误差K | 验收 |
|---|---:|---:|---:|---|
| 400×8，CG上限1000 | 1000 | 2.88494e-5 | 68.5062 | 失败 |
| 400×8，CG上限5000 | 5000 | 3.23586e-6 | 14.7693 | 失败 |
| 400×8，GMRES上限5000 | 5000 | 6.36651e-7 | 70.9711 | 失败 |
| 400×1，CG上限5000 | 2487 | 1.49682e-11 | 0.00286042 | 通过 |

所有行保持Jacobi、tol=1e-8、P1与相同物理。400×8与400×1的CG上限5000对照
隔离了网格变化的作用。厚度方向8层改1层后，自由度3609→802，单元长宽比200→25，
仍不是各向同性网格。它在本模型中有效，不能推广为“越粗越好”。
GMRES失败场的残差较小但温度误差更大，也说明不应只凭相对残差的改善判断解的准确性。
不能将这类有限数值、不收敛的结果描述成NaN、负体积或矩阵确定亏秩。

## 当前Agent接入边界

默认Flow的前置SANITY会发现`mesh_anisotropy_high`并尝试调整网格，
不一定先经历上述三次运行失败。现有D级规则倾向增加粗方向分辨率，
而此例演示的是减少不必要的厚度分层。

普通`not_converged`修复白名单仍只允许求解器参数。
可选`result_review`现在允许内置quad/hex网格数量调整，但必须额外通过双网格验证。
原`verify_case115.py`仍是固定离线对照；新增独立入口：

```bash
venv/bin/python scripts/run_case115_mesh_review.py        # 固定决策、真实MFEM、零API
venv/bin/python scripts/run_case115_mesh_review.py --llm  # 模型自行选择补丁
```

新入口从固定初始DSL开始，记录SANITY硬错误但不执行前置SANITY修复。
LLM不可见参考场和固定动作序列。完整自然语言流程则仍执行前置SANITY：

```bash
venv/bin/python scripts/repeat_case.py case/case115 \
  -k 5 --tol 0.005 --probe 81 --temperature 1.0 --accuracy-mode report \
  --llm-result-review --review-allow-mesh --review-max-repairs 4 \
  --review-max-iterations 5000 --review-spatial-delta 0.1
```

该命令不保证模型恢复成功或经过固定轮数。`repeat_case --tol`使用采样参考量程，
与离线脚本固定80 K归一化不同；双网格差异限值则独立以K定义。
每次验证把各方向单元数翻倍，保持原求解器、容差及迭代预算，不允许未收敛的验证场参与比较。
新实测中400×1本身收敛，但800×2验证求解未收敛，因此不能接受；
200×1与400×2均通过，采样最大温差0.0014305 K，对隐藏细参考最大误差0.0085619 K。
这属于采样网格一致性与离线参考验证，不是数学误差上界，详见 [网格修复说明](MESH_REVIEW.md)。

## 本地验证记录

2026-10-27完整报告保存在`out/case115_za6l6tsi/verification.json`，所有八项检查通过，零API调用。
两级参考最大变化为0.000452948 K；具体结果见随附
[验证记录](results/case115_offline_verification.json)。
