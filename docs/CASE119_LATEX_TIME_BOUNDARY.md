# case119：LaTeX 时变定温边界与 NAFEMS T3

将此前时变边界示例正式整理为可供`repeat_case.py`使用的用例。
物理参数、激励和官方测点来自[Abaqus官方的NAFEMS T3说明](https://docs.software.vt.edu/abaqusv2025/English/SIMACAEBMKRefMap/simabmk-c-t3.htm)，
棒长也可核对其[原始输入文件](https://docs.software.vt.edu/abaqusv2025/English/SIMAINPRefResources/nt3xx12c.inp)。
采用100×10×10 mm三维实体、k=35、ρ=7200、cp=440.5，初温和左端均为0℃，
右端温度为

\[
T_R(t)=100\sin\left(\frac{\pi t}{40}\right),\qquad 0\le t\le32\ \mathrm{s}.
\]

侧面绝热，无体热源。官方32 s、x=0.08 m的目标温度为36.60℃。
连续解只沿x变化；这是用三维实体实现的一维传热基准，不能宣传为三维复杂温差问题。
本例与`examples/transient_heat_time_boundary_3d.*`属于同一物理问题，不能当成两个独立数据样本。

## 输入和评测隔离

`case/case119/prompt.txt`是唯一发送给模型的需求，公式、单位均为LaTeX。
不包含参考答案、DSL、参考程序或表达式代码；模型需自行转换分式、隐式乘法、单位和面名。
NL固定后向欧拉dt=0.1 s、终时32 s、保存间隔1 s；初始网格、阶次和求解器由Agent选择，
允许加密和升阶。固定时间步使本次实验主要考查公式解析，不把自动时间步选择混入结论。
离线对照另使用既有固定DSL的40×2×2、P2配置，不向NL实验的模型提供该DSL。

`scripts/verify_case119.py --dsl ...`独立核对物理字段、边界类型、公式65个时刻的值、
固定时间配置与保存间隔；不锁定候选网格、阶次或求解器。
公式检查是有限采样，不是任意表达式等价性的符号证明。
测试包含“用最终温度常数替换公式”、错误周期、尺寸、侧面边界、时间步和保存间隔等人工负例，
这些负例不算真实模型错误。

## 参考解

`reference.cpp`不调用Agent渲染器，也不离散求解热方程。它计算复数谐波解并叠加初值修正模态：

\[
T(x,t)=\operatorname{Im}\!\left[
100\frac{\sinh(\lambda x)}{\sinh(\lambda L)}e^{i\omega t}
\right]+\sum_{n=1}^{256}c_n e^{-\alpha(n\pi/L)^2t}\sin(n\pi x/L),
\]

其中\(\lambda^2=i\omega/\alpha\)、\(\omega=\pi/40\)、\(\alpha=k/(\rho c_p)\)，
模态系数用于抵消谐波解在t=0的虚部。
Python oracle采用实数边界lift和正弦级数，是另一种解析表达；两者相互核对。
参考导出为160×1×1网格上的P2场，再用320×1×1检查插值加密。

最终32 s的`ref.gf/ref.mesh/ref.meta`和`reference.json`一起保存。
manifest记录来源、误差、文件哈希、源码哈希与重建命令。参考序列还提供1、8、20、32 s帧，
放在离线验证输出目录；GF只是最终快照。

## 运行

```bash
# 重建参考场，或只读检查现有参考场：
venv/bin/python scripts/prepare_references.py --case 119
venv/bin/python scripts/prepare_references.py --case 119 --check-only

# 不调用模型：参考加密、时间步研究、GF比较和输出检查
venv/bin/python scripts/verify_case119.py

# 真实自然语言重复实验：
venv/bin/python scripts/repeat_case.py case/case119 -k 5 \
  --tol 0.02 --temperature 1.0 --accuracy-mode report --probe 17

# 对某轮的物理语义单独验收：
venv/bin/python scripts/verify_case119.py --dsl /绝对路径/run01/healed.json

# 对同一轮追加密采样场验收（只读，不重跑模型或求解器）：
venv/bin/python scripts/verify_case119.py --run /绝对路径/run01
```

`--tol 0.02`表示最终温度场采样Max误差不超过参考采样量程的2%，是项目工程阈值，
不是官方NAFEMS的通用判错标准。语义正确、参考误差通过、流程完成和ZZ达标应分别统计。
report模式只记录空间ZZ；不执行精度修复，不评估时间误差，也不启用稳态专用的LLM结果审阅。

离线结果见[case119_offline_verification.json](results/case119_offline_verification.json)。

## 真实Agent测试结果

temperature=1.0，独立运行5次，每次只发送`prompt.txt`，未附参考答案或DSL。
五次均完成求解、通过全部10项声明语义检查，生成GF/mesh和0～32 s的PVD序列。
使用774个沿轴线密采样点复核，结果如下：

| 次数 | 网格 | 阶次 | 17³采样Max/量程 | 密采样Max/量程 | 密采样2%验收 |
| --- | --- | --- | --- | --- | --- |
| 1 | 100×10×10 | 1 | 0.1289% | 0.1456% | PASS |
| 2 | 40×4×4 | 1 | 0.2930% | 0.6334% | PASS |
| 3 | 20×2×2 | 1 | 1.9764% | 2.1041% | FAIL |
| 4 | 40×4×4 | 1 | 0.2930% | 0.6334% | PASS |
| 5 | 40×4×4 | 1 | 0.2930% | 0.6334% | PASS |

因此17³采样下5/5满足阈值，密采样下为4/5。第3次较粗网格的边界附近误差被稀疏采样低估，
不能只按原表宣称5/5最终场验收通过；原始实验结果保留不变，追加密采样检查单独保存。
五轮最坏空间ZZ为23.18%～49.58%，均未达到2%；report模式未修复，不能称为自愈成功。
NL解析与求解共用API报告94168 tokens（11次调用，usage完整）。
报告：[case119_real_agent_repeats.json](results/case119_real_agent_repeats.json)。
原始目录：`workspace/repeat_case119/20261029_235741_8cc48a4b/`。
