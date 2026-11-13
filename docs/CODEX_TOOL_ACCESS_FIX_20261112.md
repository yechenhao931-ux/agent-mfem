# Codex / ECNU 工具接入修正（2026-11-12）

本次只修正对照侧接入，不修改 Agent-MFEM、仿真验收阈值或历史实验结果。
最初接入修正为 wrapper 6 / `codex_mfem_mcp_v2`；底层工具包仍为 1.1.1。
随后用户明确要求「关闭自动审批，直接提高权限」，当前新运行已改为 wrapper 7 /
`codex_mfem_mcp_v3`。下文原受限验证作为历史证据保留；最新配置见末节。

## 已确认的原因

1. MCP 服务注册有效，Codex 0.152.1 也确实将10个工具schema发送到请求中。
2. Codex 使用 Responses `namespace` 工具格式。对同一ECNU服务的最小请求，
   平铺 `function` 返回200且产生正常工具调用；`namespace` 返回500。
   本地API夹具能正确处理namespace，因此不能将问题归为“工具没有注册”。
3. 旧Skill首先引导终端CLI，和MCP模式冲突；模型转向CLI后，进程登记需要的`ps`被限制。
4. ecnu profile启用了`auto_review`。自动审批请求使用的模型不在ECNU可用模型中，返回401；
   这和MCP工具格式兼容是两个问题，证据见下文。
   本次没有修改个人profile、关闭审批、放宽workspace-write或删除进程身份校验。

## 接入修正

- MCP使用独立Skill和明确的工具发现/调用说明；CLI保留独立入口，不作为被拒动作的自动后备。
- 本地loopback适配器把namespace转换成平铺函数，并在JSON/SSE返回中恢复原名称。
  模型、参数、call_id、函数实参和usage保持原值；401/500/重定向状态及错误正文原样透传，无重试。
- 适配器只绑定127.0.0.1，使用一次性本地Bearer。真实ECNU凭据保留在控制器内存，
  Codex子进程仅持有本地token；不把真实key写入命令、配置或日志。
- MCP基线关闭不相关的apps工具目录，保留MFEM及基础编程能力，避免无关工具占用上下文。
- 运行前只做配置解析与MCP目录检查，不调用模型或执行原生工具；不兼容的macOS终端工具模式提前失败。
- 明确工具拒绝、审批服务失败及进程登记失败后，停止依赖动作和后续批次、确认清理，不把它们计为物理错误。
  编译错误和数值失败仍保留为正常候选反馈。
- 代理额外记录`upstream_model_statuses`，仅汇总模型名和HTTP状态次数，区分主模型与审批模型失败；
  不保存请求正文、工具实参、凭据或审批内容，也不改写模型或错误结果。

主要实现位于兄弟目录`codex-deepseek/scripts/`：`ecnu_tool_codec.py`、
`ecnu_responses_proxy.py`、`codex_transport.py`和`tool_readiness.py`。

## 验证

- 完整本地测试118项通过，88.310秒；包括原有MFEM/Gmsh、进程清理、真实Codex本地协议、codec、
  代理回归、审批路由及模拟目录覆盖。新增的审批路由测试均固定返回401，0次受审批工具执行。
- 本地Codex夹具采用workspace-write / on-request / auto_review，验证真实请求目录、schema和MCP回显RPC。
  无ECNU请求；编译、环境检查等原生入口被夹具禁止。
- 真实ECNU文字回显在适配后通过：1次实际MCP回显，0次shell命令，0次原生调用，完整turn结束。
  记录目录`codex-deepseek/workspace/tool_access_checks/20261112T022837Z_35f721e3`。
- 成功回显发生在关闭无关apps之前，API记录129768 tokens；之后的目录收缩已做本地验证。
  不将本次回显成本或结果混入仿真对照实验。
- 未适配的失败回显、最小格式请求及适配联调记录均保留，没有覆盖历史case1结果。

## 用户授权后的原生验证

用户已明确授权一次新的、限定范围的原生验证：

```bash
cd /Users/ych/Desktop/GraduationProject/codex-deepseek
../agent-mfem/venv/bin/python scripts/probe_ecnu_mcp.py --run --native
```

它只允许MCP的`check_environment`、`compile_cpp`和`run_solver`，编译运行临时的
`tool_health.cpp`（仅打印`tool-health-ok`）。不执行case1、不运行热仿真、不修改提供的源码；
保持审批和权限设置。遇到任何拒绝立即停止，不换接口、不重试。
没有`--run`时不调用ECNU；默认`--run`仅测试文字回显，并在夹具中禁止全部原生操作。

目录就绪不等于原生验证通过，也不能证明远程审批401已恢复。完整case1对照尚未重跑。

本轮验证目录：`codex-deepseek/workspace/tool_access_checks/20261112T025736Z_20b6888f`。
模型已正确选择`mfem_tools.check_environment`，但该调用在进入MCP服务之前被自动审批拒绝。
错误原文包含`Automatic approval review failed`、HTTP401及「获取第三方元数据失败」。
该错误应分类为审批服务不可用，不能解释为审批模型已完成风险判断。

本轮原生进程记录0条，MCP服务实际执行0次，没有编译产物或热仿真。控制器约10.63秒停止，
进程清理与本地代理关闭均确认完成；没有重试或改换执行方式。
模型turn未完成，token用量未知。原始`report.json`保留，
`approval_diagnosis.json`补充正确分类，不覆盖原始事件。

## 自动审批401的进一步定位

2026-11-12的追加诊断得到以下证据：

1. 本地真实Codex客户端连接仅允许loopback的模拟API。主模型请求为`ecnu-max`，
   需要审批时向同一提供方请求`codex-auto-review`。所有审批响应固定为模拟401，
   拟议的测试工具未执行；未连接ECNU、未执行shell或仿真。
2. ECNU的`GET /models`返回200，包含`ecnu-max`，不包含`codex-auto-review`。
   另外分别向两个模型发送相同的纯文字可用性请求（无工具、无审批任务）：
   `ecnu-max`返回200，`codex-auto-review`返回401及「获取第三方元数据失败」。
   这不是重试被拒的环境检查，也不能把401解释为审批完成后的风险判断。
3. 本地模拟验证`model_catalog_json`中的逐模型字段`auto_review_model_override`
   能把审批请求送到另一个模拟模型名。仍然固定返回401，工具不执行。
   该字段的行为已在本机0.152.1验证；公开配置参考只说明可加载自定义模型目录，
   未承诺这个内部元数据字段的稳定性。不能据此声称ECNU模型具备同等审批能力。

证据目录：`codex-deepseek/workspace/tool_access_checks/`下的
`reviewer_model_availability_20261112.json`、`reviewer_catalog_override_20261112.json`。
对应本地测试：`tests/test_auto_review_route.py`；其中自定义目录为合成测试数据，
不复制个人模型目录、不改真实ECNU配置、不返回任何成功审批。

结论：本机当前组合的主模型可用，默认审批模型在ECNU入口不可用，足以解释原生工具执行前的401。
历史原生验证没有记录请求模型名，因此这是同版本客户端路由复现与独立可用性检查的联合定位，
不是补写历史请求日志。MFEM工具执行能力和完整case1对照仍待验证。

## 此前提出的配置选择（已被用户新指令替代）

- 保留现有审批模型：需要ECNU入口支持实际的`codex-auto-review`服务，不能在代理里伪造成功响应。
- 改用ECNU的`ecnu-max`作为独立审批模型：只能作为明确授权后的实验配置，
  在单轮运行目录中设置模型目录的`models[slug=ecnu-max].auto_review_model_override = "ecnu-max"`。
  保留`workspace-write`、`approval_policy="on-request"`和`approvals_reviewer="auto_review"`，
  不改个人profile；必须保留主模型原有元数据与提示，不把合成本地测试目录用于生产。
  它改变安全审查所用模型，需要单独说明，不能当作原官方审批模型等价替换。

本轮未应用第二种配置，也没有再次尝试被拒的原生动作。若选用第二种配置，先在本地验证
主模型提示和请求除审批路由外保持一致，再进行另行授权的一次原生健康检查；
只有检查通过后才讨论重跑完整case1。

## 用户要求关闭审批后的当前配置

用户先授权更换审批模型，随后明确改为关闭自动审批并提高权限。最终执行后一条指令，
未应用`auto_review_model_override`或自定义模型目录。

`/Users/ych/.codex/ecnu.config.toml`和新实验启动命令均设置：

```toml
approvals_reviewer = "user"
approval_policy = "never"
sandbox_mode = "danger-full-access"
```

`approvals_reviewer="user"`移除自动审批模型，`approval_policy="never"`关闭审批请求；
完整本地权限允许原生工具访问本机依赖。提供给本轮的MFEM MCP服务显式设置
`default_tools_approval_mode="approve"`。这不是修复ECNU的`codex-auto-review`服务，
而是用户选择不再使用该服务。

原ECNU配置备份为`/Users/ych/.codex/ecnu.config.toml.before_full_access_20261112T082114Z`，
其余模型、项目与hooks字段保持原值；根`config.toml`未修改。
新运行记录`execution_permissions`，对照manifest和批次也记录相同设置。
MCP组为`codex_mfem_mcp_v3`，CLI工具组为`codex_mfem_tools_v2`，无工具组为
`codex_plain_full_access`；封装版本均为7。旧结果、受限原生验证与审批错误保留，不回写为成功。

配置已被本机Codex解析接受；新case1目录的离线MCP检查列出10个工具，0次模型调用、0次工具执行。
该准备目录只检查接入，尚未运行完整case1仿真。

新配置下的真实原生健康检查目录：
`codex-deepseek/workspace/tool_access_checks/20261112T082405Z_801e22a0`。
`check_environment`、`compile_cpp`、`run_solver`各成功一次；提供的源码未修改，
临时程序正常输出`tool-health-ok`，未执行shell工具或任何热仿真。
4次上游请求均为`ecnu-max`且返回200，没有审批模型请求。
控制器22.959秒完成，进程清理与代理关闭确认成功，残留进程0；
Codex报告完整用量41377 tokens（input 41222 + output 155）。

权限变更后的完整本地回归118项通过，95.850秒，记录于
`agent-mfem/out/ecnu_full_access_tests_20261112.log`。
这证明本轮原生健康检查已打通，不能替代完整case1仿真的数值验收。

随后用户要求运行测试，已另做一次完整case1真实双组对照：Agent-MFEM共同验收PASS，
Codex的数值与输出验收PASS，但因900秒超时整体FAIL。该次178个上游HTTP请求均为200。
记录独立保存在[case1完整权限对照](CASE1_FULL_ACCESS_COMPARISON_20261112.md)，
不覆盖此前回显、原生健康检查或受限组结果。

官方机制说明：[Codex MCP](https://learn.chatgpt.com/docs/extend/mcp)、
[Auto-review](https://learn.chatgpt.com/docs/sandboxing/auto-review)、
[模型目录配置](https://learn.chatgpt.com/docs/config-file/config-reference#model_catalog_json)。
