# Agent Core

可安装的 Python 任务型 Agent 库。提供持久任务树、原生工具循环、工作区、自动上下文压缩、混合记忆检索，以及普通返回与 SSE 事件流。

Python 3.11+。库不读取 `.env`，不依赖知识沉淀后端，调用方提供模型；持久树使用已初始化的 SQLite 或 MySQL 数据库。

发行名为 `agent-core`，Python 导入名为 `agent_core`。

```bash
pip install "agent-core @ git+https://github.com/caicai-6666/agent-core.git@main"
# 需要内置通用 PDF 查看工具（view_pdf）或 MySQL 适配时可按需安装可选依赖：
pip install "agent-core[pdf,mysql] @ git+https://github.com/caicai-6666/agent-core.git@main"
# 需要启用通用 hy-memory 长期记忆工具集时：
pip install "agent-core[hy-memory] @ git+https://github.com/caicai-6666/agent-core.git@main"
# 需要启用应用大脑（BrainRuntime）双轨记忆或跨平台通道时：
pip install "agent-core[brain] @ git+https://github.com/caicai-6666/agent-core.git@main"
# 也可单独拆选：agent-core[brain-memory] 或 agent-core[brain-ops]
```

本地源码也可使用 `pip install /path/to/agent-core`（含 PDF 渲染或应用大脑依赖时为 `pip install '/path/to/agent-core[pdf]'` 或 `pip install '/path/to/agent-core[brain]'`）。访问私有仓库时需要先配置 GitHub 认证；安装地址中不要填写凭据。

新接入可用 `AgentRuntime` 绑定模型与数据库，以 `create` 新建树、以 `restore` 恢复树或派生冻结分身。业务侧通过 `await agent.generate(...)` 提交任务，返回的句柄支持等待结果及订阅事件。[树实例接口和使用示例](description/capability/application/integration.md#树实例接口)

- [接入指南](description/capability/application/integration.md)：模型（vLLM 与通用 OpenAI-Compatible / 网关适配 `OpenAIChatClient` / `OpenAIEmbeddingClient` / `gateway_counter` / `local_token_counter` 及可选 Embedding）、业务角色、工具与普通/流式调用。
- [通用 hy-memory 长期记忆工具](description/capability/application/hy-memory.md)：与旧版全量内置记忆（`memory_scope='all'`）严格互斥、可与内置 `agent_only` 自身历史回溯（`search_self_history` / `view_self_history`）双轨共存的可选长期记忆工具集，支持通过 `HyMemoryEngine(..., embedding_provider=...)`（`CoreEmbeddingServiceAdapter`）与 `Models.embedding` 共享同一向量实例、`action_trace` 来源收窄（默认仅记录公开工具名与执行状态、可选 `ActionTracePublicField` 受控标量扩展）与策略分区/缓存签名隔离、`Task.non_indexable_tools` 持久隐私排除、`vllm` / `entrance` / `openai_compatible` 多协议配置、`same_series_timeline_enabled` 同系列时间线开关、`recall` 回忆进度提示、结构化召回渲染与工具描述语义对齐。
- [应用大脑子包接入](description/capability/application/brain.md)：可选并行子包，提供单飞常驻协调、收件箱守卫、双通道 Skill、`hy-memory` 双轨记忆与跨平台通道。
- [统一会话运行时](description/capability/application/integration.md#统一会话运行时)：持久会话、内存会话、冻结分身、默认信箱式排队与回答前检查（`InboxPolicy`）、优先级队列及可打断交互。
- [数据库适配契约](description/architecture/data/storage.md)：原子提交、任务树、记忆检索与故障恢复。
- [机制迁移清单](description/architecture/system/mechanisms.md)：现有机制如何保留以及业务边界。
- [可运行示例](examples/minimal.py)：无需模型服务器的确定性示例。

安装后运行 `python -m agent_core docs` 可定位随 wheel 分发的接入文档、开发规范和示例。

开发验证：

```bash
pip install -e '.[test]'
python -m pytest
python -m build
```

数据库和模型连接由宿主持有并关闭。生产接入前，请为自己的数据库运行适配契约测试，并核实模型的真实 token 计数和工具调用协议。当前库不会自动替换原后端的生产 Agent。
