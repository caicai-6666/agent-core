# 通用 hy-memory 长期记忆工具

`agent_core.hy_memory` 将 `hy-memory` 双轨长期记忆能力封装为可复用工具集合与服务层，面向 `Agent`、`AgentRuntime`、`BrainRuntime` 及普通个人助理/子智能体按需注入。

与内置任务树向量记忆（`search_memory`、`view_memory_query`）定位不同：两者均为可选工具集合，但在同一实例上**严格互斥**；详细接入入口见 [Python 接入指南](integration.md) 与 [应用大脑子包接入指南](brain.md)。

---

## 定位与安装

- **按需导入**：顶层包 `agent_core.__init__` 不主动导入 `agent_core.hy_memory` 或 `hy-memory` 三方库；未启用时不要求安装可选依赖。
- **独立 extra**：安装 `agent-core[hy-memory]` 即可独立使用（`agent-core[brain-memory]` 与 `agent-core[brain]` 继续保留兼容，包含同一依赖）。
- **零内置向量开销**：使用 `hy-memory` 工具集时，`AgentRuntime`（未选入 `search_memory`/`view_memory_query`）或 `Agent(memory_tools=False)` 不会触发任何内置 `Memory.index_task`、`embed(...)` 请求或内置 `memory` 表写入，`Models.embedding` 可直接传 `None`。

---

## 与内置记忆的互斥策略

同一 `Agent`、`AgentRuntime.create`/`restore` 或 `agent.sessions.*` 实例只允许三选一：

| 方案 | `Agent` 配置方式 | `AgentRuntime` 配置方式 |
| --- | --- | --- |
| 内置任务树向量记忆（`agent_core.memory`） | `memory_tools=True`（默认） | `tools=[..., 'search_memory', 'view_memory_query']` |
| 通用 `hy-memory` 工具集（`agent_core.hy_memory`） | `memory_tools=False, tools=build_hy_memory_tools(...)` | `tools=[..., *build_hy_memory_tools(...)]` |
| 无记忆（仅对话上下文） | `memory_tools=False` | 两者均不传入 |

当任一实例化路径同时检测到 `hy-memory` 工具与内置记忆开关（`memory_tools=True`、`auto_index_memory=True` 或工具列表包含 `search_memory`/`view_memory_query`）时，将在初始化与运行装配阶段立即抛出 `ValueError`，防止两套记忆重复注入上下文。

---

## 多作用域共享引擎与权限预设

### 1. 单引擎多租户派生

多用户场景只需在进程内创建一个 `HyMemoryEngine`，按 `(user_id, workspace_id, agent_id)` 派生互不干扰的 `HyMemoryService` 作用域实例：

- 所有派生服务共享同一个 `HyMemoryEngine`（`owns_engine=False`），避免重复打开向量库/图库句柄；
- 每个作用域将已归档轮次游标与后台 `evolve` 计数独立持久化到 `engine.data_dir / 'service_states' / '<scope_hash>.json'`（`BrainMemoryService` 兼容使用 `engine.data_dir / 'service_state.json'`）；
- `list_work_history` / `archive_working_memory` 会优先读取显式 `bind_repository_provider(...)`，未绑定时自动在工具执行期内通过 `current_tool_runtime().journal.repository` 获取当前任务仓库。

### 2. 三档工具预设（`build_hy_memory_tools`）

| `preset` | 包含工具 | 适用场景 |
| --- | --- | --- |
| `'full'`（默认，8 个） | 全部认知读写 + `list_work_history`、`archive_working_memory` | 常驻助理、支持工作轨迹归纳的 Agent |
| `'cognition'`（6 个） | `read_memory_overview`、`recall_memory`、`list_memories`、`save_memory`、`update_memory`、`delete_memory` | 只需事实/偏好记忆的对话助理（无 `TaskRepository` 工作史依赖） |
| `'readonly'`（3 个） | `read_memory_overview`、`recall_memory`、`list_memories` | 只读召回共享记忆的咨询分身或子 Agent |

也支持通过 `include_tools`、`exclude_tools` 进一步按工具名裁剪，并通过 `MemoryToolProfile` 自定义 `save_memory` 的枚举分类（通用默认为 `preference` / `fact` / `decision` / `insight` / `other`）与工具描述。

---

## 最小装配与轮次收尾约定

```python
from agent_core import AgentRuntime, Models
from agent_core.hy_memory import HyMemoryConfig, HyMemoryEngine, build_hy_memory_tools

engine = HyMemoryEngine(
    HyMemoryConfig(
        storage_dir='./data/hy_memory',
        llm_base_url='http://127.0.0.1:8000',
        llm_model='qwen',
        embedding_base_url='http://127.0.0.1:8001',
        embedding_model='bge',
        embedding_dims=1024,
    )
)

user_memory = engine.scope(user_id='alice', workspace_id='assistant', agent_id='assistant')
runtime = AgentRuntime(models=Models(daily=chat, count_tokens=counter, embedding=None), database=db)

agent = await runtime.create(
    tree_id='alice-main',
    role='你是个人助理。',
    tools=build_hy_memory_tools(user_memory, preset='cognition'),
)
```

若启用 `'full'` 预设并希望在对话中登记 `include_current_turn=True`（在本轮结束落盘后自动连同本轮工具轨迹一并归档）：

1. 在 `build_hy_memory_tools(user_memory, preset='full', allow_current_turn_archive=True)` 中显式开启；
2. 宿主在每轮任务结束后调用 `await user_memory.on_turn_complete(run_evolve=True)` 完成待归档队列冲刷与按需后台 `evolve`。默认 `allow_current_turn_archive=False` 不暴露该参数，防止未接入后置回调时静默丢失归档请求。

`agent_core.brain.memory` 基于本模块构建，在其上叠加 Brain 专属分类枚举（`BRAIN_MEMORY_PROFILE`）、`agent_id='brain'`、`service_state.json` 路径及 `BrainRuntime` 自动调度生命周期。

---

## LLM 协议形态与向量维度配置

`HyMemoryConfig` 支持通过 `llm_protocol: HyMemoryLLMProtocol`（从 `agent_core.hy_memory` 导出）适配不同推理网关，并默认保持 `'vllm'` 向后兼容：

| `llm_protocol` | 默认 `output_token_parameter` | `extra_body` 行为 | 说明 |
| --- | --- | --- | --- |
| `'vllm'`（默认） | `'max_tokens'` | 携带 `chat_template_kwargs`（`enable_thinking`、可选 `reasoning_effort`）；开启 thinking 时附加 `llm_agent_max_tokens` 覆盖 | 与既有本地 vLLM 部署 100% 一致 |
| `'entrance'` | `'max_completion_tokens'` | 仅携带 `enable_thinking`；开启 thinking 时仅允许附加 `extra_body['max_completion_tokens']` | 严格适配公司 Entrance 网关白名单；严禁发送 `chat_template_kwargs`、`reasoning_effort` 或 `max_tokens`（显式传入 `llm_output_token_parameter='max_tokens'` 将在校验期抛出 `ValueError`） |
| `'openai_compatible'` | `'max_completion_tokens'`（可显式覆写） | `None`（不发送任何私有扩展字段） | 适用于标准 OpenAI 或其他非 vLLM 兼容接口 |

- **向量维度发送开关**：`embedding_send_dimensions=False`（默认）时，`embedder.embedding_dims` 置为 `0`（不向 `/v1/embeddings` 发送 `dimensions`），同时 `vector_store.embedding_dims` 保持为真实维度（如 `qwen3-vl-embedding` 原生 `2560`）；仅在明确启用 MRL 降维时设为 `True`。
- **校验脱敏**：`HyMemoryConfig` 开启 `hide_input_in_errors=True`，校验失败的 `str`/`repr(ValidationError)` 不回显明文凭据或服务地址。

```python
from agent_core import load_entrance_pass_file
from agent_core.hy_memory import HyMemoryConfig, HyMemoryEngine

base_url, api_key = load_entrance_pass_file(pass_file_path)
engine = HyMemoryEngine(
    HyMemoryConfig(
        storage_dir='./data/hy_memory',
        llm_protocol='entrance',
        llm_base_url=base_url,
        llm_api_key=api_key,
        llm_model='deepseek-flash',
        llm_enable_thinking=False,
        embedding_base_url=base_url,
        embedding_api_key=api_key,
        embedding_model='qwen3-vl-embedding',
        embedding_dims=2560,
        embedding_send_dimensions=False,
    )
)
```
