"""应用大脑（主 Agent）长期认知记忆编排服务（继承自 `agent_core.hy_memory.HyMemoryService`）。"""

from __future__ import annotations

from collections.abc import Callable

from ...hy_memory.service import HyMemoryService
from ...tasks import TaskRepository
from .client import HyMemoryEngine


class BrainMemoryService(HyMemoryService):
    """主 Agent 长期认知记忆与工作经验归档服务（保持 `agent_id='brain'` 与单大脑 `service_state.json` 兼容路径）。"""

    def __init__(
        self,
        *,
        engine: HyMemoryEngine,
        owner_id: str,
        tree_id: str,
        workspace_id: str,
        repository_provider: Callable[[], TaskRepository] | None = None,
        owns_engine: bool = False,
    ) -> None:
        if not owner_id.strip():
            raise ValueError('owner_id 不能为空白')
        if not tree_id.strip():
            raise ValueError('tree_id 不能为空白')
        if not workspace_id.strip():
            raise ValueError('workspace_id 不能为空白')
        super().__init__(
            engine=engine,
            user_id=owner_id.strip(),
            workspace_id=workspace_id.strip(),
            agent_id='brain',
            tree_id=tree_id.strip(),
            repository_provider=repository_provider,
            work_archive_source='brain_work_archive',
            session_prefix='brain',
            state_path=engine.data_dir / 'service_state.json',
            extra_excluded_working_tools=('read_new_ops_messages', 'read_new_group_messages'),
            owns_engine=owns_engine,
        )


__all__ = ['BrainMemoryService']
