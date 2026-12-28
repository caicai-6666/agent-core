"""`hy-memory` 隔离子进程安全冒烟工具。

设计目标：
- 使用独立子进程并从 OS 文件描述符层面屏蔽三方库 stdout/stderr 与日志输出；
- 在临时目录执行 `initialize -> add_chat -> search -> close`，完成后自动清理临时目录；
- 仅向调用方输出严格白名单 JSON 汇总（计数、耗时、状态与清理标记），绝不外泄网关域名或凭据。

CLI 示例（显式传入通行证文件，不设默认路径）：
    python -m agent_core.hy_memory.smoke --pass-file /path/to/pass --tmp-parent tests/tmp
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from ..config.openai_chat import load_entrance_pass_file
from .client import HyMemoryEngine, HyMemoryError
from .config import (
    HyMemoryConfig,
    HyMemoryLLMProtocol,
    HyMemoryMode,
    HyMemoryOutputTokenParameter,
)
from .redaction import (
    contains_hy_memory_sensitive_text,
    extract_hy_memory_sensitive_values,
    install_hy_memory_log_redaction,
    redact_hy_memory_text_for_config,
)

_DEFAULT_SMOKE_MESSAGE = '我偏好在每周五下午集中处理代码评审，并且只喝美式咖啡。'
_DEFAULT_SMOKE_QUERY = '用户喜欢什么时候做代码评审？喝什么咖啡？'
_SMOKE_LOGGER_NAMES: tuple[str, ...] = ('hy_memory', 'httpx', 'httpcore', 'openai')


class HyMemorySmokeResult(BaseModel):
    """安全冒烟白名单结果对象；不含任何网关地址、凭据或记忆正文。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    ok: bool
    add_ok: bool
    search_ok: bool
    search_total_count: int = Field(ge=0, strict=True)
    search_buckets: dict[str, int] = Field(default_factory=dict)
    add_elapsed_ms: int = Field(ge=0, strict=True)
    search_elapsed_ms: int = Field(ge=0, strict=True)
    total_elapsed_ms: int = Field(ge=0, strict=True)
    temp_dir_cleaned: bool
    error_stage: str | None = None
    error_type: str | None = None
    error_code: str | None = None


def count_hy_memory_search_results(search_res: Any) -> tuple[int, dict[str, int]]:
    """精确统计 `hy-memory` `search` 命中条数，避免将分桶字典键数误当作结果数。"""
    if not isinstance(search_res, dict):
        return 0, {}
    memories = search_res.get('memories')
    if isinstance(memories, list):
        return len(memories), {}
    if isinstance(memories, dict):
        buckets: dict[str, int] = {}
        total = 0
        for bucket_name, items in memories.items():
            if isinstance(items, list):
                count = len(items)
                buckets[str(bucket_name)] = count
                total += count
        return total, buckets
    return 0, {}


def _build_smoke_config(spec: dict[str, Any], storage_dir: Path) -> HyMemoryConfig:
    pass_file = spec.get('pass_file')
    if pass_file:
        base_url, api_key = load_entrance_pass_file(pass_file)
        llm_base_url = str(base_url)
        emb_base_url = str(base_url)
        llm_api_key = api_key
        emb_api_key = api_key
    else:
        llm_base_url = str(spec['llm_base_url'])
        emb_base_url = str(spec.get('embedding_base_url') or llm_base_url)
        llm_api_key = SecretStr(str(spec.get('llm_api_key') or ''))
        emb_api_key = SecretStr(str(spec.get('embedding_api_key') if spec.get('embedding_api_key') is not None else llm_api_key.get_secret_value()))

    timeout_s = int(spec.get('timeout_seconds', 60))
    return HyMemoryConfig(
        storage_dir=storage_dir,
        mode=spec.get('mode', 'pro'),
        working_enabled=False,
        llm_protocol=spec.get('llm_protocol', 'entrance'),
        llm_output_token_parameter=spec.get('llm_output_token_parameter'),
        llm_base_url=llm_base_url,
        llm_api_key=llm_api_key,
        llm_model=str(spec.get('llm_model', 'deepseek-flash')),
        llm_enable_thinking=bool(spec.get('llm_enable_thinking', False)),
        llm_timeout_seconds=timeout_s,
        llm_max_retries=int(spec.get('llm_max_retries', 1)),
        embedding_base_url=emb_base_url,
        embedding_api_key=emb_api_key,
        embedding_model=str(spec.get('embedding_model', 'qwen3-vl-embedding')),
        embedding_dims=int(spec.get('embedding_dims', 2560)),
        embedding_send_dimensions=bool(spec.get('embedding_send_dimensions', False)),
        embedding_timeout_seconds=timeout_s,
    )


async def _execute_smoke_in_silenced_process(spec: dict[str, Any]) -> HyMemorySmokeResult:
    tmp_parent_raw = spec.get('tmp_parent')
    if tmp_parent_raw:
        tmp_parent = Path(str(tmp_parent_raw)).resolve()
        tmp_parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix='hy_memory_smoke_', dir=tmp_parent))
    else:
        tmp_dir = Path(tempfile.mkdtemp(prefix='hy_memory_smoke_'))

    # 在配置载入与三方初始化前显式收口日志/数据目录至临时目录，禁止继承父进程 MEMORY_LOG_DIR。
    os.environ['MEMORY_DATA_DIR'] = str(tmp_dir)
    os.environ['MEMORY_LOG_DIR'] = str(tmp_dir / 'logs')

    t_start = time.perf_counter()
    stage = 'config'
    add_ok = False
    search_ok = False
    search_total_count = 0
    search_buckets: dict[str, int] = {}
    add_elapsed_ms = 0
    search_elapsed_ms = 0
    error_stage: str | None = None
    error_type: str | None = None
    error_code: str | None = None
    engine: HyMemoryEngine | None = None
    cfg: HyMemoryConfig | None = None

    try:
        cfg = _build_smoke_config(spec, tmp_dir)
        stage = 'initialize'
        engine = HyMemoryEngine(cfg)
        await engine.initialize()
        # 在初始化后立即挂载脱敏 Filter，覆盖三方库在子进程临时目录内创建的日志文件 handler。
        install_hy_memory_log_redaction(cfg, logger_names=_SMOKE_LOGGER_NAMES)

        stage = 'add_chat'
        t_add = time.perf_counter()
        add_res = await engine.add_chat(
            [{'role': 'user', 'content': str(spec.get('message', _DEFAULT_SMOKE_MESSAGE))}],
            user_id='hy_smoke_user',
            agent_id='hy_smoke_agent',
            session_id='hy_smoke_session',
        )
        add_elapsed_ms = int((time.perf_counter() - t_add) * 1000)
        add_ok = bool(add_res.get('success', True)) if isinstance(add_res, dict) else False

        stage = 'search'
        t_search = time.perf_counter()
        search_res = await engine.search(
            str(spec.get('query', _DEFAULT_SMOKE_QUERY)),
            scene='chat',
            user_ids=['hy_smoke_user'],
            agent_ids=['hy_smoke_agent'],
            limit=5,
            min_score=float(spec.get('min_score', 0.2)),
        )
        search_elapsed_ms = int((time.perf_counter() - t_search) * 1000)
        search_ok = bool(search_res.get('success', True)) if isinstance(search_res, dict) else False
        search_total_count, search_buckets = count_hy_memory_search_results(search_res)
    except HyMemoryError as exc:
        error_stage = stage
        error_type = type(exc).__name__
        error_code = exc.code
    except Exception as exc:
        error_stage = stage
        error_type = type(exc).__name__
    finally:
        if engine is not None:
            try:
                await engine.close()
            except Exception as exc:
                if error_stage is None:
                    error_stage = 'close'
                    error_type = type(exc).__name__
        hy_logger = logging.getLogger('hy_memory')
        for handler in list(hy_logger.handlers):
            if isinstance(handler, logging.FileHandler):
                hy_logger.removeHandler(handler)
                try:
                    handler.close()
                except Exception:
                    pass
        shutil.rmtree(tmp_dir, ignore_errors=True)

    temp_dir_cleaned = not tmp_dir.exists()
    total_elapsed_ms = int((time.perf_counter() - t_start) * 1000)
    ok = (
        error_stage is None
        and add_ok
        and search_ok
        and search_total_count >= 1
        and temp_dir_cleaned
    )
    result = HyMemorySmokeResult(
        ok=ok,
        add_ok=add_ok,
        search_ok=search_ok,
        search_total_count=search_total_count,
        search_buckets=search_buckets,
        add_elapsed_ms=add_elapsed_ms,
        search_elapsed_ms=search_elapsed_ms,
        total_elapsed_ms=total_elapsed_ms,
        temp_dir_cleaned=temp_dir_cleaned,
        error_stage=error_stage,
        error_type=error_type,
        error_code=error_code,
    )
    if cfg is not None:
        sanitized = redact_hy_memory_text_for_config(result.model_dump_json(), cfg)
        return HyMemorySmokeResult.model_validate_json(sanitized)
    return result


def _run_worker(spec: dict[str, Any]) -> int:
    # 复制原始 stdout 句柄用于回传白名单 JSON，随后从 OS fd 层屏蔽输出并仅在 worker 子进程禁用 logging，
    # 确保覆盖 initialize、初始化异常与 close 全生命周期，且不影响主进程日志策略。
    result_fd = os.dup(1)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    logging.disable(sys.maxsize)
    try:
        os.dup2(devnull_fd, 1)
        os.dup2(devnull_fd, 2)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            result = asyncio.run(_execute_smoke_in_silenced_process(spec))
        payload = (result.model_dump_json() + '\n').encode('utf-8')
        os.write(result_fd, payload)
        return 0 if result.ok else 1
    finally:
        os.close(devnull_fd)
        os.close(result_fd)


def run_hy_memory_smoke_isolated(
    *,
    pass_file: str | Path | None = None,
    llm_base_url: str | None = None,
    llm_api_key: SecretStr | str | None = None,
    embedding_base_url: str | None = None,
    embedding_api_key: SecretStr | str | None = None,
    llm_protocol: HyMemoryLLMProtocol = 'entrance',
    llm_output_token_parameter: HyMemoryOutputTokenParameter | None = None,
    llm_model: str = 'deepseek-flash',
    llm_enable_thinking: bool = False,
    embedding_model: str = 'qwen3-vl-embedding',
    embedding_dims: int = 2560,
    embedding_send_dimensions: bool = False,
    mode: HyMemoryMode = 'pro',
    timeout_seconds: int = 60,
    tmp_parent: str | Path | None = None,
    message: str = _DEFAULT_SMOKE_MESSAGE,
    query: str = _DEFAULT_SMOKE_QUERY,
    min_score: float = 0.2,
    llm_max_retries: int = 1,
) -> HyMemorySmokeResult:
    """在隔离子进程中运行最小量 `add_chat` + `search` 冒烟，严禁向外泄露域名或凭据。"""
    if pass_file is None and not llm_base_url:
        raise ValueError('必须显式提供 pass_file 或 llm_base_url')

    spec: dict[str, Any] = {
        'mode': mode,
        'llm_protocol': llm_protocol,
        'llm_output_token_parameter': llm_output_token_parameter,
        'llm_model': llm_model,
        'llm_enable_thinking': llm_enable_thinking,
        'embedding_model': embedding_model,
        'embedding_dims': embedding_dims,
        'embedding_send_dimensions': embedding_send_dimensions,
        'timeout_seconds': timeout_seconds,
        'tmp_parent': str(tmp_parent) if tmp_parent is not None else None,
        'message': message,
        'query': query,
        'min_score': min_score,
        'llm_max_retries': llm_max_retries,
    }
    if pass_file is not None:
        spec['pass_file'] = str(Path(pass_file))
    else:
        raw_llm_key = llm_api_key.get_secret_value() if isinstance(llm_api_key, SecretStr) else (llm_api_key or '')
        raw_emb_key = (
            embedding_api_key.get_secret_value()
            if isinstance(embedding_api_key, SecretStr)
            else (embedding_api_key if embedding_api_key is not None else raw_llm_key)
        )
        spec.update({
            'llm_base_url': llm_base_url,
            'llm_api_key': raw_llm_key,
            'embedding_base_url': embedding_base_url or llm_base_url,
            'embedding_api_key': raw_emb_key,
        })

    # 仅构造临时脱敏核查对象（不落盘），确保子进程返回字节中零敏感信息。
    check_cfg = _build_smoke_config(spec, Path('.'))
    secrets, hosts = extract_hy_memory_sensitive_values(check_cfg)

    env = os.environ.copy()
    env.pop('MEMORY_LOG_DIR', None)
    env.pop('MEMORY_DATA_DIR', None)
    env.setdefault('PYTHONNOUSERSITE', '1')
    proc = subprocess.run(
        [sys.executable, '-m', 'agent_core.hy_memory.smoke', '--stdin-config'],
        input=json.dumps(spec, ensure_ascii=False),
        capture_output=True,
        text=True,
        check=False,
        timeout=max(timeout_seconds * 3, 60),
        env=env,
    )
    if contains_hy_memory_sensitive_text(proc.stdout, secrets=secrets, hosts=hosts) or contains_hy_memory_sensitive_text(
        proc.stderr, secrets=secrets, hosts=hosts
    ):
        raise RuntimeError('隔离子进程输出检测到未脱敏敏感信息，已阻断返回')
    if proc.stderr.strip():
        raise RuntimeError('隔离子进程 stderr 非空，已阻断未过滤输出')
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        raise RuntimeError('隔离子进程未返回唯一的白名单 JSON 汇总行')
    return HyMemorySmokeResult.model_validate_json(lines[0])


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='hy-memory 隔离子进程安全冒烟工具（仅输出白名单 JSON 汇总）')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--pass-file', help='显式通行证文件路径（严格 0600 权限，不设默认路径）。')
    source.add_argument('--stdin-config', action='store_true', help='从标准输入读取 JSON 配置（用于受控子进程调用）。')
    parser.add_argument('--mode', default='pro', choices=('lite', 'pro', 'ultra'))
    parser.add_argument('--llm-protocol', default='entrance', choices=('vllm', 'entrance', 'openai_compatible'))
    parser.add_argument('--llm-model', default='deepseek-flash')
    parser.add_argument('--enable-thinking', action='store_true')
    parser.add_argument('--embedding-model', default='qwen3-vl-embedding')
    parser.add_argument('--embedding-dims', type=int, default=2560)
    parser.add_argument('--send-dimensions', action='store_true')
    parser.add_argument('--timeout', type=int, default=60)
    parser.add_argument('--tmp-parent', default=None, help='临时存储目录的父目录（测试/实验建议传入 tests/tmp）。')
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.stdin_config:
        raw = sys.stdin.read()
        spec = json.loads(raw)
        if not isinstance(spec, dict):
            raise ValueError('stdin 配置必须为 JSON 对象')
        return _run_worker(spec)

    spec = {
        'pass_file': args.pass_file,
        'mode': args.mode,
        'llm_protocol': args.llm_protocol,
        'llm_model': args.llm_model,
        'llm_enable_thinking': bool(args.enable_thinking),
        'embedding_model': args.embedding_model,
        'embedding_dims': args.embedding_dims,
        'embedding_send_dimensions': bool(args.send_dimensions),
        'timeout_seconds': args.timeout,
        'tmp_parent': args.tmp_parent,
    }
    return _run_worker(spec)


if __name__ == '__main__':
    raise SystemExit(main())


__all__ = [
    'HyMemorySmokeResult',
    'count_hy_memory_search_results',
    'main',
    'run_hy_memory_smoke_isolated',
]
