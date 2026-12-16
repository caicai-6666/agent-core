"""应用大脑（主 Agent）与授权子 Agent 的双目录 Skill 包存储及硬进化工具注册中心。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass
import inspect
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, ValidationError

from ...core.tool.registry import check_descriptions
from ...core.tool.result import ToolExecution
from ..config import BrainSkillsConfig

SkillKind = Literal['soft', 'hard']

SKILL_ENTRY_FILENAME = 'SKILL.md'
ALLOWED_SKILL_TEXT_EXTENSIONS: frozenset[str] = frozenset({
    '.md',
    '.txt',
    '.json',
    '.yaml',
    '.yml',
})
SKILL_NAME_PATTERN = re.compile(r'^[a-z0-9][a-z0-9_-]{0,63}$')
TOOL_NAME_PATTERN = re.compile(r'^[a-z][a-z0-9_]{0,63}$')
_FRONTMATTER_RE = re.compile(r'^\s*---\r?\n(.*?)\r?\n---(?:\r?\n|$)', re.DOTALL)


class SkillError(Exception):
    """携带结构化错误码与模型可读修正提示的 Skill 域异常。"""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class SkillFrontmatter(BaseModel):
    """`SKILL.md` 开头 YAML Frontmatter 元数据契约。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    name: StrictStr
    description: StrictStr = Field(min_length=1, max_length=500)
    tags: tuple[StrictStr, ...] = ()


class SkillPackageSummary(BaseModel):
    """面向模型展示的单个 Skill 包索引摘要。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    name: StrictStr
    kind: SkillKind
    description: StrictStr
    tags: tuple[StrictStr, ...] = ()
    files: tuple[StrictStr, ...] = ()
    tool_names: tuple[StrictStr, ...] = ()


class SkillFileContent(BaseModel):
    """读取或写入后的单个 Skill 包文本文件内容视图。"""

    model_config = ConfigDict(frozen=True, extra='forbid')

    skill_name: StrictStr
    kind: SkillKind
    relative_path: StrictStr
    content: StrictStr
    size_bytes: int = Field(ge=0, strict=True)


def validate_skill_name(skill_name: str) -> str:
    """校验 Skill 包名称格式（小写字母/数字开头，仅含 `[a-z0-9_-]`，最长 64 字符）。"""
    cleaned = skill_name.strip()
    if not SKILL_NAME_PATTERN.fullmatch(cleaned):
        raise SkillError(
            'invalid_skill_name',
            'skill_name 必须以小写字母或数字开头，仅允许小写字母、数字、`-` 与 `_`，长度 1~64。',
        )
    return cleaned


def normalize_skill_relative_path(relative_path: str) -> str:
    """校验并标准化包内相对路径，禁止绝对路径、隐藏段、`..` 穿越与非文本扩展名。"""
    raw = relative_path.strip()
    if not raw or '\\' in raw or raw.startswith('/'):
        raise SkillError('invalid_relative_path', 'relative_path 必须为正斜杠分隔的包内相对路径。')
    posix = PurePosixPath(raw)
    parts = posix.parts
    if not parts or any(part in ('', '.', '..') or part.startswith('.') for part in parts):
        raise SkillError('invalid_relative_path', 'relative_path 不允许包含空段、`..` 或以 `.` 开头的隐藏段。')
    suffix = posix.suffix.lower()
    if suffix not in ALLOWED_SKILL_TEXT_EXTENSIONS:
        allowed = '、'.join(sorted(ALLOWED_SKILL_TEXT_EXTENSIONS))
        raise SkillError(
            'unsupported_file_extension',
            f'Skill 包仅允许纯文本/结构化配置扩展名（{allowed}），不允许写入或读取其他类型文件。',
        )
    return posix.as_posix()


def _unquote_scalar(token: str) -> str:
    text = token.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        inner = text[1:-1]
        if text[0] == '"':
            return inner.replace('\\"', '"').replace('\\\\', '\\')
        return inner.replace("''", "'")
    return text


def _fallback_parse_frontmatter(raw: str) -> dict[str, Any]:
    """未安装 PyYAML 时的轻量纯 Python Frontmatter 解析器，保持 core 零额外依赖。"""
    result: dict[str, Any] = {}
    lines = raw.splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            idx += 1
            continue
        if line[:1].isspace():
            raise SkillError('invalid_frontmatter', 'SKILL.md 开头 YAML Frontmatter 缩进语法无效。')
        if ':' not in stripped:
            raise SkillError('invalid_frontmatter', 'SKILL.md Frontmatter 每行须为 `key: value` 键值对。')
        key, rest = stripped.split(':', 1)
        clean_key = key.strip()
        if not clean_key:
            raise SkillError('invalid_frontmatter', 'SKILL.md Frontmatter 键名不能为空。')
        val = rest.strip()
        if not val:
            # 支持多行块列表：
            # tags:
            #   - a
            #   - b
            items: list[str] = []
            idx += 1
            while idx < len(lines):
                sub = lines[idx]
                sub_stripped = sub.strip()
                if not sub_stripped or sub_stripped.startswith('#'):
                    idx += 1
                    continue
                if not sub[:1].isspace():
                    break
                if not sub_stripped.startswith('- '):
                    raise SkillError('invalid_frontmatter', 'SKILL.md Frontmatter 多行列表项须以 `- ` 开头。')
                items.append(_unquote_scalar(sub_stripped[2:]))
                idx += 1
            result[clean_key] = items if items else None
            continue
        if val.startswith('[') and val.endswith(']'):
            inner = val[1:-1].strip()
            result[clean_key] = [_unquote_scalar(part) for part in inner.split(',')] if inner else []
        else:
            result[clean_key] = _unquote_scalar(val)
        idx += 1
    return result


def _parse_yaml_frontmatter_mapping(raw: str) -> object:
    try:
        import yaml  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        return _fallback_parse_frontmatter(raw)
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        raise SkillError('invalid_frontmatter', 'SKILL.md 开头 YAML Frontmatter 语法无法解析。') from None


def parse_skill_frontmatter(
    markdown: str,
    *,
    expected_name: str | None = None,
) -> SkillFrontmatter:
    """解析并校验 `SKILL.md` 开头的 YAML Frontmatter（必须含 name 与 description）。"""
    match = _FRONTMATTER_RE.match(markdown)
    if match is None:
        raise SkillError(
            'invalid_frontmatter',
            'SKILL.md 开头必须包含 `---` 包裹的 YAML Frontmatter，且至少声明 `name` 与 `description`。',
        )
    parsed = _parse_yaml_frontmatter_mapping(match.group(1))
    if not isinstance(parsed, dict):
        raise SkillError('invalid_frontmatter', 'SKILL.md Frontmatter 必须为键值对对象。')

    raw_name = parsed.get('name')
    raw_desc = parsed.get('description')
    if not isinstance(raw_name, str) or not SKILL_NAME_PATTERN.fullmatch(raw_name.strip()):
        raise SkillError(
            'invalid_frontmatter',
            'Frontmatter 中的 `name` 必须以小写字母或数字开头，仅含小写字母、数字、`-` 与 `_`。',
        )
    clean_name = raw_name.strip()
    if expected_name is not None and clean_name != expected_name:
        raise SkillError(
            'invalid_frontmatter',
            f'Frontmatter 中的 `name`（{clean_name}）必须与包名 `{expected_name}` 一致。',
        )

    if not isinstance(raw_desc, str) or not raw_desc.strip():
        raise SkillError('invalid_frontmatter', 'Frontmatter 中的 `description` 必须为非空文本。')
    clean_desc = raw_desc.strip()
    if len(clean_desc) > 500:
        raise SkillError('invalid_frontmatter', 'Frontmatter 中的 `description` 不能超过 500 字符。')

    raw_tags = parsed.get('tags', ())
    if raw_tags is None:
        raw_tags = ()
    if not isinstance(raw_tags, (list, tuple)) or any(
        not isinstance(tag, str) or not tag.strip() for tag in raw_tags
    ):
        raise SkillError('invalid_frontmatter', 'Frontmatter 中的 `tags` 若提供则必须为非空字符串列表。')
    clean_tags = tuple(tag.strip() for tag in raw_tags)

    return SkillFrontmatter(name=clean_name, description=clean_desc, tags=clean_tags)


@dataclass(frozen=True)
class HardSkillToolSpec:
    """硬进化 Skill 包绑定的单个可执行 Python 工具定义（仅主 Agent 可调度）。"""

    skill_name: str
    tool_name: str
    description: str
    arguments_model: type[BaseModel]
    executor: Callable[[BaseModel], Awaitable[ToolExecution] | ToolExecution]
    feedback_renderer: Callable[[BaseModel, ToolExecution], str] | None = None


class HardSkillToolRegistry:
    """硬进化 Skill 专属工具注册中心，负责 Schema 校验与参数受控分发。"""

    def __init__(self) -> None:
        self._tools: dict[tuple[str, str], HardSkillToolSpec] = {}
        self._by_skill: dict[str, list[str]] = {}

    def register(self, spec: HardSkillToolSpec) -> None:
        """注册一个硬进化 Skill 工具并校验工具名、描述与各级参数 JSON Schema。"""
        skill_name = validate_skill_name(spec.skill_name)
        tool_name = spec.tool_name.strip()
        if not TOOL_NAME_PATTERN.fullmatch(tool_name):
            raise ValueError(f'Skill 工具名不合法：{spec.tool_name}')
        if not spec.description.strip():
            raise ValueError(f'Skill 工具 {skill_name}.{tool_name} 缺少 description')
        schema = spec.arguments_model.model_json_schema()
        missing = check_descriptions(schema)
        if missing:
            raise ValueError(f'Skill 工具 {skill_name}.{tool_name} 参数缺少字段 description：{missing}')
        key = (skill_name, tool_name)
        if key in self._tools:
            raise ValueError(f'重复注册 Skill 工具：{skill_name}.{tool_name}')
        self._tools[key] = spec
        self._by_skill.setdefault(skill_name, []).append(tool_name)

    def list_tool_names(self, skill_name: str) -> tuple[str, ...]:
        """按注册顺序返回指定硬进化 Skill 绑定的全部工具名。"""
        return tuple(self._by_skill.get(skill_name, ()))

    def get(self, skill_name: str, tool_name: str) -> HardSkillToolSpec | None:
        """查询单个已注册的硬进化 Skill 工具规格。"""
        return self._tools.get((skill_name, tool_name))

    def get_schema(self, skill_name: str, tool_name: str) -> dict[str, Any]:
        """返回指定工具的参数 JSON Schema；不存在时抛出 `SkillError`。"""
        spec = self.get(skill_name, tool_name)
        if spec is None:
            available = self.list_tool_names(skill_name)
            hint = f'当前可用工具：{", ".join(available)}' if available else '该 Skill 暂未绑定任何可执行工具。'
            raise SkillError(
                'skill_tool_not_found',
                f'硬进化 Skill `{skill_name}` 中不存在工具 `{tool_name}`。{hint}',
            )
        return {
            'skill_name': spec.skill_name,
            'tool_name': spec.tool_name,
            'description': spec.description,
            'parameters': spec.arguments_model.model_json_schema(),
        }

    async def invoke(
        self,
        skill_name: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> tuple[HardSkillToolSpec, BaseModel, ToolExecution]:
        """校验参数并执行对应的硬进化 Skill 工具。"""
        spec = self.get(skill_name, tool_name)
        if spec is None:
            available = self.list_tool_names(skill_name)
            hint = f'可用工具：{", ".join(available)}' if available else '该 Skill 未注册工具。'
            raise SkillError(
                'skill_tool_not_found',
                f'硬进化 Skill `{skill_name}` 中不存在工具 `{tool_name}`。{hint}',
            )
        try:
            validated = spec.arguments_model.model_validate(arguments)
        except ValidationError as exc:
            errors = '; '.join(
                f'{".".join(str(part) for part in err["loc"]) or "<root>"}: {err["msg"]}'
                for err in exc.errors()[:5]
            )
            raise SkillError(
                'invalid_tool_arguments',
                f'工具 `{skill_name}.{tool_name}` 参数校验失败：{errors}。请先调用 `get_skill_tool_schema` 核对参数。',
            ) from None

        raw_result = spec.executor(validated)
        execution = await raw_result if inspect.isawaitable(raw_result) else raw_result
        return spec, validated, execution


class BrainSkillStore:
    """管理硬进化（只读能力包）与软进化（主 Agent 可读写经验包）双目录 Skill 存储。"""

    def __init__(
        self,
        hard_skills_dir: Path,
        soft_skills_dir: Path,
        *,
        max_file_bytes: int = 131072,
        max_files_per_soft_skill: int = 20,
        hard_tool_registry: HardSkillToolRegistry | None = None,
    ) -> None:
        self._hard_dir = hard_skills_dir.resolve()
        self._soft_dir = soft_skills_dir.resolve()
        self._max_file_bytes = max_file_bytes
        self._max_files_per_soft_skill = max_files_per_soft_skill
        self._hard_tools = hard_tool_registry or HardSkillToolRegistry()

    @classmethod
    def from_config(
        cls,
        config: BrainSkillsConfig,
        *,
        hard_tool_registry: HardSkillToolRegistry | None = None,
    ) -> BrainSkillStore:
        """根据 `BrainSkillsConfig` 构造标准 `BrainSkillStore` 实例。"""
        return cls(
            config.hard_skills_dir,
            config.soft_skills_dir,
            max_file_bytes=config.max_file_bytes,
            max_files_per_soft_skill=config.max_files_per_soft_skill,
            hard_tool_registry=hard_tool_registry,
        )

    @property
    def hard_tool_registry(self) -> HardSkillToolRegistry:
        return self._hard_tools

    def _has_hard_skill(self, skill_name: str) -> bool:
        return (self._hard_dir / skill_name).exists()

    def _is_valid_hard_skill(self, skill_name: str) -> bool:
        return (self._hard_dir / skill_name / SKILL_ENTRY_FILENAME).is_file()

    def _resolve_contained_path(self, root_dir: Path, relative_path: str) -> Path:
        root_resolved = root_dir.resolve()
        candidate = (root_resolved / relative_path).resolve()
        if not candidate.is_relative_to(root_resolved) or candidate == root_resolved:
            raise SkillError('path_outside_skill', '目标路径超出 Skill 包边界，已拒绝访问。')
        return candidate

    def _list_skill_files(self, skill_dir: Path) -> tuple[str, ...]:
        if not skill_dir.is_dir():
            return ()
        skill_root = skill_dir.resolve()
        collected: list[str] = []
        for path in skill_dir.rglob('*'):
            if not path.is_file():
                continue
            resolved = path.resolve()
            if not resolved.is_relative_to(skill_root):
                continue
            rel = path.relative_to(skill_dir).as_posix()
            parts = rel.split('/')
            if any(part.startswith('.') for part in parts):
                continue
            if Path(rel).suffix.lower() not in ALLOWED_SKILL_TEXT_EXTENSIONS:
                continue
            collected.append(rel)
        collected.sort(key=lambda item: (0 if item == SKILL_ENTRY_FILENAME else 1, item))
        return tuple(collected)

    def _read_text_file(self, path: Path) -> tuple[str, int]:
        raw_bytes = path.read_bytes()
        if len(raw_bytes) > self._max_file_bytes:
            raise SkillError(
                'file_too_large',
                f'文件体积（{len(raw_bytes)} 字节）超出单文件上限（{self._max_file_bytes} 字节）。',
            )
        try:
            text = raw_bytes.decode('utf-8')
        except UnicodeDecodeError:
            raise SkillError('invalid_encoding', 'Skill 文件必须是有效的 UTF-8 编码文本。') from None
        return text, len(raw_bytes)

    def _load_package_summary(self, skill_dir: Path, kind: SkillKind) -> SkillPackageSummary | None:
        name = skill_dir.name
        if not SKILL_NAME_PATTERN.fullmatch(name):
            return None
        entry_path = skill_dir / SKILL_ENTRY_FILENAME
        if not entry_path.is_file():
            return None
        try:
            text, _ = self._read_text_file(entry_path)
            frontmatter = parse_skill_frontmatter(text, expected_name=name)
        except SkillError:
            return None
        files = self._list_skill_files(skill_dir)
        tool_names = self._hard_tools.list_tool_names(name) if kind == 'hard' else ()
        return SkillPackageSummary(
            name=name,
            kind=kind,
            description=frontmatter.description,
            tags=frontmatter.tags,
            files=files,
            tool_names=tool_names,
        )

    def list_skills(
        self,
        *,
        include_hard: bool = True,
        allowed_soft_skills: Collection[str] | None = None,
    ) -> tuple[SkillPackageSummary, ...]:
        """按调用方角色权限列举可见的 Skill 包目录索引。"""
        results: list[SkillPackageSummary] = []
        hard_names: set[str] = set()

        if include_hard and self._hard_dir.is_dir():
            hard_entries = sorted((p for p in self._hard_dir.iterdir() if p.is_dir()), key=lambda p: p.name)
            for subdir in hard_entries:
                summary = self._load_package_summary(subdir, 'hard')
                if summary is not None:
                    hard_names.add(summary.name)
                    results.append(summary)

        if self._soft_dir.is_dir():
            allowed_set = set(allowed_soft_skills) if allowed_soft_skills is not None else None
            soft_entries = sorted((p for p in self._soft_dir.iterdir() if p.is_dir()), key=lambda p: p.name)
            for subdir in soft_entries:
                if subdir.name in hard_names or self._has_hard_skill(subdir.name):
                    continue
                if allowed_set is not None and subdir.name not in allowed_set:
                    continue
                summary = self._load_package_summary(subdir, 'soft')
                if summary is not None:
                    results.append(summary)

        return tuple(results)

    def list_soft_skill_names(self) -> tuple[str, ...]:
        """只读列出当前全部有效软进化 Skill 名称（便于宿主向子 Agent 授权分发）。"""
        return tuple(
            item.name
            for item in self.list_skills(include_hard=False, allowed_soft_skills=None)
        )

    def read_soft_skill_package(self, skill_name: str) -> dict[str, SkillFileContent]:
        """只读读取指定软进化 Skill 包的全部文本文件（供宿主构造子 Agent 只读快照）。"""
        clean_name = validate_skill_name(skill_name)
        _, skill_dir = self._resolve_readable_skill(
            clean_name,
            include_hard=False,
            allowed_soft_skills=None,
        )
        files = self._list_skill_files(skill_dir)
        package: dict[str, SkillFileContent] = {}
        for rel in files:
            package[rel] = self.read_skill_file(
                clean_name,
                rel,
                include_hard=False,
                allowed_soft_skills=None,
            )
        return package

    def _resolve_readable_skill(
        self,
        skill_name: str,
        *,
        include_hard: bool,
        allowed_soft_skills: Collection[str] | None,
    ) -> tuple[SkillKind, Path]:
        if include_hard and self._is_valid_hard_skill(skill_name):
            return 'hard', (self._hard_dir / skill_name).resolve()

        soft_entry = self._soft_dir / skill_name / SKILL_ENTRY_FILENAME
        if soft_entry.is_file() and not self._has_hard_skill(skill_name):
            if allowed_soft_skills is not None and skill_name not in allowed_soft_skills:
                raise SkillError(
                    'permission_denied',
                    f'当前会话未获主 Agent 授权读取软进化 Skill `{skill_name}`。',
                )
            return 'soft', (self._soft_dir / skill_name).resolve()

        if not include_hard and self._has_hard_skill(skill_name):
            raise SkillError(
                'permission_denied',
                f'`{skill_name}` 属于硬进化能力 Skill，仅主 Agent 可访问；子 Agent 仅可读取主 Agent 授权的软进化 Skill。',
            )
        raise SkillError('skill_not_found', f'未找到名为 `{skill_name}` 的有效 Skill 包。')

    def read_skill_file(
        self,
        skill_name: str,
        relative_path: str = SKILL_ENTRY_FILENAME,
        *,
        include_hard: bool = True,
        allowed_soft_skills: Collection[str] | None = None,
    ) -> SkillFileContent:
        """按角色可见边界读取 Skill 包内的单个纯文本文件。"""
        clean_name = validate_skill_name(skill_name)
        norm_path = normalize_skill_relative_path(relative_path)
        kind, skill_dir = self._resolve_readable_skill(
            clean_name,
            include_hard=include_hard,
            allowed_soft_skills=allowed_soft_skills,
        )
        target = self._resolve_contained_path(skill_dir, norm_path)
        if not target.is_file():
            raise SkillError('file_not_found', f'Skill `{clean_name}` 中不存在文件 `{norm_path}`。')
        content, size_bytes = self._read_text_file(target)
        return SkillFileContent(
            skill_name=clean_name,
            kind=kind,
            relative_path=norm_path,
            content=content,
            size_bytes=size_bytes,
        )

    def ensure_hard_skill_exists(self, skill_name: str) -> str:
        """校验目标确实是一个有效硬进化 Skill 包（拒绝软 Skill 或不存在包调用工具）。"""
        clean_name = validate_skill_name(skill_name)
        if not self._is_valid_hard_skill(clean_name):
            if (self._soft_dir / clean_name / SKILL_ENTRY_FILENAME).is_file():
                raise SkillError(
                    'soft_skill_has_no_tools',
                    f'`{clean_name}` 是纯文本软进化 Skill，不具备可执行工具集。',
                )
            raise SkillError('skill_not_found', f'未找到名为 `{clean_name}` 的硬进化 Skill 包。')
        return clean_name

    def write_soft_skill_file(
        self,
        skill_name: str,
        relative_path: str,
        content: str,
    ) -> SkillFileContent:
        """创建或覆盖软进化 Skill 包内的纯文本文件（仅主 Agent 可写，严禁覆盖硬 Skill）。"""
        clean_name = validate_skill_name(skill_name)
        if self._has_hard_skill(clean_name):
            raise SkillError(
                'hard_skill_read_only',
                f'`{clean_name}` 为硬进化只读 Skill，主 Agent 无权创建或覆盖其文件。',
            )
        norm_path = normalize_skill_relative_path(relative_path)
        raw_bytes = content.encode('utf-8')
        if not raw_bytes:
            raise SkillError('empty_content', 'Skill 文件正文不能为空。')
        if len(raw_bytes) > self._max_file_bytes:
            raise SkillError(
                'file_too_large',
                f'写入内容体积（{len(raw_bytes)} 字节）超过单文件上限（{self._max_file_bytes} 字节）。',
            )

        self._soft_dir.mkdir(parents=True, exist_ok=True)
        skill_dir = (self._soft_dir / clean_name).resolve()
        if not skill_dir.is_relative_to(self._soft_dir):
            raise SkillError('path_outside_skill', 'Skill 目录解析越界，已拒绝写入。')

        if norm_path == SKILL_ENTRY_FILENAME:
            parse_skill_frontmatter(content, expected_name=clean_name)
        elif not (skill_dir / SKILL_ENTRY_FILENAME).is_file():
            raise SkillError(
                'missing_entry_file',
                f'新建软进化 Skill `{clean_name}` 时必须先写入合法的 `{SKILL_ENTRY_FILENAME}`（含 YAML Frontmatter）。',
            )

        skill_dir.mkdir(parents=True, exist_ok=True)
        target = self._resolve_contained_path(skill_dir, norm_path)
        if not target.exists():
            current_files = self._list_skill_files(skill_dir)
            if len(current_files) >= self._max_files_per_soft_skill:
                raise SkillError(
                    'soft_skill_file_limit_exceeded',
                    f'软进化 Skill `{clean_name}` 已达文件数量上限（{self._max_files_per_soft_skill} 个），请先精简合并。',
                )

        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix='.skill_', suffix='.tmp', dir=str(target.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, 'wb') as handle:
                handle.write(raw_bytes)
            os.replace(tmp_path, target)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

        return SkillFileContent(
            skill_name=clean_name,
            kind='soft',
            relative_path=norm_path,
            content=content,
            size_bytes=len(raw_bytes),
        )

    def delete_soft_skill(
        self,
        skill_name: str,
        relative_path: str | None = None,
    ) -> dict[str, Any]:
        """删除软进化 Skill 包内的单个文件或整个软进化 Skill 包。"""
        clean_name = validate_skill_name(skill_name)
        if self._has_hard_skill(clean_name):
            raise SkillError(
                'hard_skill_read_only',
                f'`{clean_name}` 为硬进化只读 Skill，主 Agent 无权删除。',
            )
        skill_dir = (self._soft_dir / clean_name).resolve()
        if not skill_dir.is_relative_to(self._soft_dir) or not skill_dir.is_dir():
            raise SkillError('skill_not_found', f'未找到软进化 Skill `{clean_name}`。')

        if relative_path is None:
            deleted_files = len(self._list_skill_files(skill_dir))
            shutil.rmtree(skill_dir)
            return {
                'skill_name': clean_name,
                'deleted_scope': 'package',
                'deleted_files': deleted_files,
            }

        norm_path = normalize_skill_relative_path(relative_path)
        target = self._resolve_contained_path(skill_dir, norm_path)
        if not target.is_file():
            raise SkillError('file_not_found', f'软进化 Skill `{clean_name}` 中不存在文件 `{norm_path}`。')
        if norm_path == SKILL_ENTRY_FILENAME:
            existing = self._list_skill_files(skill_dir)
            if any(item != SKILL_ENTRY_FILENAME for item in existing):
                raise SkillError(
                    'cannot_delete_entry_only',
                    f'包内仍存在其他文件，不能单独删除 `{SKILL_ENTRY_FILENAME}`；如需整包下线请省略 `relative_path`。',
                )

        target.unlink()
        parent = target.parent
        while parent != skill_dir and parent.is_dir():
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent
        remaining = self._list_skill_files(skill_dir)
        if not remaining:
            shutil.rmtree(skill_dir, ignore_errors=True)
        return {
            'skill_name': clean_name,
            'deleted_scope': 'file',
            'relative_path': norm_path,
            'deleted_files': 1,
        }


__all__ = [
    'ALLOWED_SKILL_TEXT_EXTENSIONS',
    'BrainSkillStore',
    'HardSkillToolRegistry',
    'HardSkillToolSpec',
    'SKILL_ENTRY_FILENAME',
    'SKILL_NAME_PATTERN',
    'SkillError',
    'SkillFileContent',
    'SkillFrontmatter',
    'SkillKind',
    'SkillPackageSummary',
    'TOOL_NAME_PATTERN',
    'normalize_skill_relative_path',
    'parse_skill_frontmatter',
    'validate_skill_name',
]
