"""仅可信心跳使用静默收尾；满足裁剪契约的自定义结束工具也可接入安全静默裁剪。"""
from dataclasses import replace
from inspect import isawaitable
from textwrap import dedent

from pydantic import Field
from .core.tool import OutputArguments, RegisteredTool, ToolExecution, ToolExecutionResult
from .core.tool.result import OrdinaryToolContent
from .core.tool.hooks import FeedbackOnlyHook
from .core.tool.feedback import with_feedback

HEARTBEAT_IDLE_PRUNE_CONFIRMATION_CODE = 'heartbeat_idle_prune_confirmation'

_IDLE_PRUNE_CONFIRMATION_TEXT = dedent("""
    ### 心跳裁剪二次确认

    检测到本次例行心跳未调用任何业务工具、未修改工作区，也未外发任何消息。你没有做什么动作，确定不裁剪本次空转记录吗？

    - 若确认无需保留本次空转记录，请重新调用 `finish_task`，并显式设置 `send_to_user=false`、`prune_current_task=true`；
    - 若确有必须保留的理由，请在 `content` 中说明具体原因后再次调用 `finish_task`（保持 `prune_current_task=false`）。
""").strip()


def _maybe_confirm_idle_heartbeat_prune(journal, args, *, deliver_output, workspace=None) -> ToolExecutionResult | None:
    """对首次不带通知、不裁剪且严格空转的心跳调用触发一次可纠正二次确认。"""
    if getattr(journal.task, 'source', None) != 'heartbeat' or getattr(journal, 'allow_prune', False) is not True:
        return None
    if getattr(journal, 'heartbeat_idle_confirm_prompted', False):
        return None
    if bool(getattr(args, 'prune_current_task', False)):
        return None
    deliver = deliver_output(args)
    if type(deliver) is not bool:
        raise ValueError('输出交付条件必须返回布尔值')
    if getattr(args, 'send_to_user', True) is not False or deliver is not False:
        return None
    if journal.prune_rejection() is not None or not journal.workspace_unchanged(workspace):
        return None
    journal.heartbeat_idle_confirm_prompted = True
    return ToolExecutionResult(
        status='failed',
        failure_mode='correctable',
        content=OrdinaryToolContent(text=_IDLE_PRUNE_CONFIRMATION_TEXT),
        tool_result={'code': HEARTBEAT_IDLE_PRUNE_CONFIRMATION_CODE},
    )


class ScheduledFinishArguments(OutputArguments):
    send_to_user: bool = Field(strict=True, description='是否向用户交付本次检查结果。无值得通知的新事项时填写 false。')


class HeartbeatFinishArguments(ScheduledFinishArguments):
    prune_current_task: bool = Field(default=False, strict=True, description='仅在本次心跳未执行其他动作、无新结论且静默结束时填 true，清理本次空转记录。')


def supports_heartbeat_pruning(entry: RegisteredTool) -> bool:
    """判断结束工具是否声明了可验证的心跳静默裁剪契约（含 bool 参数与条件交付回调）。"""
    if not isinstance(entry, RegisteredTool):
        return False
    if entry.name != 'finish_task' or entry.output_kind != 'final' or entry.deliver_output is None:
        return False
    fields = entry.arguments_model.model_fields
    send_field = fields.get('send_to_user')
    prune_field = fields.get('prune_current_task')
    return (
        send_field is not None
        and prune_field is not None
        and send_field.annotation is bool
        and prune_field.annotation is bool
    )


def wrap_heartbeat_prune_guard(entry: RegisteredTool, journal) -> RegisteredTool:
    """为满足裁剪契约的自定义 finish_task 包装心跳裁剪前置守卫、空转二次确认与同事务裁剪标记。"""
    if not supports_heartbeat_pruning(entry):
        raise ValueError('仅支持满足心跳裁剪契约的 finish_task 工具')

    original_handler = entry.handler
    original_executor = entry.executor
    guard_rejected = False
    pending_workspace = None

    def guarded_handler(name, raw, workspace, args):
        nonlocal pending_workspace
        candidate = original_handler(name, raw, workspace, args)
        pending_workspace = candidate
        return candidate

    async def guarded_executor(args):
        nonlocal guard_rejected, pending_workspace
        guard_rejected = False
        workspace = pending_workspace
        pending_workspace = None
        prune = bool(getattr(args, 'prune_current_task', False))
        if prune:
            reason = journal.prune_rejection()
            deliver = entry.deliver_output(args)
            if type(deliver) is not bool:
                raise ValueError('输出交付条件必须返回布尔值')
            if getattr(args, 'send_to_user', True) or deliver:
                reason = '本次要求对外通知，必须保留交付记录。'
            if reason:
                guard_rejected = True
                message = reason + ' 本次尚未结束或裁剪；请将 prune_current_task 改为 false，保留处理结果。'
                return ToolExecutionResult(
                    status='failed',
                    failure_mode='correctable',
                    content=OrdinaryToolContent(text='### 心跳检查\n\n' + message),
                    tool_result={'message': message},
                )
        else:
            confirm = _maybe_confirm_idle_heartbeat_prune(
                journal,
                args,
                deliver_output=entry.deliver_output,
                workspace=workspace,
            )
            if confirm is not None:
                guard_rejected = True
                return confirm
        if original_executor is None:
            tool_result = {'status': 'accepted', 'prune': True} if prune else {'status': 'accepted'}
            return ToolExecutionResult(status='succeeded', tool_result=tool_result)
        raw = original_executor(args)
        if isawaitable(raw):
            raw = await raw
        execution = replace(raw) if isinstance(raw, ToolExecution) else ToolExecution(ToolExecutionResult.model_validate(raw))
        if prune and execution.result.status == 'succeeded':
            # 仅在成功路径追加 prune 标记，保留原业务字段供自定义钩子和持久提交消费。
            merged = {**execution.result.tool_result, 'prune': True}
            execution = replace(
                execution,
                result=execution.result.model_copy(update={'tool_result': merged}),
            )
        return execution

    def wrap_hook(hook):
        # 裁剪前置拒绝或空转二次确认时跳过自定义业务钩子与渲染钩子，避免读取缺失业务键或覆写确认文案。
        if isinstance(hook, FeedbackOnlyHook):
            original_render = hook.render

            def guarded_render(arguments, execution, context):
                if guard_rejected:
                    return execution
                return original_render(arguments, execution, context)

            return FeedbackOnlyHook(guarded_render)

        def guarded_hook(arguments, execution, context):
            if guard_rejected:
                return execution
            return hook(arguments, execution, context)

        return guarded_hook

    wrapped_hooks = tuple(wrap_hook(hook) for hook in entry.hooks)
    return replace(
        entry,
        handler=guarded_handler,
        executor=guarded_executor,
        hooks=wrapped_hooks,
        persist_result=True,
    )


def scheduled_finish(journal):
    heartbeat = journal.task.source == 'heartbeat'

    def execute(args):
        prune = heartbeat and args.prune_current_task
        if heartbeat and not prune:
            confirm = _maybe_confirm_idle_heartbeat_prune(
                journal,
                args,
                deliver_output=lambda item: item.send_to_user,
            )
            if confirm is not None:
                return confirm
        reason = journal.prune_rejection() if prune else None
        if prune and args.send_to_user:
            reason = '本次要求对外通知，必须保留交付记录。'
        if reason:
            return ToolExecutionResult(status='failed', tool_result={'message': reason +
                ' 本次尚未结束或裁剪；请将 prune_current_task 改为 false，保留处理结果。'})
        return ToolExecutionResult(status='succeeded', tool_result={'prune': prune})

    def render(args, execution, context):
        if execution.result.status == 'succeeded':
            text = '状态：本轮任务已结束。'
        else:
            data = execution.result.tool_result
            if data.get('code') == HEARTBEAT_IDLE_PRUNE_CONFIRMATION_CODE:
                return with_feedback(execution, _IDLE_PRUNE_CONFIRMATION_TEXT)
            if 'message' in data:
                text = data['message']
            else:
                text = f"状态：任务未结束\n原因：{data['reason']}\n下一步：{data['required_action']}"
        return with_feedback(execution, ('### 心跳检查' if heartbeat else '### 定时任务') + '\n\n' + text)

    description = ('结束本次心跳，说明已确认的结果。例如仅检查现有上下文且无事可做时，可静默结束并裁剪；'
                   '执行过工具或需要通知用户时须保留记录。' if heartbeat else
                   '结束本次定时任务，保存已确认的结果。例如提醒需要用户阅读时选择通知；仅内部核查时静默保存。'
                   '任务未完成时说明具体限制，不声称已完成。')
    return RegisteredTool('finish_task', description, HeartbeatFinishArguments if heartbeat else ScheduledFinishArguments,
        lambda name, raw, workspace, args: workspace, executor=execute, output_kind='final',
        deliver_output=lambda args: args.send_to_user, hooks=(FeedbackOnlyHook(render),), persist_result=True)
