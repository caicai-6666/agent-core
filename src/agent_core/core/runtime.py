"""有界工具循环；模型候选、权威提交、用户展示及私有审计分别处理。"""
import asyncio
from copy import copy,deepcopy
import inspect
import re
from types import SimpleNamespace
from pydantic import ValidationError
from agent_core.config.mllm import MLLMGenerationSettings
from .model import AgentDependencyError
from agent_core.infrastructure.mllm import MLLMClient
from agent_core.infrastructure.vllm_tokenizer import count_chat_tokens,count_text_tokens
from agent_core.infrastructure.tool_tag import resolve_mllm_tool_tag,tool_tag_section
from .subgraph.context_management import compress
from .subgraph.context_management.workspace_compression import compress_workspace
from .subgraph.context_management.workspace_compression.pending import WORKSPACE_TOOLS,freeze_edit,apply_pending
from .context import build_messages,render_history,build_fixed_messages,render_workspace_section
from .context_budget import validate_count,budget
from .context_budget.fifo import measure_fifo,capacity_guidance,compression_notice
from .subgraph.context_management.workspace_compression.errors import WorkspaceEditRejected
from .json_codec import render_json,ModelActionRejected
from .journal import MemoryJournal
from .model import AgentInput, AgentResult, CoreSettings
from .tool.retry import ToolFailureTracker
from .prompt import build_system_prompt,build_system_guidence_message
from .tool import ToolRegistry,ToolHookContext
from .tool.cache import CacheScope
from .tool.runtime_context import ToolRuntimeContext, bind_tool_runtime
from .context_rendering.page import render_tool_receipt
from .page_display import PageDisplayWindow
from .guidance import INBOX_PRE_REPLY_INTERRUPT_CODE, RequestGuidance
from collections.abc import Awaitable, Callable
from .output import OutputObserver

_DEFAULT_PROMPT=object()

class AgentCoreError(RuntimeError):
    """安全的运行错误；原始模型输出留在调用方持有的 journal。"""
    def __init__(self,message,*,journal=None):
        super().__init__(message)
        self.journal=journal


class AgentCore:
    def __init__(self,settings,*,client=None,counter=None,options=None,registry=None,
                 system_prompt=_DEFAULT_PROMPT,prompt_builder=None,tool_call_template=None,
                 guidance_factory: Callable[[CoreSettings], RequestGuidance] | None = None,
                 include_workspace: bool = True):
        if system_prompt is not _DEFAULT_PROMPT and (not isinstance(system_prompt,str) or not system_prompt.strip()):
            raise ValueError('系统提示词不能为空')
        if prompt_builder is not None and (not callable(prompt_builder) or system_prompt is not _DEFAULT_PROMPT):
            raise ValueError('提示词构建器必须可调用，且不能与完整提示词同时传入')
        if registry is not None and not isinstance(registry,ToolRegistry):
            raise TypeError('工具集合必须使用 ToolRegistry')
        if guidance_factory is not None and not callable(guidance_factory):
            raise TypeError("请求提示工厂必须可调用")
        if type(include_workspace) is not bool:
            raise ValueError('include_workspace 必须为布尔值')
        self.guidance_factory=guidance_factory
        self.include_workspace=include_workspace
        self.settings=settings
        self.client=client
        self.counter=counter or self._count
        self.options=CoreSettings.model_validate((options or CoreSettings()).model_dump())
        if registry is None:
            raise ValueError('必须显式装配模式工具集合，包含 finish_task 实现')
        self.registry=registry
        self.registry.require_mode_tools()
        self.registry.require_supported_content(('ordinary','foldable'))
        # 无进程级可变模板，不同模型或模式的宿主不会互相污染；任务中不再读盘。
        self.tool_call_template=resolve_mllm_tool_tag(settings,tool_call_template)
        if system_prompt is _DEFAULT_PROMPT:
            self.system_prompt=(prompt_builder or build_system_prompt)(tool_call_template=self.tool_call_template)
        else:
            section=tool_tag_section(self.tool_call_template)
            self.system_prompt=system_prompt+('\n\n'+section if section else '')
        if not isinstance(self.system_prompt,str) or not self.system_prompt.strip():
            raise ValueError('系统提示词不能为空')

    def build_messages(self,request,**kwargs):
        kwargs.setdefault('include_workspace',self.include_workspace)
        return build_messages(request,system_prompt=self.system_prompt,**kwargs)

    def with_registry(self,registry):
        """为一次可信装配创建配置相同的宿主，不修改共享实例的工具集合。"""
        if not isinstance(registry,ToolRegistry):
            raise TypeError('工具集合必须使用 ToolRegistry')
        registry.require_mode_tools()
        registry.require_supported_content(('ordinary','foldable'))
        # 仅替换工具集合，保持提示词快照不变，避免每次按用户装配时重新读盘或重复注入。
        cloned=copy(self)
        cloned.registry=registry
        return cloned

    def fixed_messages(self,request):
        """主循环与任务前整理复用同一份有效提示词和固定资料，避免预算漏计。"""
        return build_fixed_messages(request,system_prompt=self.system_prompt)

    async def _count(self,messages,tools,generation):
        return await count_chat_tokens(messages,tools,self.settings,generation=generation)

    async def count_text(self,text,generation):
        """生产使用纯文本分词；注入计数器提供 count_text 时直连纯文本接口，否则回退消息包装。"""
        if self.counter==self._count:
            return validate_count(await count_text_tokens(text,self.settings))
        direct=getattr(self.counter,'count_text',None)
        if callable(direct):
            return validate_count(await direct(text))
        return validate_count(await self.counter([{'role':'user','content':text}],[],generation))

    async def fifo_usage(self,request,context,accepted,generation,trajectory_budget,*,dynamic_context: str | None = None):
        batch_counter=getattr(self.counter,'count_texts',None) if self.counter!=self._count else None
        return await measure_fifo(request,context,accepted,trajectory_budget=trajectory_budget,
            count_text=lambda text:self.count_text(text,generation),
            count_texts=batch_counter if callable(batch_counter) else None,
            dynamic_context=dynamic_context)

    def generation(self,effort):
        return MLLMGenerationSettings.model_validate({**self.settings.generation.model_dump(),
            'enable_thinking':effort!='none','reasoning_effort':effort if effort!='none' else 'low'})

    async def _invoke(self,client,journal,messages,tools,generation,purpose,*,json_schema=None,on_tool_delta=None):
        control = getattr(journal, 'control', None)
        if control:
            control.checkpoint()
        chunks=[]
        async def raw(chunk):
            chunks.append(deepcopy(chunk))
        try:
            request=client.create_chat_completion(messages=deepcopy(messages),tools=deepcopy(tools),
                tool_choice='auto',generation=generation,stream=True,on_raw_chunk=raw,
                **({'json_schema':json_schema} if json_schema is not None else {}),
                **({'on_tool_delta':on_tool_delta} if on_tool_delta is not None else {}))
            response = await control.generate(request) if control else await request
        except BaseException as error:
            # 不自动重放请求；取消也先尽力保留已接收分片。持久化失败不掩盖原异常。
            try:
                async with asyncio.timeout(self.options.cleanup_timeout_seconds):
                    await journal.record_generation(status='cancelled' if isinstance(error,asyncio.CancelledError) else 'failed',
                        purpose=purpose,raw_chunks=chunks,error_type=type(error).__name__)
            except Exception as persistence_error:
                if not isinstance(error, asyncio.CancelledError):
                    raise AgentDependencyError('生成审计保存失败，已停止') from persistence_error
            raise
        try:
            await journal.record_generation(response,purpose=purpose)
        except Exception as error:
            raise AgentDependencyError('生成审计保存失败，已停止') from error
        return response

    async def _compress(self,client,journal,*,source,workspace,generation,workspace_budget,summary_limit,
                        purpose='context_compaction',focus='保留用户目标、来源、结论、冲突和待办。',protected=None):
        persistence_lock=asyncio.Lock()
        async def record_generation(*args,**kwargs):
            # 主题生成并行，但节点检查点有唯一revision；仅串行写审计，不串行模型调用。
            async with persistence_lock:
                return await journal.record_generation(*args,**kwargs)
        audit=SimpleNamespace(record_generation=record_generation)
        async def generate(messages,tools,current,**kwargs):
            return await self._invoke(client,audit,messages,tools,current,purpose,**kwargs)
        focus+=' 保留历史中用户终止、用户调整方向及执行失败的结束语义；不能把已终止问题改成待执行事项或把失败过程说成已完成。'
        return await compress(source=source,workspace=workspace,focus=focus,generate=generate,counter=self.counter,
            generation=generation,summary_generation=self.settings.generation,context_window=self.settings.context_window_tokens,
            max_errors=self.options.max_consecutive_errors,workspace_budget=workspace_budget,
            summary_limit=summary_limit,protected=protected,tool_call_template=self.tool_call_template)

    async def _compress_workspace(self,client,journal,*,workspace,generation,token_budget,
                                  protected=None,reserved_path=None):
        async def generate(messages,tools,current):
            return await self._invoke(client,journal,messages,tools,current,'workspace_compaction')
        return await compress_workspace(workspace=workspace,generate=generate,counter=self.counter,
            generation=generation,context_window=self.settings.context_window_tokens,
            max_errors=self.options.max_consecutive_errors,token_budget=token_budget,
            protected=protected,reserved_path=reserved_path,tool_call_template=self.tool_call_template)

    async def run(self,request: AgentInput,*,journal=None,publish=None,publish_progress=None,output_observer: OutputObserver | None = None,_session_cache: CacheScope | None = None,dynamic_context: str | None = None,_should_suppress_preview: Callable[[], bool | Awaitable[bool]] | None = None) -> AgentResult:
        if dynamic_context is not None and not isinstance(dynamic_context,str):
            raise TypeError('dynamic_context 必须为字符串或 None')
        if _should_suppress_preview is not None and not callable(_should_suppress_preview):
            raise TypeError('_should_suppress_preview 必须可调用或为 None')
        if output_observer is not None and any(t.deliver_output is not None for t in self.registry.entries.values()):
            raise ValueError('条件交付工具不支持流式预览，须在完整参数验收后决定发送')
        from .tool.hooks import FeedbackOnlyHook
        if output_observer is not None and any(
            t.output_kind is not None and any(not isinstance(hook, FeedbackOnlyHook) for hook in t.hooks)
            for t in self.registry.entries.values()
        ):
            raise ValueError('带钩子的输出工具不支持流式预览，须等待最终正文验收')
        request=AgentInput.model_validate(request.model_dump())
        journal=journal if journal is not None else MemoryJournal()
        if (journal.status!='generating' or journal.exchanges or
                any(event.payload.purpose!='history_summary' for event in journal.generations)):
            raise AgentCoreError('本次运行需要全新任务；不自动重放已有任务')
        owned=self.client is None
        client=self.client or MLLMClient(self.settings)
        try:
            # 多轮探索/助理任务不设累计时限；单次依赖请求与取消清理仍各自有界。
            return await self._run(request,journal,client,publish,publish_progress,output_observer,_session_cache=_session_cache,dynamic_context=dynamic_context,_should_suppress_preview=_should_suppress_preview)
        except BaseException as error:
            try:
                async with asyncio.timeout(self.options.cleanup_timeout_seconds):
                    await journal.abort('cancelled' if isinstance(error,asyncio.CancelledError) else 'failed')
            except Exception as cleanup:
                journal.audit.append({'event':'cleanup_failed','error_type':type(cleanup).__name__})
            if isinstance(error,asyncio.CancelledError):
                raise
            if isinstance(error,AgentCoreError):
                error.journal=journal
                raise
            raise AgentCoreError('智能体执行失败；已停止继续调用',journal=journal) from None
        finally:
            if owned:
                await client.close()

    async def _run(self,request,journal,client,publish,publish_progress,output_observer,*,_session_cache=None,dynamic_context: str | None = None,_should_suppress_preview=None):
        self.registry.require_mode_tools()
        self.registry.require_supported_content(('ordinary','foldable'))
        pages=PageDisplayWindow(self.registry.resolve_page,max_rounds=self.options.page_display_rounds)
        # task 作用域缓存池按单次任务创建并在结束时释放；独立调用 AgentCore 时按需兜底 session 作用域。
        task_cache=CacheScope('task') if self.registry.has_pools('task') else None
        owns_session_cache=_session_cache is None and self.registry.has_pools('session')
        session_cache=CacheScope('session') if owns_session_cache else _session_cache
        try:
            return await self._run_loop(request,journal,client,publish,pages,publish_progress,output_observer,
                                        task_cache=task_cache,session_cache=session_cache,dynamic_context=dynamic_context,
                                        _should_suppress_preview=_should_suppress_preview)
        finally:
            try:
                if task_cache is not None:
                    task_cache.close()
            finally:
                try:
                    if owns_session_cache and session_cache is not None:
                        session_cache.close()
                finally:
                    pages.close()
                    if output_observer is not None:
                        try:
                            async with asyncio.timeout(self.options.cleanup_timeout_seconds):
                                await output_observer.interrupt()
                        except Exception as error:
                            journal.audit.append({'event':'preview_cleanup_failed','error_type':type(error).__name__})

    async def _run_loop(self,request,journal,client,publish,pages,publish_progress,output_observer,*,task_cache=None,session_cache=None,dynamic_context: str | None = None,_should_suppress_preview=None):
        # 模式状态每次运行独立创建；Core 默认不附加沟通策略。
        request_guidance=self.guidance_factory(self.options) if self.guidance_factory is not None else None
        generation=self.generation(request.thinking_effort)
        tools=self.registry.definitions()
        workspace=request.context.workspace.model_copy(deep=True)
        if self.include_workspace:
            # 启用工作区时，每个新任务继承事实和规划，并将当前任务准确对应本次用户原文；
            # 未启用工作区时保持原快照不变，避免空工作区被隐式写入导致后续轮次误判为非空。
            workspace=workspace.model_copy(update={'task_constraints':workspace.task_constraints.model_copy(update={'task':request.question})})
        accepted=[]
        all_exchanges=[]
        temporary=[]
        context=request.context.model_copy(deep=True)
        errors=0
        failures = ToolFailureTracker(self.options.max_consecutive_errors)

        def repeated_failure(name, cause):
            entry = self.registry.entries.get(name)
            if entry is None:
                return None
            advice = failures.failure(name, cause, entry.retry_guidance)
            if advice:
                return build_system_guidence_message(kind='output_error',
                    reason=f'工具 {name} 的当前调用方式需要调整。', required_action=advice)

        compressions=0
        seen=set()
        intermediate=[]
        fixed=validate_count(await self.counter(self.fixed_messages(request),tools,generation))
        workspace_budget,trajectory_budget=budget(self.settings.context_window_tokens,generation.max_completion_tokens,
            self.options.management_reserve_tokens,fixed)
        await journal.commit(workspace=workspace,exchanges=[])

        async def compact(candidate,focus,purpose,protected=None,pending=()):
            nonlocal compressions
            usage=await self.fifo_usage(request,context,[*accepted,*pending],generation,trajectory_budget,dynamic_context=dynamic_context)
            size=usage.prefix_count
            if not size:
                raise AgentCoreError('没有可压缩的完整历史任务；保留活动任务并停止')
            if compressions>=self.options.max_compressions:
                raise AgentCoreError('上下文整理次数达到上限')
            compressions+=1
            prefix=context.model_copy(update={'turns':context.turns[:size]})
            result=await self._compress(client,journal,source=render_history(prefix),workspace=candidate,
                generation=generation,workspace_budget=workspace_budget,summary_limit=max(1,int(trajectory_budget*.7)),
                focus=focus,purpose=purpose,protected=protected)
            updated=context.model_copy(update={'summary':result.summary,'turns':context.turns[size:]})
            usage=await self.fifo_usage(request,updated,[*accepted,*pending,compression_notice()],generation,trajectory_budget,dynamic_context=dynamic_context)
            if usage.full:
                raise AgentCoreError('整理后仍无可继续执行的轨迹容量；不提交候选摘要')
            return result,size,updated

        def checkpoint(result,size):
            # 只覆盖继承的完整任务，绝不覆盖本轮工具对；恢复时按相同顺序消费前缀。
            return {'kind':'context_summary','text':result.summary,'covered_turns':size}

        async def commit_compaction(pending=()):
            nonlocal context,workspace,all_exchanges,accepted
            result,size,updated=await compact(workspace,'保留有效事实、来源、冲突和下一步。','context_compaction',pending=pending)
            notice=compression_notice()
            proposed=[*all_exchanges,checkpoint(result,size),notice]
            await journal.commit(workspace=result.workspace,exchanges=proposed)
            all_exchanges=proposed
            workspace=result.workspace
            context=updated
            accepted.append(notice)

        for round_number in range(1,self.options.max_rounds+1):
            usage=await self.fifo_usage(request,context,accepted,generation,trajectory_budget,dynamic_context=dynamic_context)
            if not temporary and usage.full:
                await commit_compaction()
            active_request=request.model_copy(update={'context':context})
            messages,shown=await pages.inject(self.build_messages(active_request,workspace=workspace,
                accepted=accepted,temporary=temporary,dynamic_context=dynamic_context))
            if request_guidance is not None:
                guidance=request_guidance.before_request(round_number)
                if inspect.isawaitable(guidance):
                    guidance=await guidance
                if isinstance(guidance,(list,tuple)):
                    messages.extend(guidance)
                elif guidance is not None:
                    messages.append(guidance)
            count=validate_count(await self.counter(messages,tools,generation))
            if count+generation.max_completion_tokens+self.options.management_reserve_tokens>self.settings.context_window_tokens:
                raise AgentCoreError('当前上下文与预留容量超过上限')
            on_tool_delta=None
            if output_observer is not None:
                await output_observer.begin()
                suppress_preview=False
                if _should_suppress_preview is not None:
                    raw_suppress=_should_suppress_preview()
                    if inspect.isawaitable(raw_suppress):
                        raw_suppress=await raw_suppress
                    suppress_preview=bool(raw_suppress)
                if not suppress_preview:
                    on_tool_delta=output_observer.on_delta
            response=await self._invoke(client,journal,messages,tools,generation,'main',
                on_tool_delta=on_tool_delta)
            if getattr(journal, 'control', None):
                journal.control.checkpoint()
            pages.consume(shown,finish_reason=response.finish_reason)
            if journal.status!='generating':
                raise AgentCoreError('任务已结束，丢弃迟到业务动作')
            try:
                # 附带说明不否定原生调用；原始生成已留审计，后续只提交规范化工具对。
                if response.assistant_message.get('refusal'):
                    raise ModelActionRejected('本轮响应包含拒绝标记，工具未执行。',
                        '核对任务能否在授权和工具边界内完成；不能完成时通过最终输出工具说明限制，不绕过拒绝。')
                if response.finish_reason not in ('stop','tool_calls'):
                    raise ModelActionRejected('本轮生成未完整结束，工具未执行。',
                        '缩短本次参数，重新提交一个完整调用，不从未完成的调用推断结果。')
                if not response.tool_calls:
                    raise ModelActionRejected('本轮没有原生工具调用，未执行任何动作。',
                        '通过当前提供的原生函数机制提交一个调用；普通说明、工具名文字或代码块不能代替调用。')
                if len(response.tool_calls)!=1:
                    raise ModelActionRejected('本轮同时提交多个工具调用，所有调用均未执行。',
                        '只选择当前最必要的一个调用，收到真实结果后再决定下一步。')
                call=response.tool_calls[0]
                if not re.fullmatch(r'[A-Za-z0-9_-]{1,256}',call.call_id) or call.call_id in seen:
                    raise ModelActionRejected('本轮调用无法与工具回执唯一配对，工具未执行。',
                        '通过原生函数机制重新生成一个调用，使用新的有效调用标识，不复制历史调用。')
                seen.add(call.call_id)
                arguments,candidate=self.registry.prepare(call.name,call.arguments,workspace)
            except (ValueError,TypeError) as error:
                if output_observer is not None:await output_observer.interrupt()
                errors+=1
                # 完整错误响应仅在私有生成；不给模型回显无效正文或参数。
                location='、'.join('.'.join(map(str,e['loc'])) for e in error.errors()[:5]) if isinstance(error,ValidationError) else ''
                if isinstance(error,ModelActionRejected):
                    reason,action=error.reason,error.required_action
                else:
                    # 未分类异常不泄露原文；具体业务校验应在产生处提供定向反馈。
                    reason='本次动作未通过调用前校验，未提交修改。'
                    action='依据当前工具的字段说明和最新工作区选择合法动作；无法确定时说明限制，不猜测调用结果。'
                if len(response.tool_calls)==1 and response.tool_calls[0].name in self.registry.entries:
                    reason='工具 '+response.tool_calls[0].name+'：'+reason
                temporary.append(build_system_guidence_message(kind='output_error',reason=reason+' 本次动作未提交。',
                    required_action=action+
                        ('\n'+tool_tag_section(self.tool_call_template) if self.tool_call_template else '')))
                if len(response.tool_calls) == 1:
                    hint = repeated_failure(response.tool_calls[0].name, getattr(error, 'reason_code', None) or reason)
                    if hint:
                        temporary.append(hint)
                rejected_audit = {'event': 'rejected', 'error_type': type(error).__name__, 'fields': location}
                if len(response.tool_calls) == 1:
                    rejected_audit['tool'] = response.tool_calls[0].name
                journal.audit.append(rejected_audit)
                if errors>=self.options.max_consecutive_errors:
                    raise AgentCoreError('连续工具校验失败达到上限')
                continue

            # 待执行调用也占容量；管理先于外部副作用，整理后重新基于权威工作区预演。
            pending=[{'role':'assistant','content':None,'tool_calls':[{'id':call.call_id,'type':'function',
                'function':{'name':call.name,'arguments':render_json(arguments.model_dump(mode='json'))}}]}]
            pending_usage=await self.fifo_usage(request,context,[*accepted,*pending],generation,trajectory_budget)
            if pending_usage.full and call.name!='compact_context':
                await commit_compaction(pending)
                arguments,candidate=self.registry.prepare(call.name,call.arguments,workspace)
            try:
                summary_result=None
                summary_size=0
                summary_context=None
                workspace_feedback=None
                workspace_guidance=None
                if call.name=='compact_context':
                    summary_result,summary_size,summary_context=await compact(candidate,arguments.focus,'context_compaction',pending=pending)
                    candidate=summary_result.workspace
                elif self.include_workspace or call.name in WORKSPACE_TOOLS:
                    prospective=validate_count(await self.counter([{'role':'user','content':render_workspace_section(candidate)}],[],generation))
                    if call.name in WORKSPACE_TOOLS:
                        full=prospective>=workspace_budget
                        final_tokens=prospective
                        if full:
                            if compressions>=self.options.max_compressions:
                                raise AgentCoreError('上下文整理次数达到上限')
                            compressions+=1
                            pending=freeze_edit(workspace,candidate,call.name,arguments)
                            compressed=await self._compress_workspace(client,journal,workspace=workspace,generation=generation,
                                token_budget=workspace_budget,protected=pending.protected,reserved_path=pending.reserved_path)
                            try:
                                candidate=apply_pending(compressed,pending)
                            except (ValueError,TypeError,KeyError):
                                # 这里只做纯副本重放；已知无法应用不代表外部执行或提交状态不明。
                                raise WorkspaceEditRejected('整理后无法应用原操作，候选未提交',
                                    reason='整理后的工作区无法应用原编辑，本次修改未提交，旧工作区保持不变。',
                                    required_action='依据最新工作区重新选择有效路径和值，必要时缩小本次修改，不假定原修改已生效。') from None
                            final_tokens=validate_count(await self.counter([{'role':'user','content':render_workspace_section(candidate)}],[],generation))
                            if final_tokens*5>=workspace_budget*4:
                                raise WorkspaceEditRejected('整理后应用本次操作仍未低于80%，不提交修改',
                                    reason='整理后应用本次编辑仍未低于80%容量目标，修改未提交，旧工作区保持不变。',
                                    required_action='缩小本次新增或替换内容，或先精简已有重复信息，再提交修改。')
                        usage=f'{final_tokens}/{workspace_budget} token（{final_tokens/workspace_budget:.1%}）'
                        workspace_feedback='工作区修改成功。当前使用量：'+usage+'。'
                        if full or final_tokens*5>workspace_budget*4:
                            workspace_guidance=build_system_guidence_message(kind='context_capacity',
                                reason=('已先整理旧副本再应用本次修改，最终低于80%。' if full else '工作区使用率超过80%。')+'当前使用量：'+usage,
                                required_action=('依据最新工作区继续任务，不重放本次操作。' if full else
                                    '优先通过工作区工具主动整理至低于80%，整理期间暂停业务探索。'))
                    elif prospective>=workspace_budget:
                        candidate=await self._compress_workspace(client,journal,workspace=candidate,generation=generation,
                            token_budget=workspace_budget)
            except WorkspaceEditRejected as error:
                # 只有纯副本整理/重放的确定拒绝可纠错；分词、网络、落盘及未知回执仍上抛。
                if output_observer is not None:await output_observer.interrupt()
                errors+=1
                temporary.append(build_system_guidence_message(kind='output_error',
                    reason=error.reason or '工作区整理未能完成，本次修改未提交，旧工作区保持不变。',
                    required_action=error.required_action or '缩小本次修改或先精简已有重复内容；不要假定失败修改已生效。'))
                hint = repeated_failure(call.name, error.reason)
                if hint:
                    temporary.append(hint)
                journal.audit.append({'event':'rejected','tool':call.name,'code':'workspace_edit_rejected'})
                if errors>=self.options.max_consecutive_errors:
                    raise AgentCoreError('连续工具校验失败达到上限')
                continue
            # 执行或提交故障直接停止，不当作模型参数错误反复调用外部服务。
            control = getattr(journal, 'control', None)
            if control:
                control.before_tool(final=self.registry.entries[call.name].output_kind == 'final')
            try:
                # 在单次工具执行边界内绑定运行时上下文，供组合工具读取当前任务的 core/journal/thinking_effort。
                with bind_tool_runtime(ToolRuntimeContext(core=self, journal=journal, thinking_effort=request.thinking_effort)):
                    execution = await self.registry.execute(
                        call.name,
                        arguments,
                        publish_progress=publish_progress,
                        call_id=call.call_id,
                        hook_context=ToolHookContext(
                            record_generation=journal.record_payload,
                            workspace_feedback=workspace_feedback,
                            compacted_turns=summary_size if summary_result is not None else None,
                        ),
                        task_cache=task_cache,
                        session_cache=session_cache,
                    )
                result=execution.result
                if execution.output is not None:
                    # 钩子只替换输出正文，不修改已经执行的动作参数或工作区候选。
                    # 正常提交同时保存转换后的调用历史与答案；原生调用仍在私有生成审计中。
                    arguments=type(arguments).model_validate({**arguments.model_dump(),
                        'content':execution.output})
                pages.validate(call.call_id,result)
            except asyncio.CancelledError:
                journal.audit.append({'event':'execution_cancelled','tool':call.name})
                raise
            except (AgentDependencyError, PermissionError):
                journal.audit.append({'event':'dependency_failed','tool':call.name})
                raise
            except BaseException:
                journal.audit.append({'event':'execution_unknown','tool':call.name})
                raise
            if result.status=='failed' and result.failure_mode=='dependency':
                journal.audit.append({'event':'dependency_failed','tool':call.name})
                raise AgentCoreError('宿主权限或执行生命周期失效，已停止')
            if result.status=='unknown':
                journal.audit.append({'event':'execution_unknown','tool':call.name})
                raise AgentCoreError('工具执行结果不确定；已停止且不自动重放')
            if workspace_feedback and result.status=='succeeded':
                result=result.model_copy(update={'tool_result':{**result.tool_result,'workspace_feedback':workspace_feedback}})
            assistant={'role':'assistant','content':None,'tool_calls':[{'id':call.call_id,'type':'function',
                'function':{'name':call.name,'arguments':render_json(arguments.model_dump(mode='json'))}}]}
            receipt={'role':'tool','tool_call_id':call.call_id,'content':render_tool_receipt(result)}
            pair=[assistant,receipt]
            guidance=[{**item.message,'source':item.source} for item in result.system_guidence]
            if result.status=='failed':
                if control:
                    control.finishing = False
                if output_observer is not None:await output_observer.interrupt()
                if result.tool_result.get('code') == INBOX_PRE_REPLY_INTERRUPT_CODE:
                    # 信箱发前拦截使用独立打断上限，不计入连续校验失败，也不触发重复失败提醒。
                    temporary.extend([*pair,*[dict(item.message) for item in result.system_guidence]])
                    journal.audit.append({'event':'inbox_pre_reply_interrupt','tool':call.name,'code':INBOX_PRE_REPLY_INTERRUPT_CODE})
                    continue
                cause = result.tool_result.get('code') or result.tool_result.get('reason')
                hint = repeated_failure(call.name, cause if isinstance(cause, str) else receipt['content'])
                if result.failure_mode == 'failed':
                    # 执行失败是已确认的事实，保留回执供模型诚实说明；不接受候选工作区或成功回调。
                    proposed = [*all_exchanges, *pair, *guidance]
                    await journal.commit(workspace=workspace, exchanges=proposed)
                    journal.audit.append({'event':'tool_failed','tool':call.name,'code':result.tool_result.get('code')})
                    all_exchanges = proposed
                    accepted.extend([*pair, *guidance])
                    temporary.clear()
                    if hint:
                        temporary.append(hint)
                    errors = 0
                    continue
                errors+=1
                # 具体原因和修复动作由工具错误分支提供，不能再用“检查参数”覆盖。
                temporary.extend([*pair,*[dict(item.message) for item in result.system_guidence]])
                if hint:
                    temporary.append(hint)
                journal.audit.append({'event':'rejected','tool':call.name,'code':result.tool_result.get('code')})
                if errors>=self.options.max_consecutive_errors:raise AgentCoreError('连续工具校验失败达到上限')
                continue
            if workspace_guidance:
                guidance.append({**workspace_guidance,'source':'workspace'})
            accepted_action=[*pair,*guidance]
            proposed=[*all_exchanges,*accepted_action]
            if summary_result:
                proposed.append(checkpoint(summary_result,summary_size))
            output_kind=self.registry.entries[call.name].output_kind
            is_output=output_kind is not None
            delivery_condition=self.registry.entries[call.name].deliver_output
            should_deliver=delivery_condition(arguments) if delivery_condition is not None else is_output
            if type(should_deliver) is not bool:raise ValueError('输出交付条件必须返回布尔值')
            final=output_kind=='final'
            output=arguments.content if is_output else None
            # 提交异常属于状态不明或依赖故障，不能按参数纠错重试。
            output_id=await output_observer.prepare_commit(call,output) if is_output and output_observer is not None else None
            await journal.commit(workspace=candidate,exchanges=proposed,output=output,final=final,
                **({'output_id':output_id} if output_id is not None else {}),
                **({'tool_results': {call.call_id: {'name':call.name, 'result':result.tool_result}}}
                   if self.registry.entries[call.name].persist_result else {}))
            # 阅读位置与展示只在权威提交成功后生效；数据库错误不会提前推进游标。
            if execution.after_commit is not None:
                # 外部交付必须在权威检查点提交后进行；同步页面游标仍沿用原有回调。
                from inspect import isawaitable
                committed=execution.after_commit()
                if isawaitable(committed):await committed
            failures.success(call.name)
            pages.register(call.call_id,result,tool_name=call.name)
            journal.audit.append({'event':'accepted','tool':call.name})
            all_exchanges=proposed
            workspace=candidate
            temporary.clear()
            errors=0
            if summary_result:
                context=summary_context
            accepted.extend(accepted_action)
            delivery_error=None
            if is_output:
                if not final:
                    intermediate.append(output)
                if should_deliver and (publish is not None or output_observer is not None):
                    try:
                        if output_observer is not None:
                            await output_observer.complete(output)
                        else:await publish('final' if final else 'intermediate',output)
                    except Exception as error:
                        delivery_error=type(error).__name__
                        journal.audit.append({'event':'delivery_failed','error_type':delivery_error})
                        if not final:
                            raise AgentCoreError('阶段输出已保存，但交付失败；停止重复执行') from None
                if request_guidance is not None and delivery_error is None:
                    # 无交付回调的内部调用以权威提交为交付；失败与取消不通知策略。
                    request_guidance.after_output(output_kind)
            if final:
                return AgentResult(answer=output,workspace=workspace,intermediate=intermediate,
                    rounds=round_number,delivery_error_type=delivery_error)
            # 成功动作已经落盘，后续容量故障只停止，不回滚或重放。提示本身也计入容量。
            base=list(accepted)
            usage=await self.fifo_usage(request,context,base,generation,trajectory_budget)
            if usage.warning:
                for _ in range(4):
                    notice=capacity_guidance(usage)
                    candidate=[*base,notice]
                    checked=await self.fifo_usage(request,context,candidate,generation,trajectory_budget)
                    if (checked.full,checked.prefix_count)==(usage.full,usage.prefix_count):break
                    usage=checked
                else:raise AgentCoreError('轨迹容量提示无法稳定；已保存成功操作并停止')
                proposed=[*all_exchanges,notice]
                await journal.commit(workspace=workspace,exchanges=proposed)
                all_exchanges=proposed
                accepted=candidate
                if checked.tokens>=checked.budget:
                    await commit_compaction()
        raise AgentCoreError('智能体工具轮数达到上限')
