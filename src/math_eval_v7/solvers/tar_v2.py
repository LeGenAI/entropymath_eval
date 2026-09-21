"""Audited native-tool/no-tool paired protocol. Legacy runs remain untouched."""
import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import re
import time

from ..tools.sandbox_python import SandboxPython
from ..utils.langsmith_trace import LangSmithTracer
from ..utils.transport_retry import response_error, retry_after, known_usage
from ..prompts.python_episode import SYSTEM_PYTHON_EPISODE, PYTHON_EPISODE_DESCRIPTION, FINAL_ANSWER_TURN

SYSTEM = (
    'Solve the mathematical problem accurately. Reason carefully and check your answer. '
    'Use only tools actually provided in this request, if useful. '
    'End with exactly one final integer inside \\boxed{}. '
    'For a multiple-choice question, that integer must be the choice index 1 through 5.'
)
PYTHON_TOOL = {'type': 'function', 'function': {
    'name': 'python',
    'description': ('Execute Python for mathematical computation or verification. Each call is stateless: '
                    'include all imports and definitions, and print the result. math, sympy and numpy '
                    'are available if installed. No network, workspace files, subprocesses, or credentials. '
                    'Check ok/error_type: an execution error is not a mathematical result.'),
    'parameters': {'type': 'object', 'properties': {'code': {'type': 'string'}},
                   'required': ['code'], 'additionalProperties': False},
}}


@dataclass(frozen=True)
class EvalConfig:
    model: str
    provider: str = 'friendli'
    provider_route: str | None = None
    base_url: str = 'https://api.friendli.ai/serverless/v1'
    api_key_env: str = 'FRIENDLI_API_KEY'
    reasoning_effort: str | None = None
    team_env: str = 'FRIENDLI_TEAM_ID'
    enable_thinking: bool | None = True
    preserve_thinking: bool = True
    temperature: float | None = None
    top_p: float | None = None
    total_output_tokens: int = 32768
    request_timeout: int = 300
    run_timeout: int = 1200
    max_calls: int = 6
    tool_timeout: int = 20
    require_tool: bool = False
    tool_choice_policy: str = 'required_until_success'
    final_answer_turn: bool = False
    final_answer_tool_policy: str = 'none'

    def __post_init__(self):
        endpoints = {
            'friendli': 'https://api.friendli.ai/serverless/v1',
            'openrouter': 'https://openrouter.ai/api/v1',
            'upstage': 'https://api.upstage.ai/v1',
            'infron': 'https://llm.onerouter.pro/v1',
        }
        key_names = {'friendli': ('FRIENDLI_API_KEY','FRIENDLIAI_API_KEY'),
                     'openrouter': ('OPENROUTER_API_KEY',),
                     'upstage': ('UPSTAGE_API_KEY',),
                     'infron': ('INFRON_API_KEY',)}
        if endpoints.get(self.provider) != self.base_url or self.api_key_env not in key_names.get(self.provider,()):
            raise ValueError('Provider, endpoint and credential name must match explicitly')
        if self.provider == 'openrouter' and (not isinstance(self.provider_route,str) or not self.provider_route.strip()):
            raise ValueError('OpenRouter requires an explicit provider route; no fallback')
        if self.provider == 'friendli' and self.provider_route is not None:
            raise ValueError('provider_route is only supported for OpenRouter')
        for key in ['total_output_tokens', 'request_timeout', 'run_timeout', 'max_calls', 'tool_timeout']:
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f'{key} must be a positive integer')
        if self.enable_thinking is not None and type(self.enable_thinking) is not bool:
            raise ValueError('enable_thinking must be boolean or null for provider default')
        if self.enable_thinking is None and (self.provider not in ('openrouter', 'infron') or self.reasoning_effort is not None):
            raise ValueError('Unspecified thinking requires OpenRouter/Infron and no reasoning effort')
        if self.final_answer_tool_policy not in ('none', 'omit_tools'):
            raise ValueError('Unsupported final_answer_tool_policy')
        for key in ['preserve_thinking', 'require_tool', 'final_answer_turn']:
            if type(getattr(self, key)) is not bool:
                raise ValueError(f'{key} must be boolean')
        if self.reasoning_effort not in (None, 'low', 'medium', 'high'):
            raise ValueError('reasoning_effort must be null, low, medium, or high')
        if self.tool_choice_policy not in ('required_until_success', 'auto'):
            raise ValueError('Unsupported tool_choice_policy')
        for key, high in [('temperature',2), ('top_p',1)]:
            value = getattr(self,key)
            if value is not None and (type(value) not in (float,int) or not 0<=value<=high):
                raise ValueError(f'{key} must be null or in 0..{high}')


def extract_answer(text):
    """No gold access. A non-integer box is an extraction failure, not a guess."""
    start = text.rfind('\\boxed{')
    if start < 0:
        return None
    start += len('\\boxed{')
    depth = 1
    end = start
    while end < len(text):
        if text[end] == '{':
            depth += 1
        elif text[end] == '}':
            depth -= 1
        if depth == 0:
            break
        end += 1
    if depth:
        return None
    answer = text[start:end].strip()
    wrapped = re.fullmatch(r'\\(?:text|mathrm)\{\s*([①②③④⑤]|[0-9]+)\s*\}', answer)
    if wrapped:
        answer = wrapped.group(1)
    if answer in list('①②③④⑤'):
        return '①②③④⑤'.index(answer)+1
    return int(answer) if re.fullmatch(r'[0-9]{1,3}', answer) else None


class FriendliClient:
    def __init__(self, config, key, team=None):
        from openai import OpenAI
        self.key = key
        self.client = OpenAI(api_key=key, base_url=config.base_url, max_retries=0,
                             default_headers={'X-Friendli-Team': team} if team else {})

    def complete(self, request):
        # No silent retries, fallback models, or parameter removal on 400 errors.
        response = self.client.chat.completions.create(**request).model_dump(mode='json')
        return json.loads(json.dumps(response).replace(self.key, '[REDACTED]'))


class OpenRouterClient(FriendliClient):
    def __init__(self, config, key):
        # Never send a Friendli team header to another provider.
        super().__init__(config,key)


class InfronClient(FriendliClient):
    """OpenAI-compatible Infron gateway client without provider-specific headers."""

    pass


class AuditedSolver:
    def __init__(self, config, client, tool=None, tracer=None, retry_policy=None, event_sink=None):
        self.config, self.client, self.tool = config, client, tool
        self.tracer = tracer or LangSmithTracer()
        self.retry_policy, self.event_sink = retry_policy, event_sink

    def _complete_with_retry(self, request, call_index, finalizing, episode, trace, start):
        """Re-send only the failed turn; never append errors/partial output to history."""
        policy = self.retry_policy
        failed_usage = {'prompt_tokens': 0, 'completion_tokens': 0}
        usage_complete = True
        base_tokens = request['max_tokens']
        response = None
        status = 'api_error'
        for attempt in range(policy.max_retries + 1):
            remaining_time = self.config.run_timeout - (time.monotonic() - start)
            remaining_tokens = base_tokens - failed_usage['completion_tokens']
            if remaining_time <= 0 or remaining_tokens <= 0:
                status = 'timeout' if remaining_time <= 0 else 'output_limit'
                break
            actual = copy.deepcopy(request)
            actual.update(timeout=min(self.config.request_timeout, remaining_time), max_tokens=remaining_tokens)
            entry = {'call_index':call_index, 'attempt_index':attempt, 'request':actual,
                     'phase':'final_answer' if finalizing else 'solve'}
            trace.append(entry)
            llm_run = episode.llm(actual, call_index, attempt_index=attempt)
            if llm_run is not None:
                entry['langsmith_run_id'] = str(llm_run.id)
            if self.event_sink:
                self.event_sink({'event':'request_started', 'entry':copy.deepcopy(entry)})
            hint = None
            before = time.monotonic()
            try:
                response = self.client.complete(actual)
                entry['response'] = response
                error = response_error(response)
                episode.end_llm(llm_run, response)
                code = error['status_code'] if error else None
                status = 'provider_error'
                usage = known_usage(response) if error else None
                if error:
                    entry['transport_error'] = error
            except Exception as exc:
                response = None
                code = getattr(exc, 'status_code', None)
                headers = getattr(getattr(exc, 'response', None), 'headers', {})
                hint = retry_after(headers.get('retry-after')) if hasattr(headers, 'get') else None
                # Allowlisted details only: no raw credentials, response headers or exception text.
                error = {'type':type(exc).__name__, 'status_code':code, 'retry_after_seconds':hint}
                entry['error'] = error
                episode.end(llm_run, {'error':error}, type(exc).__name__)
                status = 'api_error'
                # A transport-level 429 is a rejected request, unlike an error in a 200 body.
                usage = {'prompt_tokens':0, 'completion_tokens':0} if code == 429 else None
                entry['usage_basis'] = 'http_429_rejection' if code == 429 else 'unknown'
            entry['request_elapsed_sec'] = time.monotonic() - before
            if error:
                if usage is None:
                    usage_complete = False
                    entry['usage_unknown'] = True
                else:
                    for key in failed_usage:
                        failed_usage[key] += usage[key]
                    entry['failed_usage'] = usage
            remaining_time = self.config.run_timeout - (time.monotonic() - start)
            retry = bool(error and policy.eligible(code) and attempt < policy.max_retries)
            if remaining_time <= 0:
                status, retry = 'timeout', False
            if failed_usage['completion_tokens'] >= base_tokens:
                status, retry = 'output_limit', False
            delay = policy.delay(attempt, hint) if retry else 0
            if delay >= remaining_time and retry:
                retry = False
                entry['retry_deferred_reason'] = 'insufficient_episode_time'
            entry['retry_scheduled'] = retry
            wait_run = None
            if retry:
                entry['retry_delay_sec'] = delay
                wait_run = episode.retry_wait(call_index, attempt, code, delay)
            if self.event_sink:
                self.event_sink({'event':'request_finished', 'entry':copy.deepcopy(entry)})
            if not error:
                return response, None, failed_usage, usage_complete
            if not retry:
                break
            wait_start = time.monotonic()
            try:
                time.sleep(delay)
            finally:
                entry['retry_wait_elapsed_sec'] = time.monotonic() - wait_start
                episode.end(wait_run, {'delay_sec':delay, 'elapsed_sec':entry['retry_wait_elapsed_sec']})
            if self.event_sink:
                self.event_sink({'event':'retry_wait_finished', 'entry':copy.deepcopy(entry)})
        return response, status, failed_usage, usage_complete

    def solve(self, problem, protocol, *, trace_context=None):
        episode = self.tracer.episode(problem, protocol, self.config, trace_context)
        try:
            result = self._solve(problem, protocol, episode)
        except BaseException as exc:
            episode.finish(error=type(exc).__name__)
            raise
        tracing = episode.finish(result)
        if tracing['enabled']:
            result['langsmith'] = tracing
        return result

    def _solve(self, problem, protocol, episode):
        if protocol not in ('direct_v2', 'tar_v2', 'tar_python_v1'):
            raise ValueError('unknown protocol')
        cfg = self.config
        uses_tools = protocol != 'direct_v2'
        strict = protocol == 'tar_python_v1'
        system = SYSTEM_PYTHON_EPISODE if strict else SYSTEM
        tool_schema = copy.deepcopy(PYTHON_TOOL)
        if strict:
            tool_schema['function']['description'] = PYTHON_EPISODE_DESCRIPTION
            tool_schema['function']['parameters']['properties']['code']['description'] = (
                'Self-contained Python encoding relevant problem conditions and printing computed evidence; no hardcoded answer.')
        if uses_tools and self.tool is None:
            self.tool = SandboxPython(cfg.tool_timeout)
            self.tool.preflight()
        messages = [{'role':'system', 'content':system}, {'role':'user', 'content':problem}]
        trace, tool_results = [], []
        completion_tokens = prompt_tokens = 0
        final_answer = None
        status = 'call_limit'
        usage_complete = True
        start = time.monotonic()
        call_budget = cfg.max_calls + int(cfg.final_answer_turn) if uses_tools else 1
        for call_index in range(call_budget):
            finalizing = uses_tools and cfg.final_answer_turn and call_index == cfg.max_calls
            remaining = cfg.total_output_tokens-completion_tokens
            remaining_time = cfg.run_timeout-(time.monotonic()-start)
            if remaining <= 0:
                status = 'output_limit'
                break
            if remaining_time <= 0:
                status = 'timeout'
                break
            if finalizing:
                messages.append({'role': 'user', 'content': FINAL_ANSWER_TURN})
            request = {
                'model':cfg.model, 'messages':copy.deepcopy(messages), 'max_tokens':remaining,
                'timeout':min(cfg.request_timeout, remaining_time),
            }
            if cfg.provider in ('openrouter', 'friendli'):
                request['extra_body'] = {'parse_reasoning':True, 'include_reasoning':True,
                                        'chat_template_kwargs':{'enable_thinking':cfg.enable_thinking,
                                                                'preserve_thinking':cfg.preserve_thinking}}
            if cfg.provider == 'openrouter':
                request['extra_body'] = {
                    'provider': {'only':[cfg.provider_route], 'allow_fallbacks':False,
                                 'require_parameters':True},
                }
                if cfg.enable_thinking is not None:
                    request['extra_body']['reasoning'] = {'enabled':cfg.enable_thinking, 'exclude':False}
                if cfg.reasoning_effort is not None:
                    request['extra_body']['reasoning']['effort'] = cfg.reasoning_effort
            if cfg.temperature is not None:
                request['temperature'] = cfg.temperature
            if cfg.top_p is not None:
                request['top_p'] = cfg.top_p
            if uses_tools:
                required = (not any(t['result'].get('ok') for t in tool_results) if strict
                            else cfg.require_tool and not tool_results)
                if cfg.tool_choice_policy == 'auto':
                    required = False  # Explicit provider constraint; final evidence gate is unchanged.
                request.update(tools=[tool_schema], tool_choice='required' if required else 'auto')
                if finalizing:
                    request['tool_choice'] = 'none'
                    if cfg.final_answer_tool_policy == 'omit_tools':
                        request.pop('tools')
                        request.pop('tool_choice')
            if self.retry_policy is not None:
                response, failure, failed_usage, transport_known = self._complete_with_retry(
                    request, call_index, finalizing, episode, trace, start)
                completion_tokens += failed_usage['completion_tokens']
                prompt_tokens += failed_usage['prompt_tokens']
                usage_complete = usage_complete and transport_known
                if failure:
                    status = failure
                    break
            else:
                response = None
            entry = {'call_index':call_index, 'request':copy.deepcopy(request),
                     'phase': 'final_answer' if finalizing else 'solve'}
            if self.retry_policy is None:
                trace.append(entry)
                llm_run = episode.llm(request, call_index)
                if llm_run is not None:
                    entry['langsmith_run_id'] = str(llm_run.id)
                try:
                    response = self.client.complete(request)
                except Exception as exc:
                    episode.end(llm_run, {}, type(exc).__name__)
                    entry['error'] = {'type':type(exc).__name__, 'status_code':getattr(exc,'status_code',None)}
                    status = 'timeout' if time.monotonic() - start >= cfg.run_timeout else 'api_error'
                    usage_complete = False
                    break
                episode.end_llm(llm_run, response)
                entry['response'] = response
            # Error envelopes can have choices=null. Classify before shape validation.
            envelope_error = response_error(response)
            if envelope_error:
                usage = known_usage(response)
                if usage:
                    completion_tokens += usage['completion_tokens']
                    prompt_tokens += usage['prompt_tokens']
                else:
                    usage_complete = False
                status = 'provider_error'
                break
            if (not isinstance(response, dict) or not isinstance(response.get('choices'), list)
                    or not response['choices'] or not isinstance(response['choices'][0], dict)
                    or not isinstance(response.get('usage', {}), dict)):
                status = 'response_protocol_error'
                usage_complete = False
                break
            choice = (response.get('choices') or [{}])[0]
            provider_error = bool(response.get('error') or choice.get('error')
                                  or choice.get('finish_reason') == 'error')
            usage = response.get('usage') or {}
            if any(type(usage.get(k)) is not int or usage[k] < 0 for k in ['completion_tokens','prompt_tokens']):
                status = 'provider_error' if provider_error else 'missing_usage'
                usage_complete = False
                break  # Cannot enforce the shared budget without reliable usage.
            completion_tokens += usage['completion_tokens']
            prompt_tokens += usage['prompt_tokens']
            # HTTP transport timeouts are not an episode wall-clock deadline.
            # Keep late raw responses/usage, but never accept or execute them.
            if time.monotonic() - start >= cfg.run_timeout:
                status = 'timeout'
                break
            if provider_error:
                status = 'provider_error'
                break  # HTTP 200 can still carry a provider/network failure.
            finish = choice.get('finish_reason')
            if finish == 'length' or completion_tokens > cfg.total_output_tokens:
                status = 'output_limit'
                break
            message = choice.get('message') or {}
            if not isinstance(message, dict):
                status = 'response_protocol_error'
                break
            calls = message.get('tool_calls') or []
            if calls:
                if not isinstance(calls, list):
                    status = 'tool_protocol_error'
                    break
                call_ids = [c.get('id') for c in calls if isinstance(c,dict)]
                if (not uses_tools or finalizing or finish != 'tool_calls' or len(calls) > 4
                        or len(call_ids)!=len(calls)
                        or any(not isinstance(cid,str) or not cid for cid in call_ids)
                        or len(set(call_ids))!=len(calls)):
                    status = 'tool_protocol_error'
                    break
                assistant = {k:message[k] for k in ['role','content','tool_calls','reasoning_content',
                                                   'reasoning','reasoning_details'] if k in message}
                assistant['role'] = 'assistant'
                messages.append(assistant)
                for call in calls:
                    function = call.get('function') or {}
                    tool_run = None
                    try:
                        if not isinstance(function, dict):
                            raise ValueError('invalid function object')
                        args = json.loads(function.get('arguments',''))
                        if function.get('name') != 'python' or not isinstance(args,dict) or set(args) != {'code'}:
                            raise ValueError('invalid python arguments')
                        tool_run = episode.tool(args['code'], call_index, call.get('id'))
                        remaining_time = cfg.run_timeout - (time.monotonic() - start)
                        if remaining_time <= 0:
                            result = {'ok': False, 'error_type': 'EpisodeTimeout', 'error': 'Episode deadline reached before execution'}
                        else:
                            old_timeout = getattr(self.tool, 'timeout', None)
                            try:
                                if old_timeout is not None:
                                    self.tool.timeout = min(old_timeout, remaining_time)
                                result = self.tool.run(args['code'])
                            finally:
                                if old_timeout is not None:
                                    self.tool.timeout = old_timeout
                    except (ValueError, TypeError) as exc:
                        if tool_run is None:
                            tool_run = episode.invalid_tool(function, call_index, call.get('id'))
                        result = {'ok':False,'error_type':'InvalidToolCall','error':str(exc)[:1000]}
                    except BaseException as exc:
                        episode.end(tool_run, {}, type(exc).__name__)
                        raise
                    episode.end(tool_run, result, None if result.get('ok') else result.get('error_type', 'tool_error'))
                    tool_results.append({'call_index':call_index, 'tool_call_id':call.get('id'), 'result':result})
                    messages.append({'role':'tool','tool_call_id':call.get('id'), 'content':json.dumps(result)})
                    if self.event_sink:
                        self.event_sink({'event':'tool_finished', 'call_index':call_index,
                                         'tool_result':copy.deepcopy(tool_results[-1])})
                    if time.monotonic() - start >= cfg.run_timeout:
                        status = 'timeout'
                        break
                if status == 'timeout':
                    break
                continue
            if finish != 'stop':
                status = 'provider_termination'
                break
            if strict and not any(t['result'].get('ok') for t in tool_results):
                final_answer = extract_answer(message.get('content') or '')
                status = 'required_tool_missing'
                break
            if cfg.require_tool and protocol == 'tar_v2' and not tool_results:
                status = 'required_tool_missing'
                break
            final_answer = extract_answer(message.get('content') or '')
            status = 'answered' if final_answer is not None else 'extraction_failure'
            break
        return {
            'schema_version':2, 'solver_protocol':protocol,
            'runtime_revision':'turn_retry_v1' if self.retry_policy else 'stable_fifo_v2', 'problem':problem,
            'status':status, 'final_answer':final_answer, 'answer_present':final_answer is not None,
            'token_usage':{'prompt_tokens':prompt_tokens, 'completion_tokens':completion_tokens},
            'usage_complete':usage_complete,
            'tool_call_count':len(tool_results), 'tool_error_count':sum(not t['result']['ok'] for t in tool_results),
            'python_execution_success':any(t['result'].get('ok') for t in tool_results),
            'verification_review':'pending' if strict else 'not_required_by_protocol',
            'elapsed_time_sec':time.monotonic()-start, 'requests':trace, 'tool_results':tool_results,
            'config':asdict(cfg),
            'transport_retry_policy':asdict(self.retry_policy) if self.retry_policy else None,
            'budget_verified':usage_complete,
            'transport_retry_count':sum(e.get('attempt_index', 0) > 0 for e in trace),
            'retry_wait_sec':sum(e.get('retry_wait_elapsed_sec', 0) for e in trace),
            'api_elapsed_sec':sum(e.get('request_elapsed_sec', 0) for e in trace) if self.retry_policy else None,
            'prompt_sha256':hashlib.sha256((system+'\n'+problem).encode()).hexdigest(),
            'final_answer_instruction_sha256': (hashlib.sha256(FINAL_ANSWER_TURN.encode()).hexdigest()
                                                if cfg.final_answer_turn and uses_tools else None),
        }
