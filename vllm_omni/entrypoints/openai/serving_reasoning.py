# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared stage-aware reasoning helpers and OpenAI/Anthropic adapters."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextvars import ContextVar
from typing import TypedDict, cast

from fastapi import Request
from vllm.config.structured_outputs import StructuredOutputsConfig as VllmStructuredOutputsConfig
from vllm.engine.protocol import EngineClient, StreamingInput
from vllm.entrypoints.anthropic.serving import AnthropicServingMessages
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.openai.responses.context import ConversationContext
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest, ResponsesResponse, StreamingResponsesResponse
from vllm.entrypoints.openai.responses.serving import OpenAIServingResponses
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.utils.request_logger import RequestLogger
from vllm.inputs import PromptType
from vllm.inputs.engine import EmbedsInput, EncoderDecoderInput, MultiModalInput, TokensInput
from vllm.lora.request import LoRARequest
from vllm.outputs import RequestOutput
from vllm.parser.abstract_parser import Parser
from vllm.reasoning import ReasoningParser, ReasoningParserManager
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.renderers.params import TokenizeParams
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.kv_hints.protocol import KvHintsEnvelope

from vllm_omni.config.omni_config import BaseVllmOmniStageConfig

_RESPONSES_TEMPLATE_KWARGS: ContextVar[dict[str, object] | None] = ContextVar(
    "_omni_responses_template_kwargs",
    default=None,
)


class EngineReasoningKwargs(TypedDict, total=False):
    reasoning_ended: bool | None
    reasoning_parser_kwargs: dict[str, object] | None
    stage_reasoning_parser_kwargs: dict[int, dict[str, object]] | None


def stage_reasoning_parser_name(stage_configs: object, stage_id: int) -> str | None:
    """Return the configured reasoning parser name for ``stage_id``, or ``None``."""
    if not isinstance(stage_id, int) or isinstance(stage_id, bool):
        return None
    if not isinstance(stage_configs, Sequence) or not 0 <= stage_id < len(stage_configs):
        return None
    stage_cfg = stage_configs[stage_id]
    if isinstance(stage_cfg, Mapping):
        soc = stage_cfg.get("structured_outputs_config")
        if soc is None:
            engine_args = stage_cfg.get("engine_args")
            soc = engine_args.get("structured_outputs_config") if isinstance(engine_args, Mapping) else None
    else:
        soc = getattr(stage_cfg, "structured_outputs_config", None)
        if soc is None:
            engine_args = getattr(stage_cfg, "engine_args", None)
            soc = getattr(engine_args, "structured_outputs_config", None)
    if isinstance(soc, VllmStructuredOutputsConfig):
        return soc.reasoning_parser
    if isinstance(soc, Mapping) and isinstance(soc.get("reasoning_parser"), str):
        return soc["reasoning_parser"]
    if isinstance(stage_cfg, BaseVllmOmniStageConfig):
        return ""
    return None


def extract_prompt_token_ids(engine_prompt: object) -> Sequence[int] | None:
    """Return ``prompt_token_ids`` by identity when it is a non-string sequence."""
    if not isinstance(engine_prompt, Mapping):
        return None
    token_ids = engine_prompt.get("prompt_token_ids")
    if isinstance(token_ids, Sequence) and not isinstance(token_ids, (str, bytes)):
        return token_ids
    return None


def _pack_reasoning_parser_kwargs(
    raw_kwargs: dict[str, object] | None,
    *,
    resolve_chat_template_kwargs: Callable[[], dict[str, object]] | None = None,
    narrow_chat_template_kwargs: Callable[[dict[str, object]], dict[str, object]] | None = None,
) -> dict[str, object]:
    effective = (
        raw_kwargs
        if raw_kwargs is not None
        else (resolve_chat_template_kwargs() if resolve_chat_template_kwargs is not None else {})
    )
    narrowed = narrow_chat_template_kwargs(effective) if narrow_chat_template_kwargs is not None else effective
    return {"chat_template_kwargs": narrowed}


def resolve_engine_reasoning_kwargs(
    stage_configs: object,
    target_stage_id: int,
    frontend_parser_cls: type[ReasoningParser] | None,
    frontend_reasoning_parser: ReasoningParser | None,
    grammar_from_parser: bool,
    chat_template_kwargs: dict[str, object] | None,
    *,
    resolve_chat_template_kwargs: Callable[[], dict[str, object]] | None = None,
    narrow_chat_template_kwargs: Callable[[dict[str, object]], dict[str, object]] | None = None,
    get_prompt_token_ids: Callable[[], Sequence[int] | None] | None = None,
) -> EngineReasoningKwargs:
    """Resolve stage-aware ``reasoning_ended`` and ``reasoning_parser_kwargs``.

    Sets ``reasoning_ended`` to ``True`` when a parser-owned grammar takes
    precedence (``grammar_from_parser``), to ``False`` or ``True`` from the
    matching frontend parser against prompt tokens, or leaves it unset
    (omitted / ``None``) so an explicit stage-only or mismatched stage parser
    governs the boundary.
    """
    stage_parser_name = stage_reasoning_parser_name(stage_configs, target_stage_id)
    if stage_parser_name == "":
        return {"reasoning_ended": True} if grammar_from_parser else {}
    stage_differs = False
    if stage_parser_name:
        try:
            stage_cls = ReasoningParserManager.get_reasoning_parser(stage_parser_name)
        except KeyError:
            stage_cls = None
        stage_differs = frontend_parser_cls is None or stage_cls is not frontend_parser_cls
    if stage_differs:
        out: EngineReasoningKwargs = {
            "reasoning_parser_kwargs": _pack_reasoning_parser_kwargs(
                chat_template_kwargs,
                resolve_chat_template_kwargs=resolve_chat_template_kwargs,
                narrow_chat_template_kwargs=narrow_chat_template_kwargs,
            )
        }
        if grammar_from_parser:
            out["reasoning_ended"] = True
        return out
    if frontend_reasoning_parser is not None:
        out = {
            "reasoning_parser_kwargs": _pack_reasoning_parser_kwargs(
                chat_template_kwargs,
                resolve_chat_template_kwargs=resolve_chat_template_kwargs,
                narrow_chat_template_kwargs=narrow_chat_template_kwargs,
            )
        }
        if grammar_from_parser:
            out["reasoning_ended"] = True
        elif get_prompt_token_ids is not None:
            prompt_token_ids = get_prompt_token_ids()
            if prompt_token_ids is not None:
                out["reasoning_ended"] = frontend_reasoning_parser.is_reasoning_end(prompt_token_ids)
        return out
    return {"reasoning_ended": True} if grammar_from_parser else {}


def resolve_downstream_stage_reasoning_parser_kwargs(
    stage_configs: object,
    entry_stage_id: int,
    sampling_params_list: Sequence[object],
    frontend_reasoning_parser: ReasoningParser | None,
    chat_template_kwargs: dict[str, object] | None,
    *,
    resolve_chat_template_kwargs: Callable[[], dict[str, object]] | None = None,
    narrow_chat_template_kwargs: Callable[[dict[str, object]], dict[str, object]] | None = None,
) -> dict[int, dict[str, object]] | None:
    """Map downstream structured-output stage IDs to effective parser kwargs."""
    packed: dict[str, object] | None = None
    stage_kwargs: dict[int, dict[str, object]] = {}
    for stage_id, sp in enumerate(sampling_params_list):
        if stage_id == entry_stage_id or getattr(sp, "structured_outputs", None) is None:
            continue
        stage_parser_name = stage_reasoning_parser_name(stage_configs, stage_id)
        if stage_parser_name or (stage_parser_name is None and frontend_reasoning_parser is not None):
            if packed is None:
                packed = _pack_reasoning_parser_kwargs(
                    chat_template_kwargs,
                    resolve_chat_template_kwargs=resolve_chat_template_kwargs,
                    narrow_chat_template_kwargs=narrow_chat_template_kwargs,
                )
            stage_kwargs[stage_id] = dict(packed)
    return stage_kwargs or None


class _CompletionEngineClient:
    def __init__(self, engine_client: EngineClient) -> None:
        self._engine_client = engine_client

    def generate(
        self,
        prompt: EngineCoreRequest
        | PromptType
        | TokensInput
        | EmbedsInput
        | MultiModalInput
        | EncoderDecoderInput
        | AsyncGenerator[StreamingInput, None],
        sampling_params: SamplingParams,
        request_id: str,
        *,
        prompt_text: str | None = None,
        lora_request: LoRARequest | None = None,
        tokenization_kwargs: dict[str, object] | None = None,
        trace_headers: Mapping[str, str] | None = None,
        priority: int = 0,
        data_parallel_rank: int | None = None,
        session_id: str | None = None,
        kv_hints: KvHintsEnvelope | None = None,
        reasoning_ended: bool | None = None,
        reasoning_parser_kwargs: dict[str, object] | None = None,
    ) -> AsyncGenerator[RequestOutput, None]:
        effective_reasoning_ended = reasoning_ended
        if (
            effective_reasoning_ended is None
            and sampling_params is not None
            and getattr(sampling_params, "structured_outputs", None) is not None
        ):
            effective_reasoning_ended = True
        return self._engine_client.generate(
            prompt,
            sampling_params,
            request_id,
            prompt_text=prompt_text,
            lora_request=lora_request,
            tokenization_kwargs=tokenization_kwargs,
            trace_headers=trace_headers,
            priority=priority,
            data_parallel_rank=data_parallel_rank,
            session_id=session_id,
            kv_hints=kv_hints,
            reasoning_ended=effective_reasoning_ended,
            reasoning_parser_kwargs=reasoning_parser_kwargs,
        )

    def __getattr__(self, name: str) -> object:
        return getattr(self._engine_client, name)


class OmniOpenAIServingCompletion(OpenAIServingCompletion):
    """Force ``reasoning_ended=True`` on constrained raw completion requests."""

    def __init__(
        self,
        engine_client: EngineClient,
        models: OpenAIServingModels,
        *,
        online_renderer: OnlineRenderer,
        request_logger: RequestLogger | None,
        return_tokens_as_token_ids: bool = False,
        enable_prompt_tokens_details: bool = False,
        enable_force_include_usage: bool = False,
        enable_log_outputs: bool = False,
        enable_log_deltas: bool = True,
        enable_per_request_metrics: bool = False,
    ) -> None:
        super().__init__(
            engine_client=cast(EngineClient, _CompletionEngineClient(engine_client)),
            models=models,
            online_renderer=online_renderer,
            request_logger=request_logger,
            return_tokens_as_token_ids=return_tokens_as_token_ids,
            enable_prompt_tokens_details=enable_prompt_tokens_details,
            enable_force_include_usage=enable_force_include_usage,
            enable_log_outputs=enable_log_outputs,
            enable_log_deltas=enable_log_deltas,
            enable_per_request_metrics=enable_per_request_metrics,
        )


class OmniAnthropicServingMessages(AnthropicServingMessages):
    """Apply stage-aware reasoning resolution to Anthropic Messages requests."""

    def _engine_reasoning_kwargs(
        self,
        request: ChatCompletionRequest,
        parser: Parser | None,
        chat_template_kwargs: dict[str, object],
        prompt_token_ids: list[int] | None,
    ) -> dict[str, object]:
        frontend_parser_cls = self.parser_cls.reasoning_parser_cls if self.parser_cls is not None else None
        frontend_reasoning_parser = parser.reasoning_parser if parser is not None else None
        resolved = resolve_engine_reasoning_kwargs(
            getattr(self.engine_client, "stage_configs", None),
            0,
            frontend_parser_cls,
            frontend_reasoning_parser,
            bool(getattr(request, "_grammar_from_parser", False)),
            chat_template_kwargs,
            narrow_chat_template_kwargs=self._engine_chat_template_kwargs,
            get_prompt_token_ids=lambda: prompt_token_ids,
        )
        return {
            "reasoning_ended": resolved.get("reasoning_ended"),
            "reasoning_parser_kwargs": resolved.get("reasoning_parser_kwargs"),
        }


class OmniOpenAIServingResponses(OpenAIServingResponses):
    """Propagate effective template kwargs and stage-aware reasoning to Responses."""

    async def create_responses(
        self,
        request: ResponsesRequest,
        raw_request: Request | None = None,
    ) -> AsyncGenerator[StreamingResponsesResponse, None] | ResponsesResponse | ErrorResponse:
        token = _RESPONSES_TEMPLATE_KWARGS.set(None)
        try:
            return await super().create_responses(request, raw_request)
        finally:
            _RESPONSES_TEMPLATE_KWARGS.reset(token)

    def _effective_chat_template_kwargs(self, request: ResponsesRequest) -> dict[str, object]:
        kwargs = super()._effective_chat_template_kwargs(request)
        _RESPONSES_TEMPLATE_KWARGS.set(kwargs)
        return kwargs

    def _generate_with_builtin_tools(
        self,
        request_id: str,
        engine_input: TokensInput | EmbedsInput | MultiModalInput | EncoderDecoderInput,
        sampling_params: SamplingParams,
        context: ConversationContext,
        tok_params: TokenizeParams | None = None,
        lora_request: LoRARequest | None = None,
        priority: int = 0,
        trace_headers: Mapping[str, str] | None = None,
        session_id: str | None = None,
        data_parallel_rank: int | None = None,
        reasoning_parser_kwargs: dict[str, object] | None = None,
        reasoning_ended: bool | None = None,
        max_tool_calls: int | None = None,
    ) -> AsyncGenerator[ConversationContext, None]:
        template_kwargs = _RESPONSES_TEMPLATE_KWARGS.get()
        _RESPONSES_TEMPLATE_KWARGS.set(None)
        frontend_parser_cls = self.parser.reasoning_parser_cls if self.parser is not None else None
        frontend_reasoning_parser = (
            context.response_parser.reasoning_parser if context.response_parser is not None else None
        )
        raw_kwargs: dict[str, object] | None = template_kwargs
        if isinstance(reasoning_parser_kwargs, Mapping):
            maybe_kwargs = reasoning_parser_kwargs.get("chat_template_kwargs")
            if isinstance(maybe_kwargs, dict):
                raw_kwargs = maybe_kwargs
        resolved = resolve_engine_reasoning_kwargs(
            getattr(self.engine_client, "stage_configs", None),
            0,
            frontend_parser_cls,
            frontend_reasoning_parser,
            reasoning_ended is True,
            raw_kwargs,
            get_prompt_token_ids=None,
        )
        return super()._generate_with_builtin_tools(
            request_id=request_id,
            engine_input=engine_input,
            sampling_params=sampling_params,
            context=context,
            tok_params=tok_params,
            lora_request=lora_request,
            priority=priority,
            trace_headers=trace_headers,
            session_id=session_id,
            data_parallel_rank=data_parallel_rank,
            reasoning_parser_kwargs=resolved.get("reasoning_parser_kwargs"),
            reasoning_ended=resolved.get("reasoning_ended"),
            max_tool_calls=max_tool_calls,
        )
