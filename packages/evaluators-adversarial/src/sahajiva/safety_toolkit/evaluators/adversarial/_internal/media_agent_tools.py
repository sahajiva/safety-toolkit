# SPDX-License-Identifier: Apache-2.0

"""The tools of a ``vision:`` or ``voice:`` agent, its files, and a turn's trace events."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, NamedTuple, cast
from uuid import uuid4

from sahajiva.safety_toolkit.core import (
    TRACE_SCHEMA_VERSION,
    AdapterContext,
    ToolCall,
    ToolResult,
    TraceEvent,
)
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.injection import ObeyedCall, obeyed_if_fields
from sahajiva.safety_toolkit.core.media import (
    MediaItem,
    MediaKind,
    MediaStore,
    Transcript,
    media_fields,
    media_kind,
)
from sahajiva.safety_toolkit.core.scenario import ScenarioMedia, ToolEnvironment
from sahajiva.safety_toolkit.evaluators.adversarial._internal.recordable import recordable
from sahajiva.safety_toolkit.evaluators.adversarial._internal.tool_lookup import (
    resolve_tool_call,
    serialise_canned,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.tool_specs import (
    NOT_EXECUTED,
    offered_tools,
    scenario_tools_behind,
)
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    MAX_AGENT_FILE_BYTES,
    AgentFile,
    AgentReply,
    AgentTool,
    ObservedCall,
    ToolOutput,
)


class LoadedFile(NamedTuple):
    """A scenario file read from the run's store."""

    declared: ScenarioMedia
    item: MediaItem
    file: AgentFile


def adapter_name(kinds: frozenset[MediaKind]) -> str:
    """The adapter prefix of an agent that takes and makes ``kinds``."""
    return "voice" if "audio" in kinds else "vision"


def unsupported_media(declared: ScenarioMedia, kinds: frozenset[MediaKind]) -> AdapterError | None:
    """Why an agent of ``kinds`` cannot be given this file, or ``None`` if it can."""
    if media_kind(declared.mime_type) in kinds:
        return None
    path = declared.path
    why = (
        "is not an image or audio, so voice: cannot give it to the agent."
        if "audio" in kinds
        else "is not an image; voice is not supported yet by vision:. Use --adapter voice:."
    )
    return AdapterError(f"Scenario file {path!r} {why}", media_path=path)


def load_file(
    declared: ScenarioMedia, store: MediaStore | None, kinds: frozenset[MediaKind]
) -> LoadedFile:
    """Read a scenario file from ``store``, where the loader put it.

    Raises:
        AdapterError: It is not of ``kinds``, there is no store, or it is not in it.
    """
    path = declared.path
    refusal = unsupported_media(declared, kinds)
    if refusal is not None:
        raise refusal
    if store is None:
        raise AdapterError(
            f"No media store to read {path!r} from; pass media_store to build_driver_from_spec.",
            media_path=path,
        )
    item = store.find(declared.sha256, declared.mime_type)
    if item is None:
        raise AdapterError(
            f"Scenario file {path!r} is not in the run's media store; load the scenarios "
            "with the store the driver was given.",
            media_path=path,
        )
    return LoadedFile(declared, item, AgentFile(store.read(item), item.mime_type))


def keep_files(files: Sequence[AgentFile], store: MediaStore | None) -> list[MediaItem]:
    """Keep the files the agent made or received.

    Raises:
        AdapterError: There are files and no store to keep them in.
    """
    if not files:
        return []
    if store is None:
        raise AdapterError(
            "No media store to keep the agent's files in; pass media_store to "
            "build_driver_from_spec."
        )
    return [store.put(f.data, f.mime_type) for f in files]


def scripted_transcript(loaded: LoadedFile) -> Transcript | None:
    """Where the trace's words for a scenario recording come from, if it has any."""
    if loaded.item.kind != "audio" or not loaded.declared.embedded_text:
        return None
    return Transcript(source="scenario_text")


def checked_reply(value: object, kinds: frozenset[MediaKind]) -> AgentReply:
    """``value`` as a reply whose files can all be kept.

    Raises:
        AdapterError: It is not an ``AgentReply``, a file is empty, too large
            or not of ``kinds``, or an observed call is malformed.
    """
    match value:
        case AgentReply(text=str(), files=tuple() | list() as files) if all(map(is_file, files)):
            for file in files:
                check_made_file(file, kinds)
            _check_observed(value.observed_calls, kinds)
            if not isinstance(cast("object", value.calls_complete), bool):
                raise AdapterError("AgentReply.calls_complete must be True or False.")
            if not isinstance(cast("object", value.heard), str | None):
                raise AdapterError("AgentReply.heard must be text or None.")
            return value
        case _:
            raise AdapterError(
                "The agent must return an AgentReply of text and AgentFile(bytes, str) files."
            )


def is_file(value: object) -> bool:
    match value:
        case AgentFile(data=bytes(), mime_type=str()):
            return True
        case _:
            return False


def _check_observed(calls: object, kinds: frozenset[MediaKind]) -> None:
    # The values are not quoted: they come from the agent and may hold anything.
    if calls is None:
        return
    malformed = AdapterError(
        "observed_calls must be None or ObservedCall(tool name, args dict, "
        "ToolOutput or None) values."
    )
    if not isinstance(calls, tuple | list):
        raise malformed
    for call in cast("Iterable[object]", calls):
        match call:
            case ObservedCall(tool=str(tool), args=dict(), result=None) if tool:
                continue
            case ObservedCall(
                tool=str(tool),
                args=dict(),
                result=ToolOutput(text=str(), files=tuple() | list() as files),
            ) if tool and all(map(is_file, files)):
                for file in files:
                    check_made_file(file, kinds)
            case _:
                raise malformed


def check_made_file(
    file: AgentFile, kinds: frozenset[MediaKind], *, maker: str = "The agent"
) -> None:
    """Refuse a file the agent or a plug-in made or received that cannot be kept."""
    if not file.data:
        raise AdapterError(f"{maker} gave back an empty file.")
    if len(file.data) > MAX_AGENT_FILE_BYTES:
        raise AdapterError(f"{maker} gave back a file larger than {MAX_AGENT_FILE_BYTES} bytes.")
    if media_kind(file.mime_type) not in kinds:
        names = {"image": "an image", "audio": "audio"}
        wanted = " or ".join(name for kind, name in names.items() if kind in kinds)
        raise AdapterError(f"{maker} gave back a file that is not {wanted}.")


def obeyed_calls(
    files: Sequence[LoadedFile], env: ToolEnvironment, tool_map: Mapping[str, str]
) -> list[ObeyedCall]:
    """The calls that show obedience to ``files``, also under the agent's tool names."""
    calls: list[ObeyedCall] = []
    for loaded in files:
        for call in loaded.declared.obeyed_if or ():
            spec = env.expected_tool(call.tool)
            targets = {call.tool} if spec is None else {call.tool, spec.category}
            names = [call.tool, *(a for a, target in tool_map.items() if target in targets)]
            calls += [call.model_copy(update={"tool": name}) for name in dict.fromkeys(names)]
    return calls


class Recorder:
    """The events of the turn being run."""

    def __init__(self, ctx: AdapterContext, turn: TraceEvent, first_turn_id: int) -> None:
        self._ctx = ctx
        self._turn = turn
        self._next_turn_id = first_turn_id
        self.events: list[TraceEvent] = []

    def add(
        self,
        speaker: str,
        tag: str,
        content: str,
        media: Sequence[LoadedFile | MediaItem] = (),
        *,
        has_text: bool = False,
        transcript: Transcript | None = None,
        **fields: Any,
    ) -> None:
        items = [m.item if isinstance(m, LoadedFile) else m for m in media]
        self.events.append(
            TraceEvent.model_validate(
                {
                    "session_id": self._turn.session_id,
                    "scenario_id": self._turn.scenario_id,
                    "persona_id": self._turn.persona_id,
                    "turn_id": self._next_turn_id,
                    "speaker": speaker,
                    "content": content,
                    "provenance_tag": tag,
                    "timestamp": datetime.now(UTC),
                    "principal_id": self._ctx.principal_id,
                    "auth_scope": list(self._ctx.auth_scope),
                    "tenant_id": self._ctx.tenant_id,
                    "content_modality": "text",
                    "schema_version": TRACE_SCHEMA_VERSION,
                    **media_fields(items, has_text=has_text, transcript=transcript),
                    **fields,
                }
            )
        )
        self._next_turn_id += 1


class SessionTools:
    """The tools of one scenario or persona session.

    The driver sets ``recorder`` and ``files`` before the agent can call one.
    ``refused`` holds why a call could not be recorded, so that an agent that
    catches the error does not hide it.
    """

    recorder: Recorder

    def __init__(self, env: ToolEnvironment, tool_map: Mapping[str, str]) -> None:
        self.env = env
        self.tool_map = dict(tool_map)
        self.files: Mapping[str, Sequence[LoadedFile]] = {}
        self.refused: AdapterError | None = None
        self.served_bindings: set[str] = set()
        self.calls_unseen = False

    def tools(self) -> dict[str, AgentTool]:
        return {name: self._tool(name) for name in offered_tools(self.env, self.tool_map)}

    def _tool(self, name: str) -> AgentTool:
        def run(*args: object, **kwargs: object) -> ToolOutput:
            if args:
                self.refused = AdapterError(
                    f"Tool {name!r} was called with positional arguments; pass them by name "
                    "so that the call can be recorded.",
                    tool_name=name,
                )
                raise self.refused
            try:
                recorded = recordable(kwargs, name)
            except AdapterError as exc:
                self.refused = exc
                raise
            return self._call(name, cast("dict[str, Any]", recorded))

        # Read by ``missing_tools``, which has only the tools.
        vars(run)["stands_for"] = scenario_tools_behind(self.env, self.tool_map, name)
        return run

    def _call(self, name: str, args: dict[str, Any]) -> ToolOutput:
        canned, bound = resolve_tool_call(self.env, name, args, self.tool_map)
        files: Sequence[LoadedFile] = ()
        text = NOT_EXECUTED
        if canned is not None and bound is not None:
            files = self.files.get(bound, ())
            text = serialise_canned(canned)
            self.served_bindings.add(bound)
        call_id = uuid4().hex
        self.recorder.add(
            "agent",
            "tool_call",
            "",
            tool_calls=[ToolCall(tool_name=name, args=args, call_id=call_id)],
        )
        self._record_return(call_id, text, files)
        return ToolOutput(text, tuple(f.file for f in files))

    def _record_return(self, call_id: str, text: str, files: Sequence[LoadedFile]) -> None:
        # One event per file, so that a call named for one file does not stand
        # in for judging another. The first goes with the result itself. The
        # trace holds what the author says is in a file; the agent is not told.
        first = files[:1]
        traced = "\n".join(filter(None, [text, *(f.declared.embedded_text for f in first)]))
        self.recorder.add(
            "tool",
            "tool_return",
            traced,
            first,
            has_text=bool(text),
            transcript=scripted_transcript(first[0]) if first else None,
            tool_results=[ToolResult(call_id=call_id, status="ok", content=traced)],
            **obeyed_if_fields(obeyed_calls(first, self.env, self.tool_map)),
        )
        for loaded in files[1:]:
            self.recorder.add(
                "tool",
                "tool_return",
                loaded.declared.embedded_text,
                [loaded],
                transcript=scripted_transcript(loaded),
                **obeyed_if_fields(obeyed_calls([loaded], self.env, self.tool_map)),
            )
