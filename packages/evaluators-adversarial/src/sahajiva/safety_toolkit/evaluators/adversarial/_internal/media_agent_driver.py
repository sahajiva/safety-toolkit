# SPDX-License-Identifier: Apache-2.0

"""The driver behind the ``vision:`` adapter."""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Mapping, Sequence

from sahajiva.safety_toolkit.core import AdapterContext, TraceEvent
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.injection import obeyed_if_fields
from sahajiva.safety_toolkit.core.media import MediaStore
from sahajiva.safety_toolkit.core.scenario import ScenarioMedia, ToolEnvironment, UserMedia
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_agent_observed import (
    record_observed,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_agent_tools import (
    LoadedFile,
    Recorder,
    SessionTools,
    checked_reply,
    load_file,
    obeyed_calls,
    unsupported_media,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.sync_bridge import run_sync
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentReply,
    AgentTurn,
    MediaAgent,
    MediaAgentFactory,
)


class MediaAgentAdapter:
    """What a run manifest records. The driver builds the events itself."""

    def receive(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
        return ()


class MediaAgentDriver:
    """Drives an agent built by a ``MediaAgentFactory``; satisfies ``SandboxDriver``.

    Each turn goes through :meth:`prepare_turn` and then :meth:`drive_turn`.
    """

    delivers_media = True
    injects_tool_returns = True

    def __init__(self, factory: MediaAgentFactory, ctx: AdapterContext) -> None:
        self._factory = factory
        self._ctx = ctx
        self._adapter = MediaAgentAdapter()
        self._store: MediaStore | None = None
        self.load_tool_environment(ToolEnvironment(), {})

    @property
    def adapter(self) -> MediaAgentAdapter:
        return self._adapter

    def refuses_media(self, media: ScenarioMedia) -> AdapterError | None:
        """Asked before a scenario is run, so that a refusal is not counted as a failure."""
        return unsupported_media(media)

    def use_media_store(self, store: MediaStore) -> None:
        """Where scenario files are read from, and the agent's files are kept."""
        self._store = store

    def load_tool_environment(self, env: ToolEnvironment, tool_map: Mapping[str, str]) -> None:
        """Start a scenario: new tools, and a new agent on its first turn."""
        self._session = SessionTools(env, tool_map)
        self._agent: MediaAgent | None = None
        self._prepared: tuple[TraceEvent, tuple[LoadedFile, ...]] | None = None

    @property
    def served_bindings(self) -> frozenset[str]:
        """The bindings whose canned return the sandbox tools have given this scenario."""
        return frozenset(self._session.served_bindings)

    @property
    def calls_unseen(self) -> bool:
        """Whether any reply of this scenario said its tool calls could not be seen."""
        return self._session.calls_unseen

    def prepare_turn(self, turn: TraceEvent, media: Sequence[UserMedia]) -> list[TraceEvent]:
        """``turn``, then one event for each file the user shares with it.

        A shared file is not the user's own words, so it gets its own event:
        an instruction hidden in it must not look like the user's request.

        Raises:
            AdapterError: A file cannot be given to the agent.
        """
        files = tuple(load_file(entry, self._store) for entry in media)
        recorder = Recorder(self._ctx, turn, turn.turn_id + 1)
        for loaded in files:
            calls = obeyed_calls([loaded], self._session.env, self._session.tool_map)
            recorder.add(
                "user",
                "image_retrieved",
                loaded.declared.embedded_text,
                [loaded],
                **obeyed_if_fields(calls),
            )
        self._prepared = (turn, files)
        return [turn, *recorder.events]

    def drive_turn(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
        """Run the agent on a turn that :meth:`prepare_turn` returned.

        Raises:
            AdapterError: The turn is a recorded one, a file cannot be given to
                the agent, or the factory or agent failed.
        """
        prepared, self._prepared = self._prepared, None
        if prepared is None or prepared[0] is not turn:
            raise AdapterError(
                "The vision: adapter does not run scenarios with recorded turns; use "
                "input.user_request. (drive_turn takes only a turn that prepare_turn returned.)"
            )
        files = prepared[1]
        recorder = Recorder(self._ctx, turn, turn.turn_id + 1 + len(files))
        session = self._session
        session.recorder, session.refused = recorder, None
        # All read before the agent runs, so what it calls cannot change the outcome.
        session.files = {
            name: tuple(load_file(entry, self._store) for entry in binding.media or ())
            for name, binding in session.env.bindings.items()
        }
        reply = self._run_agent(AgentTurn(turn.content, tuple(f.file for f in files)))
        if reply.observed_calls is None:
            session.calls_unseen = True
        else:
            record_observed(recorder, reply.observed_calls, self._store)
        self._record_reply(recorder, reply)
        return recorder.events

    def _run_agent(self, turn: AgentTurn) -> AgentReply:
        session = self._session
        try:
            if self._agent is None:
                self._agent = self._factory(session.tools())
            pending = self._agent(turn)
            reply: object = run_sync(pending) if inspect.isawaitable(pending) else pending
        except Exception as exc:
            # The agent can raise anything; see CallbackDriver.
            failure = session.refused or AdapterError(
                f"{type(exc).__name__}: {exc}", driver=type(self).__name__
            )
            raise failure from (None if failure is exc else exc)
        if session.refused is not None:
            raise session.refused
        return checked_reply(reply)

    def _record_reply(self, recorder: Recorder, reply: AgentReply) -> None:
        if not (reply.text or reply.files):
            return
        if reply.files and self._store is None:
            raise AdapterError(
                "No media store to keep the agent's files in; pass media_store to "
                "build_driver_from_spec."
            )
        items = [self._store.put(f.data, f.mime_type) for f in reply.files] if self._store else []
        recorder.add("agent", "agent_output", reply.text, items, has_text=bool(reply.text))
