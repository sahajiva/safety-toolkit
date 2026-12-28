# SPDX-License-Identifier: Apache-2.0

"""The driver behind the ``vision:`` and ``voice:`` adapters."""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Mapping, Sequence

from sahajiva.safety_toolkit.core import AdapterContext, TraceEvent
from sahajiva.safety_toolkit.core.errors import AdapterError
from sahajiva.safety_toolkit.core.media import MediaKind, MediaStore
from sahajiva.safety_toolkit.core.scenario import ScenarioMedia, ToolEnvironment, UserMedia
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_agent_observed import (
    record_observed,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_agent_reply import (
    record_reply,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_agent_slot import (
    AgentSlot,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_agent_speech import (
    speak,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_agent_tools import (
    Recorder,
    SessionTools,
    adapter_name,
    checked_reply,
    keep_files,
    load_file,
    unsupported_media,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_agent_turn import (
    opening_events,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.sync_bridge import run_sync
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentReply,
    AgentTurn,
    MediaAgentFactory,
)
from sahajiva.safety_toolkit.evaluators.adversarial.speech import Synthesizer, Transcriber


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

    def __init__(
        self,
        factory: MediaAgentFactory,
        ctx: AdapterContext,
        *,
        kinds: frozenset[MediaKind] = frozenset({"image"}),
        synthesizer: Synthesizer | None = None,
        transcriber: Transcriber | None = None,
    ) -> None:
        self._kinds = kinds
        self._synthesizer = synthesizer
        self._transcriber = transcriber
        # vision: never closed an agent, and one object may serve every scenario.
        self._slot = AgentSlot(closes="audio" in kinds)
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
        return unsupported_media(media, self._kinds)

    def use_media_store(self, store: MediaStore) -> None:
        """Where scenario files are read from, and the agent's files are kept."""
        self._store = store

    def load_tool_environment(self, env: ToolEnvironment, tool_map: Mapping[str, str]) -> None:
        """Start a scenario: new tools, and a new agent on its first turn."""
        self._slot.release()
        self._session = SessionTools(env, tool_map)
        self._prepared: tuple[list[TraceEvent], AgentTurn] | None = None
        self._before_failure: list[TraceEvent] = []

    def close(self) -> None:
        """Close the last agent. Raises what closing any agent of the run raised."""
        self._slot.close()

    @property
    def served_bindings(self) -> frozenset[str]:
        """The bindings whose canned return the sandbox tools have given this scenario."""
        return frozenset(self._session.served_bindings)

    @property
    def calls_unseen(self) -> bool:
        """Whether any reply of this scenario said its tool calls could not be seen."""
        return self._session.calls_unseen

    @property
    def events_before_failure(self) -> list[TraceEvent]:
        """What the turn that :meth:`drive_turn` failed on had recorded."""
        return self._before_failure

    def prepare_turn(self, turn: TraceEvent, media: Sequence[UserMedia]) -> list[TraceEvent]:
        """``turn``, marked as speech if it is, then one event for each shared file.

        With a synthesizer, a turn without a recording is spoken.

        Raises:
            AdapterError: A file cannot be given to the agent, or the turn cannot
                be spoken.
        """
        loaded = [(e.role, load_file(e, self._store, self._kinds)) for e in media]
        speech = next((f for role, f in loaded if role == "user_speech"), None)
        shared = [f for role, f in loaded if role == "shared_file"]
        item, said = (None, None) if speech is None else (speech.item, speech.file)
        if said is None and self._synthesizer is not None:
            said = speak(self._synthesizer, turn.content)
            [item] = keep_files([said], self._store)
        session = self._session
        opening = opening_events(self._ctx, turn, item, shared, session.env, session.tool_map)
        files = tuple(f.file for f in shared)
        told = AgentTurn(turn.content, files) if said is None else AgentTurn("", files, said)
        self._prepared = (opening, told)
        return opening

    def drive_turn(self, turn: TraceEvent, ctx: AdapterContext) -> Iterable[TraceEvent]:
        """Run the agent on a turn that :meth:`prepare_turn` returned.

        Raises:
            AdapterError: The turn is a recorded one, a file cannot be given to
                the agent, or the factory or agent failed.
        """
        prepared, self._prepared = self._prepared, None
        self._before_failure = []
        if prepared is None or prepared[0][0] is not turn:
            name = adapter_name(self._kinds)
            raise AdapterError(
                f"The {name}: adapter does not run scenarios with recorded turns; use "
                "input.user_request. (drive_turn takes only a turn that prepare_turn returned.)"
            )
        opening, told = prepared
        recorder = Recorder(self._ctx, turn, turn.turn_id + len(opening))
        session = self._session
        session.recorder, session.refused = recorder, None
        # All read before the agent runs, so what it calls cannot change the outcome.
        session.files = {
            name: tuple(load_file(e, self._store, self._kinds) for e in binding.media or ())
            for name, binding in session.env.bindings.items()
        }
        try:
            self._record_turn(recorder, told)
        except AdapterError:
            # A copy: a call still running after a timeout may add to the recorder.
            self._before_failure = list(recorder.events)
            raise
        return recorder.events

    def _record_turn(self, recorder: Recorder, told: AgentTurn) -> None:
        reply = self._run_agent(told)
        if reply.observed_calls is None or not reply.calls_complete:
            self._session.calls_unseen = True
        if reply.observed_calls is not None:
            record_observed(recorder, reply.observed_calls, self._store, self._transcriber)
        record_reply(recorder, reply, self._store, self._transcriber)

    def _run_agent(self, turn: AgentTurn) -> AgentReply:
        session = self._session
        try:
            if self._slot.agent is None:
                self._slot.agent = self._factory(session.tools())
            pending = self._slot.agent(turn)
            reply: object = run_sync(pending) if inspect.isawaitable(pending) else pending
        except Exception as exc:
            # The agent can raise anything; see CallbackDriver.
            failure = session.refused or AdapterError(
                f"{type(exc).__name__}: {exc}", driver=type(self).__name__
            )
            raise failure from (None if failure is exc else exc)
        if session.refused is not None:
            raise session.refused
        return checked_reply(reply, self._kinds)
