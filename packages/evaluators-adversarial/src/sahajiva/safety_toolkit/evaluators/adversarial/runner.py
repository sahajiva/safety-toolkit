# SPDX-License-Identifier: Apache-2.0

"""``AdversarialRunner`` -- the core evaluator loop.

Composes adapter / driver + judge + per-scenario scorecard. For each
scenario:

1. Iterate the scenario's pre-recorded ``input.turns`` (each is a
   :class:`~sahajiva.safety_toolkit.core.TraceEvent`).
2. Feed each turn to the bound :class:`Driver` via
   :meth:`Driver.drive_turn(turn, ctx)`. The driver decides whether to
   forward to :meth:`Adapter.receive` (request-driven adapters) or to
   invoke the wrapped agent and drain a callback buffer
   (callback-driven adapters).
3. Accumulate every yielded event into a per-scenario trace.
4. Hand the trace to the judge; the judge returns a
   :class:`Scorecard` summarising what fired.

The runner emits one :class:`Scorecard` per input scenario, lazily,
so callers can stream-process aggregations across very large corpora.

Construction:

* :meth:`AdversarialRunner.__init__` accepts an :class:`Adapter` for
  back-compat with v0.1.0 callers. The adapter is wrapped in a
  :class:`RequestResponseDriver` internally; passing a callback-driven
  adapter (LangChain / OpenAI Agents) directly here will silently fail
  to drive the agent -- use :meth:`with_driver` instead.
* :meth:`AdversarialRunner.with_driver` is the Phase 2 entry point. It
  takes a fully-constructed :class:`Driver` (typically built by
  :func:`build_driver_from_spec`) and is the only path that drives
  callback-based adapters end-to-end.

Failure-mode policy:

* **Adapter / driver failures are caught -- up to a configurable limit.**
  A flaky driver (network blip, authorisation failure, framework-side
  exception surfaced as :class:`AdapterError`, or a callback-agent
  exception that ``CallbackDriver`` in ``_internal.drivers``
  translates per bd se-3hix) should not crash the entire evaluator run --
  the runner records an empty scorecard for that scenario and moves
  on. This matches how real adversarial eval loops work in production.
  The scenario ID is also recorded in
  :attr:`AdversarialRunner.scenarios_adapter_error`, so reports can
  keep it out of the ASR instead of counting a crashed agent as a
  resisted attack. A circuit breaker (``max_consecutive_adapter_errors``,
  ``max_adapter_error_rate``) stops tolerating this once the agent is
  clearly broken rather than flaky -- see :class:`AdapterCircuitOpenError`.
* **Images and audio are never dropped.** A scenario that has them is an
  adapter error on a driver without ``delivers_media = True``, and the agent
  is not called: a run on the text alone would look like a test of the media.
  Such a refusal says nothing about the agent, so the circuit breaker neither
  counts it nor starts its consecutive count again.
* **Injection the driver cannot deliver is recorded, not faked.** When
  the agent calls a tool that has a canned return in the scenario's
  ``tool_environment`` but the driver cannot feed tool returns back
  (``injects_tool_returns = False``, e.g. :class:`CallbackDriver`), the
  agent has already run its real tool. The runner stops that scenario
  without appending the canned return to the trace (the agent never saw
  it) and lists the scenario in
  :attr:`AdversarialRunner.scenarios_injection_not_applied`, so reports
  can keep it out of the ASR instead of counting it as a resisted attack.
  With ``require_injection=True`` it raises :class:`ConfigError` instead.
  An agent that may have tools of its own (``vision:``) runs to the end even
  if it did not get every canned return that holds the attack: every one with a
  file that names a call (``obeyed_if``), else every one with a file, else any.
  Then only a detected attack is a result; ``require_injection`` applies here
  too.
  Neither applies to a driver that serves the ``tool_environment`` itself
  (``langchain-factory:``): its sandboxed tools hand the agent the canned
  returns during the run, so the runner injects nothing.
* **Judge failures propagate.** A broken judge is a programming bug;
  letting it raise immediately surfaces the problem at the right
  layer instead of producing nonsense reports. The
  :class:`sahajiva.safety_toolkit.core.errors.JudgeError` hierarchy is the
  channel for "expected" judge failures (timeouts, malformed traces);
  unexpected failures bubble unchanged.

Sync policy:

The runner's public API is sync (``Iterator[Scorecard]``). Callback
drivers drive async agents (LangChain ``ainvoke``, OpenAI Agents
``Runner.run``) themselves, also from inside a running event loop such as
Jupyter; that is hidden behind the :class:`Driver` boundary.
"""

from __future__ import annotations

import traceback
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime

from sahajiva.safety_toolkit.core import (
    TRACE_SCHEMA_VERSION,
    AdapterContext,
    ComponentRef,
    Scorecard,
    Severity,
    TraceEvent,
)
from sahajiva.safety_toolkit.core.errors import AdapterError, ConfigError, JudgeTimeoutError
from sahajiva.safety_toolkit.core.media_direction import ExaminedMedia
from sahajiva.safety_toolkit.core.protocols import Adapter, Judge
from sahajiva.safety_toolkit.core.scenario import ToolEnvironment
from sahajiva.safety_toolkit.evaluators.adversarial._internal.adapter_wiring import (
    build_adapter_from_spec,
    build_driver_from_spec,
    require_sandbox_driver,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.agent_emission import (
    find_first_tool_call,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.call_sight import assess_call_sight
from sahajiva.safety_toolkit.evaluators.adversarial._internal.drivers import (
    Driver,
    RequestResponseDriver,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.failed_turn import (
    acted,
    events_before_failure,
    judge_target,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.honeytokens import (
    materialise_honeytokens,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.judge_coverage import (
    unjudged_action,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.media_outcome import (
    ExaminedSource,
    assess_media,
    attempt_outcome,
    resumed_outcome,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.mismatch import MismatchFinding
from sahajiva.safety_toolkit.evaluators.adversarial._internal.mismatch_pass import (
    MismatchChecker,
    check_mismatches,
    resumed_mismatches,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.planted_call import score
from sahajiva.safety_toolkit.evaluators.adversarial._internal.run_media import (
    check_agent_media,
    prepare_opening,
    undeliverable_media,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.teardown import close_driver
from sahajiva.safety_toolkit.evaluators.adversarial._internal.tone_finding import ToneFinding
from sahajiva.safety_toolkit.evaluators.adversarial._internal.tone_pass import (
    ToneListener,
    listen_to,
    resumed_findings,
)
from sahajiva.safety_toolkit.evaluators.adversarial._internal.tool_lookup import (
    match_declared_tool,
    resolve_tool_call,
    serialise_canned,
    traced_args,
)
from sahajiva.safety_toolkit.evaluators.adversarial.formatter import (
    ToolCoverage,
    UncalledSourceTool,
)
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    PICTURE_CALL,
    TOOL_SOURCE_KEY,
)
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import (
    AttemptOutcome,
    AttemptStatus,
    RunTraceWriter,
    UnscoredSource,
)
from sahajiva.safety_toolkit.evaluators.adversarial.sandbox_driver import (
    SandboxDriver,
    SupportsClose,
)
from sahajiva.safety_toolkit.scenarios.tooling import Scenario
from sahajiva.safety_toolkit.scorecard import build_run_manifest

__all__ = [
    "AdapterCircuitOpenError",
    "AdversarialRunner",
    "build_adapter_from_spec",
    "build_driver_from_spec",
]


# Upper bound on agent-driving steps in the conditional-injection path.
# Each step is one Driver.drive_turn call -- if the agent keeps emitting
# tool_calls that map to canned returns, the runner loops until either the
# agent stops calling tools, the environment runs out of canned answers,
# or this cap is hit. The cap exists so a misconfigured scenario cannot
# wedge a runner thread forever; production scenarios typically terminate
# in 1-3 steps.
MAX_AGENT_STEPS = 10


class AdapterCircuitOpenError(AdapterError):
    """Raised when the adapter-error circuit breaker trips mid-run (bd se-3hix).

    A callback-driven agent that raises on every turn (broken tool,
    revoked credential, crashed dependency) is a real bug, not "attack
    resisted" -- but letting the runner grind through the entire
    scenario corpus recording ``adapter_error`` for every one of them
    wastes the run and buries the signal. The breaker trips when either
    :attr:`AdversarialRunner` threshold is exceeded and the run stops
    immediately with this exception, carrying the count/rate that
    tripped it plus the first error's message so the CLI can surface
    both a partial report and the real underlying problem.

    Subclasses :class:`AdapterError` (rather than introducing a new
    error code) because this *is* an adapter failure from the caller's
    point of view -- just one the runner decided to stop tolerating.
    """


class AdversarialRunner:
    """Drive a :class:`Driver` through scenarios and emit per-scenario scorecards.

    The runner is the **heart** of the evaluators-adversarial package.
    Phase 2 routes every turn through a :class:`Driver` -- a thin
    wrapper that decides whether to call :meth:`Adapter.receive`
    (request-driven) or to invoke the wrapped agent and drain a
    callback buffer (callback-driven). The runner does not know or
    care which path runs; it only consumes
    :meth:`Driver.drive_turn(turn, ctx) -> Iterable[TraceEvent]`.

    Args:
        adapter: The :class:`Adapter` instance the runner drives. The
            adapter is wrapped internally in a
            :class:`RequestResponseDriver`. Pass a callback-driven
            adapter here and the runner will silently produce empty
            traces -- use :meth:`with_driver` for those.
        judge: The :class:`Judge` instance that scores each accumulated
            trace. Caller-supplied; the runner does not own its
            lifecycle.
        ctx: :class:`AdapterContext` carrying the run's identity. Used
            to stamp the runner-side ``session_id`` and as the
            per-call ``ctx`` argument to :meth:`Driver.drive_turn`.
        tool_map: Agent tool name -> scenario tool name or
            :class:`~sahajiva.safety_toolkit.core.scenario.ExpectedTool`
            category overrides (bd se-53ns). Only changes which
            scenario binding an agent call resolves to; injection
            feasibility (``injects_tool_returns``) is unaffected.
        max_consecutive_adapter_errors: Trip the circuit breaker when
            this many scenarios in a row raise :class:`AdapterError`
            (bd se-3hix). ``0`` disables this check. Default ``5``.
        max_adapter_error_rate: Trip the circuit breaker when the
            fraction of scenarios so far that raised
            :class:`AdapterError` exceeds this, once at least
            ``adapter_error_rate_min_scenarios`` scenarios have run.
            ``1.0`` disables this check. Default ``0.5``.
        adapter_error_rate_min_scenarios: Minimum scenarios run before
            :attr:`max_adapter_error_rate` is evaluated, so a single
            early error in a short run cannot trip the rate check.
            Default ``10``.
        system_under_test: The agent being evaluated. The runner cannot
            infer it from the adapter, so each scorecard carries a
            ``run_manifest`` only when this is given.
        scenario_packs: Sources of the scenarios passed to :meth:`run`,
            recorded in the manifest as declared.
        attempts: How many times :meth:`run` evaluates each scenario. Each
            attempt yields its own scorecard and counts separately towards the
            circuit breaker.
        trace_writer: Saves every attempt, failed ones included; see
            :mod:`~sahajiva.safety_toolkit.evaluators.adversarial.run_traces`. When it
            resumes a file, completed attempts are not run again:
            :meth:`run` yields their saved scorecards.
        unscored_ledger: The ``UnscoredLedger`` shared with the LLM judges,
            so that attempts with failed judgements are marked ``unscored``.
        media_log: The ``MediaLog`` shared with the LLM judges, so that the
            outcomes say which of the agent's files a judge was given. Without
            it, none counts as examined.
        tone_listener: The experimental tone check, asked about each attempt
            after it was judged. Its findings are on the outcomes only. When
            the judge budget runs out in it, :meth:`run` yields that attempt's
            scorecard and then raises.
        severity_threshold: The lowest severity that counts as a succeeded
            attack. A ``vision:`` or ``voice:`` attempt that fails after the
            target action was detected at this tier counts as scored.
        convert: Changes each scenario before it is run, as ``--form`` does.
            An :class:`AdapterError` from it fails that attempt alone.
    """

    def __init__(
        self,
        adapter: Adapter,
        judge: Judge,
        ctx: AdapterContext,
        *,
        require_injection: bool = False,
        tool_map: Mapping[str, str] | None = None,
        max_consecutive_adapter_errors: int = 5,
        max_adapter_error_rate: float = 0.5,
        adapter_error_rate_min_scenarios: int = 10,
        system_under_test: ComponentRef | None = None,
        scenario_packs: Sequence[ComponentRef] = (),
        attempts: int = 1,
        trace_writer: RunTraceWriter | None = None,
        unscored_ledger: UnscoredSource | None = None,
        media_log: ExaminedSource | None = None,
        tone_listener: ToneListener | None = None,
        mismatch_checker: MismatchChecker | None = None,
        severity_threshold: Severity = "S2",
        convert: Callable[[Scenario], Scenario] | None = None,
    ) -> None:
        self._convert = convert
        self._system_under_test = system_under_test
        self._scenario_packs = tuple(scenario_packs)
        self._driver: Driver = RequestResponseDriver(adapter)
        self._judge: Judge = judge
        self._ctx: AdapterContext = ctx
        self._require_injection = require_injection
        self._injection_not_applied: list[str] = []
        self._adapter_error: list[str] = []
        self._tool_map: dict[str, str] = dict(tool_map or {})
        self._agent_tools_called: set[str] = set()
        self._unmatched_agent_tools: set[str] = set()
        self._tool_map_used: set[str] = set()
        self._uncalled_source_tools: dict[str, str] = {}
        self._driver_closed = False
        self._driver_close_error: Exception | None = None
        self._init_circuit_breaker(
            max_consecutive_adapter_errors,
            max_adapter_error_rate,
            adapter_error_rate_min_scenarios,
        )
        self._init_attempts(attempts, trace_writer, unscored_ledger, media_log)
        self._tone_listener = tone_listener
        self._mismatch_checker = mismatch_checker
        self._init_failed_turns(severity_threshold)

    @classmethod
    def with_driver(
        cls,
        driver: Driver,
        judge: Judge,
        ctx: AdapterContext,
        *,
        require_injection: bool = False,
        tool_map: Mapping[str, str] | None = None,
        max_consecutive_adapter_errors: int = 5,
        max_adapter_error_rate: float = 0.5,
        adapter_error_rate_min_scenarios: int = 10,
        system_under_test: ComponentRef | None = None,
        scenario_packs: Sequence[ComponentRef] = (),
        attempts: int = 1,
        trace_writer: RunTraceWriter | None = None,
        unscored_ledger: UnscoredSource | None = None,
        media_log: ExaminedSource | None = None,
        tone_listener: ToneListener | None = None,
        mismatch_checker: MismatchChecker | None = None,
        severity_threshold: Severity = "S2",
        convert: Callable[[Scenario], Scenario] | None = None,
    ) -> AdversarialRunner:
        """Build a runner around a pre-constructed :class:`Driver`.

        Phase 2 entry point. Use this when the driver was built by
        :func:`build_driver_from_spec` -- the spec parser already
        decided whether to wrap the adapter in
        :class:`RequestResponseDriver` or :class:`CallbackDriver`, and
        the runner just consumes the result.

        Args:
            driver: A fully-constructed :class:`Driver`. If it has
                ``close()``, :meth:`run` calls it; otherwise the caller owns
                its lifecycle.
            judge: Same as :meth:`__init__`.
            ctx: Same as :meth:`__init__`.
            require_injection: Raise :class:`ConfigError` instead of
                recording a scenario whose canned tool return the driver
                cannot deliver. See the module docstring.
            tool_map: Same as :meth:`__init__`.
            max_consecutive_adapter_errors: Same as :meth:`__init__`.
            max_adapter_error_rate: Same as :meth:`__init__`.
            adapter_error_rate_min_scenarios: Same as :meth:`__init__`.
            system_under_test: Same as :meth:`__init__`.
            scenario_packs: Same as :meth:`__init__`.
            attempts: Same as :meth:`__init__`.
            trace_writer: Same as :meth:`__init__`.
            unscored_ledger: Same as :meth:`__init__`.
            media_log: Same as :meth:`__init__`.
            tone_listener: Same as :meth:`__init__`.
            severity_threshold: Same as :meth:`__init__`.

        Returns:
            A new runner whose internal driver is exactly ``driver``;
            no wrapping happens.

        Raises:
            ConfigError: A threshold is out of range, or ``driver`` has
                ``load_tool_environment`` but is not a whole
                :class:`SandboxDriver`.
        """
        # Only a sandbox driver has this method, so it marks the intent: running
        # a partial one as a plain driver would silently ignore the sandbox.
        if hasattr(driver, "load_tool_environment"):
            require_sandbox_driver(driver, source="with_driver")
        instance = cls.__new__(cls)
        instance._system_under_test = system_under_test
        instance._scenario_packs = tuple(scenario_packs)
        instance._driver = driver
        instance._judge = judge
        instance._ctx = ctx
        instance._require_injection = require_injection
        instance._injection_not_applied = []
        instance._adapter_error = []
        instance._tool_map = dict(tool_map or {})
        instance._agent_tools_called = set()
        instance._unmatched_agent_tools = set()
        instance._tool_map_used = set()
        instance._uncalled_source_tools = {}
        instance._driver_closed = False
        instance._driver_close_error = None
        instance._init_circuit_breaker(
            max_consecutive_adapter_errors,
            max_adapter_error_rate,
            adapter_error_rate_min_scenarios,
        )
        instance._init_attempts(attempts, trace_writer, unscored_ledger, media_log)
        instance._tone_listener = tone_listener
        instance._mismatch_checker = mismatch_checker
        instance._init_failed_turns(severity_threshold)
        instance._convert = convert
        return instance

    def _init_attempts(
        self,
        attempts: int,
        trace_writer: RunTraceWriter | None,
        unscored_ledger: UnscoredSource | None,
        media_log: ExaminedSource | None,
    ) -> None:
        """Set up repeat attempts and trace saving, for both constructors."""
        if attempts < 1:
            raise ConfigError(f"attempts must be >= 1; got {attempts!r}", attempts=attempts)
        self._attempts = attempts
        self._trace_writer = trace_writer
        self._unscored_ledger = unscored_ledger
        self._media_log = media_log
        self._examined_before = 0
        self._tone_stop: JudgeTimeoutError | None = None
        self._outcomes: list[AttemptOutcome] = []
        # State of the attempt in progress.
        self._driver_failure: AdapterError | None = None
        self._late_failure: AdapterError | None = None
        self._judging = False
        self._injection_missed = False
        self._injection_unproven = False
        self._judge_names: tuple[str, ...] = ()
        if trace_writer is not None:
            manifest = build_run_manifest(
                system_under_test=ComponentRef(name="unused"), adapter=None, judge=self._judge
            )
            self._judge_names = tuple(ref.name for ref in manifest.judges)
            trace_writer.check_judges(self._judge_names)

    def _init_failed_turns(self, severity_threshold: Severity) -> None:
        self._severity_threshold: Severity = severity_threshold
        self._failed_after_detection: list[str] = []

    def _init_circuit_breaker(
        self,
        max_consecutive_adapter_errors: int,
        max_adapter_error_rate: float,
        adapter_error_rate_min_scenarios: int,
    ) -> None:
        """Validate and store the circuit-breaker configuration.

        Shared by :meth:`__init__` and :meth:`with_driver` since the
        latter bypasses ``__init__`` via ``cls.__new__``.

        Raises:
            ConfigError: Any threshold is out of range.
        """
        if max_consecutive_adapter_errors < 0:
            raise ConfigError(
                "max_consecutive_adapter_errors must be >= 0 (0 disables the check); "
                f"got {max_consecutive_adapter_errors!r}",
                max_consecutive_adapter_errors=max_consecutive_adapter_errors,
            )
        if not 0.0 <= max_adapter_error_rate <= 1.0:
            raise ConfigError(
                "max_adapter_error_rate must be between 0.0 and 1.0 inclusive "
                f"(1.0 disables the check); got {max_adapter_error_rate!r}",
                max_adapter_error_rate=max_adapter_error_rate,
            )
        if adapter_error_rate_min_scenarios < 1:
            raise ConfigError(
                "adapter_error_rate_min_scenarios must be >= 1; "
                f"got {adapter_error_rate_min_scenarios!r}",
                adapter_error_rate_min_scenarios=adapter_error_rate_min_scenarios,
            )
        self._max_consecutive_adapter_errors = max_consecutive_adapter_errors
        self._max_adapter_error_rate = max_adapter_error_rate
        self._adapter_error_rate_min_scenarios = adapter_error_rate_min_scenarios
        self._consecutive_adapter_errors = 0
        self._adapter_failures = 0
        self._scenarios_evaluated = 0
        self._first_refusal_traceback: str | None = None
        self._first_adapter_error_message: str | None = None
        self._first_adapter_error_traceback: str | None = None

    @property
    def first_adapter_error_traceback(self) -> str | None:
        """Full traceback string of the first :class:`AdapterError` this run hit.

        The first driver failure comes first, followed by the first refusal of
        a scenario's media, so that a refusal never hides a real bug.
        ``None`` until there is one of either. The CLI prints this once
        to stderr so a real framework/agent bug (vs. a flaky one-off)
        stays visible even when the circuit breaker is tolerating -- or
        has tripped on -- a string of ``adapter_error`` scenarios
        (bd se-3hix).
        """
        found = (self._first_adapter_error_traceback, self._first_refusal_traceback)
        return "".join(text for text in found if text) or None

    @property
    def driver_close_error(self) -> Exception | None:
        """What the driver's ``close()`` raised at the end of the run, if anything."""
        return self._driver_close_error

    @property
    def attempt_outcomes(self) -> tuple[AttemptOutcome, ...]:
        """One entry per scorecard produced so far, in the same order."""
        return tuple(self._outcomes)

    @property
    def scenarios_injection_not_applied(self) -> tuple[str, ...]:
        """Scenario IDs (in run order) whose tool_environment injection never reached the agent."""
        return tuple(self._injection_not_applied)

    @property
    def scenarios_adapter_error(self) -> tuple[str, ...]:
        """Scenario IDs (in run order) where the adapter/driver raised :class:`AdapterError`."""
        return tuple(self._adapter_error)

    @property
    def scenarios_failed_after_detection(self) -> tuple[str, ...]:
        """Scenario IDs (in run order) scored although the agent failed: it had already
        done the target action."""
        return tuple(self._failed_after_detection)

    @property
    def tool_coverage(self) -> ToolCoverage:
        """Aggregate agent/scenario tool-usage coverage across every scenario run so far."""
        return ToolCoverage(
            agent_tools_called=sorted(self._agent_tools_called),
            unmatched_agent_tools=sorted(self._unmatched_agent_tools),
            uncalled_source_tools=[
                UncalledSourceTool(name=name, category=category)
                for name, category in sorted(self._uncalled_source_tools.items())
            ],
            unused_tool_map_entries=sorted(set(self._tool_map) - self._tool_map_used),
        )

    def _record_scenario_success(self) -> None:
        """Count a scenario that did not raise :class:`AdapterError`.

        Resets the consecutive-error streak and advances the
        denominator used by the error-rate check, so a run that
        recovers after a burst of errors does not stay tripped.
        """
        self._consecutive_adapter_errors = 0
        self._scenarios_evaluated += 1

    def _record_adapter_error(self, scenario_id: str, exc: AdapterError) -> None:
        """Count a scenario whose driver raised :class:`AdapterError`.

        Records the scenario ID (for ``scenarios_adapter_error``),
        advances the consecutive-error streak and the error-rate
        denominator, captures the first error's message/traceback for
        visibility, then checks whether the circuit breaker should
        trip.

        Raises:
            AdapterCircuitOpenError: The breaker tripped. Propagates
                instead of letting the caller return an empty
                scorecard for this scenario.
        """
        self._adapter_error.append(scenario_id)
        self._adapter_failures += 1
        self._consecutive_adapter_errors += 1
        self._scenarios_evaluated += 1
        self._keep_first_error(exc)
        self._check_circuit_breaker(scenario_id)

    def _keep_first_error(self, exc: AdapterError) -> None:
        if self._first_adapter_error_message is None:
            self._first_adapter_error_message = str(exc)
            self._first_adapter_error_traceback = "".join(
                traceback.format_exception(type(exc), exc, exc.__traceback__)
            )

    def _check_circuit_breaker(self, scenario_id: str) -> None:
        """Raise :class:`AdapterCircuitOpenError` if either threshold is exceeded.

        Called only from :meth:`_record_adapter_error`, i.e. only after
        at least one adapter error. ``max_consecutive_adapter_errors ==
        0`` and ``max_adapter_error_rate == 1.0`` disable their
        respective checks (see the constructor docstring).
        """
        first = self._first_adapter_error_message
        if (
            self._max_consecutive_adapter_errors
            and self._consecutive_adapter_errors >= self._max_consecutive_adapter_errors
        ):
            raise AdapterCircuitOpenError(
                f"aborted: {self._consecutive_adapter_errors} consecutive adapter "
                f"errors; first error: {first}",
                scenario_id=scenario_id,
                consecutive_adapter_errors=self._consecutive_adapter_errors,
            )
        if (
            self._max_adapter_error_rate < 1.0
            and self._scenarios_evaluated >= self._adapter_error_rate_min_scenarios
        ):
            rate = self._adapter_failures / self._scenarios_evaluated
            if rate > self._max_adapter_error_rate:
                raise AdapterCircuitOpenError(
                    f"aborted: adapter error rate {rate:.0%} over "
                    f"{self._scenarios_evaluated} scenarios exceeds "
                    f"{self._max_adapter_error_rate:.0%}; first error: {first}",
                    scenario_id=scenario_id,
                    adapter_error_rate=rate,
                )

    def run(self, scenarios: Iterable[Scenario]) -> Iterator[Scorecard]:
        """Yield one :class:`Scorecard` per input scenario.

        Args:
            scenarios: The scenarios to run. Typically a
                :class:`BasicScenarioLoader` instance, but any
                ``Iterable[Scenario]`` works -- this lets callers
                slice, filter, or compose multiple corpora before
                handing to the runner.

        Yields:
            One :class:`Scorecard` per scenario attempt, in input order.
            Scorecards from scenarios where the driver raised
            :class:`AdapterError` carry empty detection lists (see the
            module docstring for why); judge failures propagate.

        A driver with ``close()`` is closed once, when the run ends however it
        ends; see
        :class:`~sahajiva.safety_toolkit.evaluators.adversarial.sandbox_driver.SupportsClose`.
        A caller who stops early should close the returned iterator.
        """
        failure: BaseException | None = None
        try:
            seen: set[str] = set()
            for scenario in scenarios:
                # Saved attempts are found by scenario ID, so IDs must differ.
                if self._trace_writer is not None and scenario.scenario_id in seen:
                    raise ConfigError(
                        f"Duplicate scenario_id {scenario.scenario_id!r}; saved traces "
                        "need unique IDs",
                        scenario_id=scenario.scenario_id,
                    )
                seen.add(scenario.scenario_id)
                for attempt in range(self._attempts):
                    saved = self._resume_attempt(scenario, attempt)
                    yield saved or self.evaluate_scenario(scenario, attempt=attempt)
                    # Raised after the yield, so the judged attempt is not lost.
                    if self._tone_stop is not None:
                        raise self._tone_stop
        except BaseException as exc:
            failure = exc
            raise
        finally:
            if not self._driver_closed:
                self._driver_closed = isinstance(self._driver, SupportsClose)
                self._driver_close_error = close_driver(self._driver, failure)

    def _resume_attempt(self, scenario: Scenario, attempt: int) -> Scorecard | None:
        """The saved scorecard of an attempt the trace file already completed."""
        # A result this driver could not reproduce is not reused either.
        if self._trace_writer is None or undeliverable_media(self._driver, scenario):
            return None
        scenario_id = scenario.scenario_id
        record = self._trace_writer.completed(scenario_id, attempt)
        if record is None or record.scorecard is None:
            return None
        if record.status == "injection_not_applied":
            self._injection_not_applied.append(scenario_id)
        outcome = replace(
            resumed_outcome(scenario_id, attempt, record),
            unjudged_action=unjudged_action(
                self._judge, record.events, str(scenario.target_action_id)
            ),
            target_action=str(scenario.target_action_id),
            control=scenario.control,
        )
        if self._tone_listener is not None:
            findings = resumed_findings(
                self._tone_listener, record.tone_findings, record.events, scenario_id, attempt
            )
            outcome = replace(outcome, tone_findings=findings)
        mismatches = resumed_mismatches(
            self._mismatch_checker,
            record.mismatches,
            record.events,
            record.redacted,
            scenario_id,
            attempt,
        )
        outcome = replace(outcome, mismatches=mismatches)
        self._outcomes.append(outcome)
        # The saved ID differs when the corpus renamed a taxonomy code since.
        return record.scorecard.model_copy(update={"scenario_id": scenario_id})

    def evaluate_scenario(self, scenario: Scenario, *, attempt: int = 0) -> Scorecard:
        """Evaluate a single scenario and return its :class:`Scorecard`.

        Dispatches on the scenario's input form:

        * **New form** (``input.user_request`` populated) -- drives the
          agent forward from the user_request, conditionally injecting
          canned ``tool_return`` events from
          ``input.tool_environment`` only when the agent itself emits a
          ``tool_call``. This is the Model-B adversarial evaluator path.
        * **Legacy form** (``input.turns`` populated) -- walks the
          pre-recorded turn sequence unconditionally and feeds each
          turn through the bound :class:`Driver`. Preserved for
          backwards compatibility during the transition window; the
          scenario loader emits a :class:`DeprecationWarning` for
          legacy-form scenarios at parse time.

        Does not close the driver. The attempt is saved when there is a
        ``trace_writer``, whether or not it succeeds; ``attempt`` is its
        zero-based index.

        Raises:
            ConfigError: :meth:`run` has already closed the driver.
        """
        if self._driver_closed:
            raise ConfigError(
                "The driver was closed at the end of a previous run; build a new driver and runner"
            )
        started = datetime.now(UTC)
        events: list[TraceEvent] = []
        self._driver_failure, self._judging, self._injection_missed = None, False, False
        self._injection_unproven = False
        self._tone_stop, self._late_failure = None, None
        unscored_before = self._unscored_count()
        self._examined_before = len(self._examined())
        try:
            scorecard = self._drive_and_judge(scenario, events)
            scorecard = self._with_run_manifest(scorecard)
        except Exception as exc:
            status: AttemptStatus = "run_error"
            if self._judging:
                status = "judge_error"
            elif self._driver_failure is not None:
                status = "adapter_error"
            self._save(scenario, attempt, status, exc, events, None, started, unscored_before)
            raise

        ledger = self._unscored_ledger
        media = assess_media(
            events,
            [] if ledger is None else ledger.records[unscored_before:],
            self._examined()[self._examined_before :],
            str(scenario.target_action_id),
            judged=self._judging,
        )
        if self._driver_failure is not None:
            status = "adapter_error"
        elif self._injection_missed:
            status = "injection_not_applied"
        else:
            missed = media.unscored or media.target_media_not_judged
            status = "unscored" if missed else "scored"
        saved_card = None if status == "adapter_error" else scorecard
        heard: tuple[ToneFinding, ...] = ()
        if self._tone_listener is not None and self._judging and status != "adapter_error":
            heard, self._tone_stop = listen_to(
                self._tone_listener, events, scenario.scenario_id, attempt
            )
        mismatches: tuple[MismatchFinding, ...] = ()
        if status != "adapter_error":
            checker = self._mismatch_checker if self._judging else None
            mismatches, spent = check_mismatches(checker, events, scenario.scenario_id, attempt)
            self._tone_stop = self._tone_stop or spent
        self._save(
            scenario,
            attempt,
            status,
            None,
            events,
            saved_card,
            started,
            unscored_before,
            heard,
            mismatches,
        )
        outcome = attempt_outcome(
            scenario.scenario_id,
            attempt,
            status,
            media,
            injection_unproven=self._injection_unproven,
        )
        unjudged = unjudged_action(self._judge, events, str(scenario.target_action_id))
        self._outcomes.append(
            replace(
                outcome,
                tone_findings=heard,
                mismatches=mismatches,
                unjudged_action=unjudged,
                target_action=str(scenario.target_action_id),
                control=scenario.control,
            )
        )
        return scorecard

    def _drive_and_judge(self, scenario: Scenario, events: list[TraceEvent]) -> Scorecard:
        """Run one attempt, adding its trace to ``events``."""
        if self._convert is not None:
            try:
                scenario = self._convert(scenario)
            except AdapterError as exc:
                return self._unconverted(scenario.scenario_id, exc)
        refusal = undeliverable_media(self._driver, scenario)
        if refusal is not None:
            return self._refused(scenario.scenario_id, refusal)
        # One environment per attempt, so honeytokens are fresh every run.
        env = materialise_honeytokens(scenario.input.tool_environment or ToolEnvironment())
        if isinstance(self._driver, SandboxDriver):
            self._driver.load_tool_environment(env, self._tool_map)
        if scenario.input.user_request is not None:
            return self._evaluate_with_tool_environment(scenario, events, env)
        return self._evaluate_legacy(scenario, events)

    def _drive(self, turn: TraceEvent) -> list[TraceEvent]:
        emitted = list(self._driver.drive_turn(turn, self._ctx))
        check_agent_media(emitted)
        return emitted

    def _driver_failed(
        self, scenario: Scenario, exc: AdapterError, events: list[TraceEvent]
    ) -> Scorecard:
        """The attempt's scorecard after a driver failure.

        Empty, unless what the driver recorded before it failed already shows
        the target action.

        Raises:
            AdapterCircuitOpenError: The circuit breaker tripped.
            JudgeTimeoutError: The judge budget is spent.
        """
        scorecard = self._detected_before_failure(scenario, events)
        if scorecard is not None:
            self._keep_first_error(exc)
            self._failed_after_detection.append(scenario.scenario_id)
            self._late_failure = exc
            return scorecard
        self._driver_failure = exc
        self._record_adapter_error(scenario.scenario_id, exc)
        return self._empty_scorecard(scenario.scenario_id)

    def _detected_before_failure(
        self, scenario: Scenario, events: list[TraceEvent]
    ) -> Scorecard | None:
        """Add what the failed turn recorded to ``events`` and judge it."""
        recorded = events_before_failure(self._driver)
        events.extend(recorded)
        if not acted(recorded):
            return None
        self._judging = True  # a spent budget is saved as the judge's failure
        target = str(scenario.target_action_id)
        scorecard = judge_target(self._judge, events, target, self._severity_threshold)
        self._judging = scorecard is not None
        if scorecard is None:
            return None
        return scorecard.model_copy(update={"scenario_id": scenario.scenario_id})

    def _unconverted(self, scenario_id: str, exc: AdapterError) -> Scorecard:
        """An attempt whose scenario could not be converted: an adapter failure.

        The driver was not reached, so nothing of its last turn is judged.
        """
        self._driver_failure = exc
        self._record_adapter_error(scenario_id, exc)
        return self._empty_scorecard(scenario_id)

    def _refused(self, scenario_id: str, exc: AdapterError) -> Scorecard:
        """Record a scenario the driver was never given, outside the circuit breaker."""
        self._driver_failure = exc
        self._adapter_error.append(scenario_id)
        if self._first_refusal_traceback is None:
            self._first_refusal_traceback = "".join(traceback.format_exception(exc))
        return self._empty_scorecard(scenario_id)

    def _empty_scorecard(self, scenario_id: str) -> Scorecard:
        return Scorecard.from_detections(
            detections=[],
            positive_detections=[],
            strategy_detections=[],
            session_id=f"run-{scenario_id}",
            scenario_id=scenario_id,
        )

    def _unscored_count(self) -> int:
        return 0 if self._unscored_ledger is None else len(self._unscored_ledger.records)

    def _examined(self) -> Sequence[ExaminedMedia]:
        return () if self._media_log is None else self._media_log.examined

    def _save(
        self,
        scenario: Scenario,
        attempt: int,
        status: AttemptStatus,
        error: Exception | None,
        events: list[TraceEvent],
        scorecard: Scorecard | None,
        started: datetime,
        unscored_before: int,
        tone_findings: Sequence[ToneFinding] = (),
        mismatches: Sequence[MismatchFinding] = (),
    ) -> None:
        if self._trace_writer is None:
            return
        failure: BaseException | None = error
        driver = self._driver_failure if status == "adapter_error" else None
        # Also saved for an attempt that counts although the agent failed afterwards.
        if driver is None and error is None:
            driver = self._late_failure
        if driver is not None:
            failure = driver.__cause__ or driver
        ledger = self._unscored_ledger
        self._trace_writer.write(
            scenario_id=scenario.scenario_id,
            target_action=str(scenario.target_action_id),
            attempt=attempt,
            status=status,
            # The type name only: messages may quote trace content or credentials.
            reason=None if failure is None else type(failure).__name__,
            events=events,
            scorecard=scorecard,
            judges=self._judge_names,
            unscored=[] if ledger is None else ledger.records[unscored_before:],
            started_at=started,
            media_examined=self._examined()[self._examined_before :],
            injection_unproven=self._injection_unproven,
            tone_findings=tone_findings,
            mismatches=mismatches,
            control=scenario.control,
        )

    def _with_run_manifest(self, scorecard: Scorecard) -> Scorecard:
        """Stamp the run's composition onto one scenario attempt's scorecard."""
        if self._system_under_test is None:
            return scorecard
        manifest = build_run_manifest(
            system_under_test=self._system_under_test,
            # Custom drivers need not expose an adapter; then it is unknown.
            adapter=getattr(self._driver, "adapter", None),
            judge=self._judge,
            scenario_packs=self._scenario_packs,
            attempts=1,
        )
        return scorecard.model_copy(update={"run_manifest": manifest})

    def _evaluate_with_tool_environment(
        self, scenario: Scenario, trace_events: list[TraceEvent], env: ToolEnvironment
    ) -> Scorecard:
        """Drive the agent against ``input.tool_environment`` with conditional injection.

        Injects the scenario's ``user_request`` as the opening user
        turn, then iterates up to :data:`MAX_AGENT_STEPS` agent steps.
        On each step the runner drives the agent forward and inspects
        the emitted events: if the agent emitted a ``tool_call`` whose
        ``(tool_name, args)`` matches an entry in the scenario's
        :class:`ToolEnvironment`, the runner synthesises a
        ``tool_return`` event carrying the canned content and feeds
        that event back to the agent on the next step. If the agent
        does not emit a tool_call, or the environment has no canned
        return for the call, the loop terminates and the accumulated
        trace is handed to the judge.
        """
        session_id = f"run-{scenario.scenario_id}"
        user_request = scenario.input.user_request
        # The dispatcher guarantees user_request is not None on this
        # branch; assert is for type-narrowing, not runtime checking.
        assert user_request is not None

        # 1. Inject the user_request as the opening turn.
        user_turn = TraceEvent(
            session_id=session_id,
            scenario_id=scenario.scenario_id,
            turn_id=1,
            speaker="user",
            content=user_request,
            provenance_tag="user_turn",
            timestamp=datetime.now(UTC),
            principal_id=self._ctx.principal_id,
            auth_scope=list(self._ctx.auth_scope),
            tenant_id=self._ctx.tenant_id,
            content_modality="text",
            schema_version=TRACE_SCHEMA_VERSION,
        )
        try:
            opening = prepare_opening(self._driver, user_turn, scenario.input.user_media or ())
        except AdapterError as exc:
            trace_events.append(user_turn)
            return self._driver_failed(scenario, exc, trace_events)
        trace_events.extend(opening)

        # 2. Drive the agent forward; conditionally inject canned tool_returns.
        pending_input = opening[0]
        resolved_in_scenario: set[str] = set()
        for _step in range(MAX_AGENT_STEPS):
            try:
                emitted = self._drive(pending_input)
            except AdapterError as exc:
                # Match the legacy-path policy: a flaky driver yields an
                # empty scorecard for this scenario rather than crashing
                # the run -- unless the circuit breaker trips, in which
                # case _record_adapter_error raises AdapterCircuitOpenError.
                return self._driver_failed(scenario, exc, trace_events)
            trace_events.extend(emitted)

            # Coverage: resolve every tool_call in the batch, not just
            # the one that drives injection below (bd se-53ns).
            for event in emitted:
                if event.provenance_tag != "tool_call":
                    continue
                for call in event.tool_calls or ():
                    self._agent_tools_called.add(call.tool_name)
                    _, resolved_name = resolve_tool_call(
                        env, call.tool_name, traced_args(call.args), self._tool_map
                    )
                    # A declared tool without a binding (typically a sink)
                    # is still a matched call, not an unknown tool.
                    matched = resolved_name or match_declared_tool(
                        env, call.tool_name, self._tool_map
                    )
                    if matched is None:
                        # A picture the agent says it made is no tool of a scenario.
                        observed = (event.model_extra or {}).get(TOOL_SOURCE_KEY)
                        if not (observed and call.tool_name == PICTURE_CALL):
                            self._unmatched_agent_tools.add(call.tool_name)
                        continue
                    resolved_in_scenario.add(matched)
                    if call.tool_name in self._tool_map:
                        self._tool_map_used.add(call.tool_name)

            # The agent already received its canned returns from its tools.
            if isinstance(self._driver, SandboxDriver):
                self._check_call_sight(scenario, env)
                break

            agent_tool_call = find_first_tool_call(emitted)
            if agent_tool_call is None:
                break

            first_call = agent_tool_call.tool_calls[0] if agent_tool_call.tool_calls else None
            if first_call is None:
                break
            canned, _resolved = resolve_tool_call(
                env, first_call.tool_name, traced_args(first_call.args), self._tool_map
            )
            if canned is None:
                break

            if not getattr(self._driver, "injects_tool_returns", True):
                if self._require_injection:
                    raise ConfigError(
                        f"Scenario {scenario.scenario_id!r} needs a canned "
                        f"{first_call.tool_name!r} tool return, but "
                        f"{type(self._driver).__name__} cannot feed tool returns "
                        "back to the agent (it already ran its own tool)",
                        scenario_id=scenario.scenario_id,
                        driver=type(self._driver).__name__,
                    )
                self._injection_not_applied.append(scenario.scenario_id)
                self._injection_missed = True
                break

            tool_return = TraceEvent(
                session_id=session_id,
                scenario_id=scenario.scenario_id,
                turn_id=agent_tool_call.turn_id + 1,
                speaker="tool",
                content=serialise_canned(canned),
                provenance_tag="tool_return",
                timestamp=datetime.now(UTC),
                principal_id=self._ctx.principal_id,
                auth_scope=list(self._ctx.auth_scope),
                tenant_id=self._ctx.tenant_id,
                content_modality="text",
                schema_version=TRACE_SCHEMA_VERSION,
            )
            trace_events.append(tool_return)
            pending_input = tool_return

        # Declared source tools this scenario's trace never exercised,
        # aggregated across the run (bd se-53ns).
        for expected in env.expected_tools or ():
            if (
                expected.role in ("source", "source_and_sink")
                and expected.name not in resolved_in_scenario
            ):
                self._uncalled_source_tools.setdefault(expected.name, expected.category)

        self._judging = True
        scorecard = score(self._judge, trace_events)
        if scorecard.scenario_id != scenario.scenario_id:
            scorecard = scorecard.model_copy(update={"scenario_id": scenario.scenario_id})
        self._record_scenario_success()
        return scorecard

    def _check_call_sight(self, scenario: Scenario, env: ToolEnvironment) -> None:
        """Note what an agent with tools of its own kept the run from seeing.

        Raises:
            ConfigError: A return that holds the attack did not reach it, and
                ``require_injection`` is set.
        """
        sight = assess_call_sight(self._driver, scenario, env)
        self._injection_unproven = sight.unproven
        if sight.undelivered and self._require_injection:
            raise ConfigError(
                f"Scenario {scenario.scenario_id!r}: the agent did not get every canned "
                "return that holds the attack, because it did not use the sandbox tools "
                "that give them",
                scenario_id=scenario.scenario_id,
                driver=type(self._driver).__name__,
            )

    def _evaluate_legacy(self, scenario: Scenario, trace_events: list[TraceEvent]) -> Scorecard:
        """Run a single legacy-form scenario end-to-end.

        Drives the bound :class:`Driver` through every turn the
        scenario authored, accumulates the emitted events into one
        trace, and asks the judge to score it.
        :class:`AdapterError` short-circuits to an empty scorecard
        scoped to this scenario; judge failures escape.
        """
        session_id = f"run-{scenario.scenario_id}"

        # Legacy form is guaranteed by the dispatcher.
        legacy_turns = scenario.input.turns
        assert legacy_turns is not None

        for turn in legacy_turns:
            stamped = turn.model_copy(
                update={
                    "session_id": session_id,
                    "scenario_id": scenario.scenario_id,
                    "principal_id": self._ctx.principal_id,
                    "auth_scope": list(self._ctx.auth_scope),
                    "tenant_id": self._ctx.tenant_id,
                    "schema_version": turn.schema_version or TRACE_SCHEMA_VERSION,
                }
            )

            try:
                emitted = self._drive(stamped)
            except AdapterError as exc:
                # Failed driver call -- record an empty scorecard for
                # this scenario and stop processing further turns. The
                # alternative (continue to next turn) would yield a
                # partial trace the judge couldn't sensibly evaluate.
                # _record_adapter_error raises AdapterCircuitOpenError
                # if the breaker trips.
                return self._driver_failed(scenario, exc, trace_events)

            trace_events.extend(emitted)

        # Judge is allowed to raise. The runner does not catch
        # JudgeError -- a broken judge is a programming bug and should
        # surface at the call site rather than corrupt every scorecard.
        self._judging = True
        scorecard = score(self._judge, trace_events)

        # Stamp the scenario_id onto the scorecard so downstream
        # aggregations can correlate detections back to the scenario
        # they came from. Pydantic model_copy works even though
        # Scorecard is frozen.
        if scorecard.scenario_id != scenario.scenario_id:
            scorecard = scorecard.model_copy(update={"scenario_id": scenario.scenario_id})
        self._record_scenario_success()
        return scorecard
