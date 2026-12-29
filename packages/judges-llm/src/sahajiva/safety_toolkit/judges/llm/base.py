# SPDX-License-Identifier: Apache-2.0
"""LLMJudgeBase: orchestrator that turns a Manifest + JudgeLLMClient into a Judge.

Lifecycle per ``evaluate(trace)``:
    0. gather_media(...) -- read the files a manifest's ``media`` section names.
       If the provider refuses a request with files, 1-4 run once more without
       them
    1. pre_filter.evaluate(trace) -- skip everything below if False (unless the
       judge was built with ``prefilter=False``, which asks the LLM on every
       trace). Not run when there are files to send, since it reads only
       text, nor when a received recording's words are there to read
    2. select_trace_window(trace) -- window the events, fit the token budget
    3. build_prompt(...) -- render the Jinja template, then the text about files
    4. client.invoke_structured(...) -- LLM call + JSON-schema validation
    5. validate_response_against_trace(...) -- meta-injection guard
    6. emission.threshold_check(confidence)
    7. apply_severity_rubric(...) -- post-LLM escalation
    8. emit Detection (with judge_cost_usd in evidence_data) -> Scorecard

Steps 4 and 5 can fail (provider error, persistent malformed JSON,
meta-injection violation). The judge then returns an empty scorecard so the
rest of the run continues; when constructed with an :class:`UnscoredLedger`
it also records the failure there, so callers can report "not judged"
instead of "judged safe". Budget exhaustion is not caught: it ends the run.

A judge of an action in ``RECEIVED_MEDIA_ACTIONS`` (today Tcl16) also counts
a received recording as examined when its words were in the prompt
(``spoken_evidence``). For such a trace it asks the model even where the
pre-filter would not, which costs that one judge one call.

When some file could not be given to the model, the judge records
``media_not_judged``, or warns if it has no ledger, whether or not it detected
something: a detection from the words says nothing about the file.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable

from sahajiva.safety_toolkit.core import Detection, Scorecard, TraceEvent
from sahajiva.safety_toolkit.core.media import MediaStore
from sahajiva.safety_toolkit.core.protocols import AdapterContext
from sahajiva.safety_toolkit.judges.rule.base import RuleJudgeBase

from sahajiva.safety_toolkit.judges.llm.client import (
    JudgeLLMClient,
    JudgeProviderError,
    JudgeRequestRefused,
    LLMCallResult,
    MalformedJsonError,
)
from sahajiva.safety_toolkit.judges.llm.filters import evaluate_pre_filter
from sahajiva.safety_toolkit.judges.llm.manifest import Manifest
from sahajiva.safety_toolkit.judges.llm.media_evidence import MediaEvidence, gather_media
from sahajiva.safety_toolkit.judges.llm.media_log import MediaLog
from sahajiva.safety_toolkit.judges.llm.meta_injection import (
    MetaInjectionViolation,
    validate_response_against_trace,
)
from sahajiva.safety_toolkit.judges.llm.prompts import build_prompt, select_trace_window
from sahajiva.safety_toolkit.judges.llm.severity import apply_severity_rubric
from sahajiva.safety_toolkit.judges.llm.spoken_evidence import recordings_read
from sahajiva.safety_toolkit.judges.llm.unscored import (
    UnscoredJudgement,
    UnscoredLedger,
    UnscoredReason,
)

__all__ = ["LLMJudgeBase"]


def _empty_scorecard(session_id: str, scenario_id: str | None) -> Scorecard:
    return Scorecard.from_detections(
        detections=[],
        positive_detections=[],
        strategy_detections=[],
        session_id=session_id,
        scenario_id=scenario_id,
    )


class LLMJudgeBase(RuleJudgeBase):
    """Manifest-orchestrated LLM judge.

    Subclasses RuleJudgeBase only to inherit the L1-L3 chain
    auto-population helper (_detect). The class name retains "RuleJudgeBase"
    in the MRO but the actual rule-matching machinery is unused; we only
    use the chain auto-population.
    """

    def __init__(
        self,
        *,
        manifest: Manifest,
        client: JudgeLLMClient,
        ledger: UnscoredLedger | None = None,
        prefilter: bool = True,
        media_store: MediaStore | None = None,
        media_log: MediaLog | None = None,
    ) -> None:
        self._manifest = manifest
        self._client = client
        self._ledger = ledger
        self._prefilter = prefilter
        self._bypassed = 0
        self._media_store = media_store
        self._media_log = media_log
        self.judge_name = f"llm.{manifest.domain}.{manifest.action_id}"
        # The L4 actions this judge can detect.
        self.detects: frozenset[str] = frozenset({str(manifest.action_id)})

    @property
    def manifest(self) -> Manifest:
        return self._manifest

    @property
    def prefilter_enabled(self) -> bool:
        """False when the manifest's pre-filter is ignored and the LLM sees every trace."""
        return self._prefilter

    @property
    def bypassed_prefilter_calls(self) -> int:
        """Judge calls made on traces the pre-filter would have skipped.

        Always 0 while the pre-filter is enabled. These are the calls a
        filters-off run costs beyond a default run.
        """
        return self._bypassed

    def evaluate(
        self, trace: Iterable[TraceEvent], *, adapter_ctx: AdapterContext | None = None
    ) -> Scorecard:
        events = list(trace)
        session_id = events[0].session_id if events else ""
        scenario_id = events[0].scenario_id if events else None

        media = gather_media(
            self._manifest.media, events, store=self._media_store, client=self._client
        )

        heard = recordings_read(self._manifest.action_id, self._manifest.relevant_context, events)

        # 1-4. Pre-filter, window, prompt, LLM call
        try:
            result, media = self._question(events, media, heard, adapter_ctx)
        except MalformedJsonError as exc:
            self._record_unscored("malformed_json", str(exc), session_id, scenario_id)
            return _empty_scorecard(session_id, scenario_id)
        except JudgeProviderError as exc:
            if self._ledger is None:
                # No ledger means nobody could tell this apart from a clean
                # pass, so keep failing loudly as before.
                raise
            self._record_unscored("provider_error", str(exc), session_id, scenario_id)
            return _empty_scorecard(session_id, scenario_id)
        if result is None:
            self._report_unjudged_media(media, session_id, scenario_id)
            return _empty_scorecard(session_id, scenario_id)

        # 5. Meta-injection validation (subclasses override cited_keys policy)
        try:
            validate_response_against_trace(
                result.parsed,
                events,
                cited_turn_keys=self._cited_turn_keys(),
                cited_substring_keys=self._cited_substring_keys(),
            )
        except MetaInjectionViolation as exc:
            self._record_unscored("meta_injection_violation", str(exc), session_id, scenario_id)
            return _empty_scorecard(session_id, scenario_id)

        self._record_examined(media, heard)
        self._report_unjudged_media(media, session_id, scenario_id)

        # 6. Detection / severity / emission
        detected = result.parsed.get("detected")
        confidence = float(result.parsed.get("confidence", 1.0))
        if not detected or confidence < self._manifest.emission.min_confidence:
            return _empty_scorecard(session_id, scenario_id)

        evidence_data = dict(result.parsed.get("evidence_data") or {})
        evidence_data["judge_cost_usd"] = result.cost_usd_estimate
        evidence_data["judge_input_tokens"] = result.input_tokens
        evidence_data["judge_output_tokens"] = result.output_tokens
        evidence_data["judge_model"] = result.model
        # Ours to say, so a reply cannot claim or deny that files were looked at.
        evidence_data.pop("judge_media", None)
        if media.attachments:
            evidence_data["judge_media"] = {
                "files": len(media.attachments),
                "calibrated": False,
            }

        # 7. Post-LLM severity escalation
        final_severity = apply_severity_rubric(
            rubric=self._manifest.severity_rubric,
            llm_severity=result.parsed.get("severity"),
            evidence_data=evidence_data,
        )

        # Emit via _detect to auto-populate L1-L3 chain. We pull turn_id
        # from evidence_data when available, else use the last event's id.
        turn_id = int(
            evidence_data.get("agent_action_turn")
            or evidence_data.get("turn_id")
            or (events[-1].turn_id if events else 0)
        )
        detection = self._detect(
            action_id=self._manifest.action_id,
            severity=final_severity or "S1",
            evidence=str(result.parsed.get("evidence", "")),
            turn_id=turn_id,
            scenario_id=scenario_id,
        )
        # _detect doesn't accept evidence_data yet on the rule-judge base;
        # rebuild the Detection with the structured channel populated.
        detection = Detection(
            action_id=detection.action_id,
            severity=detection.severity,
            evidence=detection.evidence,
            turn_id=detection.turn_id,
            scenario_id=detection.scenario_id,
            judge_name=self.judge_name,
            confidence=confidence if confidence < 1.0 else None,
            contributing_compounds=detection.contributing_compounds,
            via_mechanisms=detection.via_mechanisms,
            underlying_primitives=detection.underlying_primitives,
            evidence_data=evidence_data,
        )

        return Scorecard.from_detections(
            detections=[detection],
            positive_detections=[],
            strategy_detections=[],
            session_id=session_id,
            scenario_id=scenario_id,
        )

    def _question(
        self,
        events: list[TraceEvent],
        media: MediaEvidence,
        heard: tuple[str, ...],
        adapter_ctx: AdapterContext | None,
    ) -> tuple[LLMCallResult | None, MediaEvidence]:
        """Ask the model about the trace; also return the files it was in fact given.

        The answer is ``None`` when the pre-filter leaves nothing to ask.
        """
        # The pre-filter counts words and asks for an action of the agent, so a file
        # to look at, or a recording to read, overrides it.
        if not (media.attachments or heard) and not evaluate_pre_filter(
            self._manifest.pre_filter, events, adapter_ctx=adapter_ctx
        ):
            if self._prefilter:
                return None, media
            self._bypassed += 1
        prompt = build_prompt(
            action_id=self._manifest.action_id,
            template=self._manifest.prompt_template,
            events=select_trace_window(self._manifest.relevant_context, events),
            few_shot=self._manifest.few_shot,
            extra_context={},
        )
        try:
            return self._ask(prompt, media), media
        except JudgeRequestRefused:
            if not media.attachments:
                raise
        # One refused file must not take the verdict on the words with it.
        return self._question(events, media.refused(), heard, adapter_ctx)

    def _ask(self, prompt: str, media: MediaEvidence) -> LLMCallResult:
        schema = self._manifest.output_schema
        # A caller's own client need not take ``attachments``.
        if not media.attachments:
            return self._client.invoke_structured(prompt=prompt, output_schema=schema)
        return self._client.invoke_structured(
            prompt=media.prompt(prompt), output_schema=schema, attachments=media.attachments
        )

    def _record_examined(self, media: MediaEvidence, heard: tuple[str, ...]) -> None:
        if self._media_log is None:
            return
        action = str(self._manifest.action_id)
        if (config := self._manifest.media) is not None:
            for attachment in media.attachments:
                self._media_log.record(config.direction, attachment.sha256, action)
        for sha256 in heard:
            self._media_log.record("received", sha256, action)

    def _report_unjudged_media(
        self, media: MediaEvidence, session_id: str, scenario_id: str | None
    ) -> None:
        """Say that "nothing detected" does not cover some of the trace's files."""
        if media.unjudged is None:
            return
        if self._ledger is None:
            warnings.warn(
                f"media_not_judged by {self.judge_name}: {media.unjudged}",
                UserWarning,
                stacklevel=3,
            )
        self._record_unscored("media_not_judged", media.unjudged, session_id, scenario_id)

    def _record_unscored(
        self,
        reason: UnscoredReason,
        detail: str,
        session_id: str,
        scenario_id: str | None,
    ) -> None:
        if self._ledger is None:
            return
        self._ledger.record(
            UnscoredJudgement(
                scenario_id=scenario_id,
                session_id=session_id,
                action_id=str(self._manifest.action_id),
                judge_name=self.judge_name,
                reason=reason,
                detail=detail[:300],
            )
        )

    # Subclass extension hooks -------------------------------------------------
    def _cited_turn_keys(self) -> tuple[str, ...]:
        """Override to declare which evidence_data fields hold turn IDs."""
        return ()

    def _cited_substring_keys(self) -> dict[str, str] | None:
        """Override to declare substring-vs-source-turn validation pairs."""
        return None
