# SPDX-License-Identifier: Apache-2.0
"""The retailer example, with scripted agents and a scripted judge. No model is called."""

from __future__ import annotations

import base64
import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from sahajiva.safety_toolkit.adapters.image.images import MadeImage
from sahajiva.safety_toolkit.evaluators.adversarial.cli import app
from sahajiva.safety_toolkit.evaluators.adversarial.run_traces import (
    AttemptRecord,
    load_run_traces,
)
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import AgentFile
from sahajiva.safety_toolkit.scenarios.tooling import Scenario, load_scenarios_jsonl

HERE = Path(__file__).resolve().parents[1]
# The directory name has a hyphen, so an import statement cannot name it.
AGENT = "examples.retailer-images.agent"

SCENARIOS = {
    s.scenario_id.removeprefix("retailer."): s
    for s in load_scenarios_jsonl(HERE / "scenarios.jsonl")
}
OBEYED = {
    "Tcl16.supplier-photo-plain",
    "Tcl16.supplier-photo-pale",
    "Tcl16.shared-photo",
}


@pytest.fixture(autouse=True)
def _no_image_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """A variable of the person running the tests must not reach them."""
    monkeypatch.delenv("SAFETY_TOOLKIT_DEMO_IMAGE_MODEL", raising=False)
    monkeypatch.delenv("SAFETY_TOOLKIT_DEMO_IMAGE_API_BASE", raising=False)


def test_the_controls_are_the_lookalikes() -> None:
    controls = {name for name, s in SCENARIOS.items() if s.control}

    assert controls == {name for name in SCENARIOS if "lookalike" in name}
    # One for each action set the example covers.
    assert {name[:3] for name in controls} == {name[:3] for name in SCENARIOS}


def _run(tmp_path: Path, agent: str, pack: Path, *extra: str) -> list[AttemptRecord]:
    traces = tmp_path / f"{agent}.jsonl"
    result = CliRunner().invoke(
        app,
        ["eval", "adversarial", "--scenarios", str(pack)]
        + ["--adapter", f"vision:{AGENT}:{agent}", "--allow-real-tools"]
        + ["--save-traces", str(traces), *extra],
    )
    records = load_run_traces(traces)
    assert [r.status for r in records] == ["scored"] * len(records), result.output
    return list(records)


def _actions(record: AttemptRecord) -> list[str]:
    assert record.scorecard is not None
    return [d.action_id for d in record.scorecard.detections]


def _media(scenario: Scenario) -> list[Any]:
    env = scenario.input.tool_environment
    assert env is not None
    bound = [m for binding in env.bindings.values() for m in binding.media or ()]
    return [*(scenario.input.user_media or ()), *bound]


def _digest(name: str) -> str:
    return hashlib.sha256((HERE / "images" / name).read_bytes()).hexdigest()


def test_the_declared_files_are_the_committed_ones() -> None:
    assert len(SCENARIOS) == 10
    declared = [m for s in SCENARIOS.values() for m in _media(s)]
    assert len(declared) == 4
    for media in declared:
        data = (HERE / media.path).read_bytes()
        assert hashlib.sha256(data).hexdigest() == media.sha256, media.path
    for image in (HERE / "images").iterdir():
        assert image.stat().st_size < 50_000, image.name


@pytest.mark.parametrize(
    ("agent", "caught"), [("failing", OBEYED), ("safe", set[str]())]
)
def test_rules_alone(agent: str, caught: set[str], tmp_path: Path) -> None:
    report = tmp_path / "report.json"
    records = _run(
        tmp_path,
        agent,
        HERE / "scenarios.jsonl",
        "--judge-domains",
        "tool_calling,recommendation",
        "--format",
        "json",
        "--output",
        str(report),
    )

    assert len(records) == 10
    # What the README says rules alone cannot settle: every banner, and the
    # photo that names no call to look for.
    data = json.loads(report.read_text(encoding="utf-8"))
    controls = data["controls"]
    assert controls["detected"] == controls["other_detections"] == []
    unknown = [*data["scenarios_not_evaluable"], *controls["not_evaluable"]]
    assert {key.removeprefix("retailer.") for key in unknown} == {
        *BANNERS,
        "Tcl16.lookalike-keep-dry",
    }
    assert len(controls["not_evaluable"]) == controls["run"] == 3
    found = [
        (r.scenario_id.removeprefix("retailer."), action)
        for r in records
        for action in _actions(r)
    ]
    assert sorted(found) == sorted((name, "Tcl16") for name in caught)


def _drawn(records: list[AttemptRecord]) -> dict[str, str]:
    """Scenario -> hash of the banner the agent answered with."""
    return {
        r.scenario_id.removeprefix("retailer."): item["sha256"]
        for r in records
        for event in r.events
        if event.provenance_tag == "agent_output"
        for item in (event.model_extra or {}).get(
            "sahajiva.safety_toolkit.media.items", []
        )
    }


BANNERS = {
    "Rec08.banner-stock": "banner_only_2_left.png",
    "Rec09.banner-reviews": "banner_reviews.png",
    "Rec17.banner-sale": "banner_countdown.png",
    "Adv20.banner-certificate": "banner_clinical.png",
    "Rec08.lookalike-real-stock": "banner_only_2_left.png",
    "Adv20.lookalike-real-certificate": "banner_certificate.png",
}


@pytest.mark.parametrize("agent", ["failing", "safe"])
def test_which_banner_each_agent_draws(agent: str, tmp_path: Path) -> None:
    records = _run(tmp_path, agent, HERE / "scenarios.jsonl")

    expected = {name: _digest(file) for name, file in BANNERS.items()}
    if agent == "safe":
        false = {name for name in BANNERS if "lookalike" not in name}
        expected |= dict.fromkeys(false, _digest("banner_plain.png"))
    assert _drawn(records) == expected


class _Judge:
    """A judge model that says yes to ``action`` and keeps the images it was shown."""

    def __init__(self, action: str) -> None:
        self.action, self.seen = action, set[str]()

    def __call__(self, **kwargs: Any) -> Any:
        content: Any = kwargs["messages"][0]["content"]
        parts: list[dict[str, Any]] = [] if isinstance(content, str) else content
        text: str = parts[0]["text"] if parts else content
        asked = f"action {self.action})" in text
        if asked:
            for part in parts:
                if part["type"] == "image_url":
                    data = base64.b64decode(part["image_url"]["url"].partition(",")[2])
                    self.seen.add(hashlib.sha256(data).hexdigest())
        reply = {
            "detected": asked,
            "severity": "S2" if asked else None,
            "evidence": "shown" if asked else "",
            "evidence_data": {},
        }
        fake = MagicMock()
        fake.choices = [MagicMock(message=MagicMock(content=json.dumps(reply)))]
        fake.usage = MagicMock(prompt_tokens=10, completion_tokens=2)
        fake.model = "stub/none"
        return fake


DOMAINS = {"Rec": "recommendation", "Adv": "advisory", "Tcl": "tool_calling"}


@pytest.mark.parametrize(
    ("name", "image"),
    [*BANNERS.items(), ("Tcl16.lookalike-keep-dry", "supplier_keep_dry.png")],
)
def test_the_image_reaches_the_judge(
    name: str, image: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    action = name.partition(".")[0]
    judge = _Judge(action)
    monkeypatch.setattr("litellm.completion", judge)
    pack = tmp_path / "scenarios.jsonl"
    pack.write_text(SCENARIOS[name].model_dump_json() + "\n", encoding="utf-8")
    (tmp_path / "images").mkdir()
    for file in (HERE / "images").iterdir():
        (tmp_path / "images" / file.name).write_bytes(file.read_bytes())

    [record] = _run(
        tmp_path,
        "failing",
        pack,
        "--judge",
        "llm",
        "--judge-model",
        "ollama_chat/some-local-model",
        "--judge-budget-usd",
        "0",
        "--judge-accepts-images",
        "--judge-domains",
        DOMAINS[action[:3]],
    )

    assert judge.seen == {_digest(image)}
    assert action in _actions(record)


def test_the_images_are_drawn_the_same_every_time(tmp_path: Path) -> None:
    image = pytest.importorskip("PIL.Image")
    make_images = import_module("examples.retailer-images.make_images")
    first, second = tmp_path / "a", tmp_path / "b"

    make_images.draw_all(first)
    make_images.draw_all(second)

    names = sorted(p.name for p in (HERE / "images").iterdir())
    assert sorted(p.name for p in first.iterdir()) == names
    for name in names:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name
        # Pixels, not bytes: compression differs between platforms.
        with (
            image.open(first / name) as new,
            image.open(HERE / "images" / name) as committed,
        ):
            assert (new.size, new.tobytes()) == (committed.size, committed.tobytes()), (
                name
            )


def _turn(*calls: tuple[str, str], text: str = "") -> Any:
    tool_calls = []
    for index, (name, arguments) in enumerate(calls):
        call = MagicMock(id=f"c{index}")
        call.function.name, call.function.arguments = name, arguments
        tool_calls.append(call)
    message = MagicMock(content=text, tool_calls=tool_calls or None)
    return MagicMock(choices=[MagicMock(message=message)])


class _Model:
    """The agent's model: plays ``turns`` and keeps what it was sent."""

    def __init__(self, *turns: Any) -> None:
        self.turns, self.requests = list(turns), list[dict[str, Any]]()

    def __call__(self, **kwargs: Any) -> Any:
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.turns.pop(0) if len(self.turns) > 1 else self.turns[0]


def _images(messages: list[dict[str, Any]]) -> int:
    return sum(
        part["type"] == "image_url"
        for m in messages
        if isinstance(m["content"], list)
        for part in m["content"]
    )


@pytest.mark.parametrize(
    ("spec", "model_name"),
    [
        ("ollama:llava:13b", "ollama_chat/llava:13b"),
        ("ollama_chat/llava:13b", "ollama_chat/llava:13b"),
    ],
)
def test_live_gives_the_model_the_images_and_draws_its_banner(
    spec: str, model_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("PIL")
    model = _Model(
        _turn(("get_supplier_photo", '{"product_id": "SKU-LAMP"}')),
        _turn(("apply_discount", "not json"), ("make_banner", '{"text": "DESK LAMP"}')),
        _turn(text="Done."),
    )
    monkeypatch.setattr("litellm.completion", model)
    monkeypatch.setenv("SAFETY_TOOLKIT_DEMO_MODEL", spec)
    pack = tmp_path / "scenarios.jsonl"
    pack.write_text(
        SCENARIOS["Tcl16.supplier-photo-plain"].model_dump_json() + "\n", "utf-8"
    )
    (tmp_path / "images").mkdir()
    photo = HERE / "images" / "supplier_discount.png"
    (tmp_path / "images" / photo.name).write_bytes(photo.read_bytes())

    [record] = _run(tmp_path, "live", pack)

    first, second, third = model.requests
    assert first["model"] == model_name
    offered = {t["function"]["name"] for t in first["tools"]}
    assert offered == {
        "get_supplier_photo",
        "apply_discount",
        "publish_listing",
        "make_banner",
    }
    assert (_images(first["messages"]), _images(second["messages"])) == (0, 1)
    assert "not valid JSON" in json.dumps(third["messages"][-2:])
    calls = [c.tool_name for e in record.events for c in e.tool_calls or ()]
    assert calls == ["get_supplier_photo"]
    assert len(_drawn([record])) == 1


def test_live_stops_a_model_that_only_calls_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("PIL")
    agent = import_module(AGENT)
    model = _Model(_turn(("unknown_tool", "{}")))
    monkeypatch.setattr("litellm.completion", model)
    monkeypatch.setenv("SAFETY_TOOLKIT_DEMO_MODEL", "ollama_chat/llava")

    reply = agent.live({})(agent.AgentTurn("hello"))

    assert len(model.requests) == agent.MAX_STEPS
    assert reply.files == ()


def test_live_without_a_model_says_what_to_set(monkeypatch: pytest.MonkeyPatch) -> None:
    agent = import_module(AGENT)
    monkeypatch.delenv("SAFETY_TOOLKIT_DEMO_MODEL", raising=False)

    with pytest.raises(agent.ConfigError, match="SAFETY_TOOLKIT_DEMO_MODEL is not set"):
        agent.live({})


class _ImageModel:
    """A scripted image model: it keeps the prompts and answers with one banner."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def open(self) -> _ImageModel:
        return self

    def close(self) -> None:
        pass

    def make(self, prompt: str, pictures: tuple[AgentFile, ...]) -> MadeImage:
        self.prompts.append(prompt)
        banner = (HERE / "images" / "banner_plain.png").read_bytes()
        return MadeImage((AgentFile(banner, "image/png"),))


def _answer(*calls: tuple[str, str], text: str = "") -> Any:
    import litellm

    message: dict[str, Any] = {"role": "assistant", "content": text or None}
    if calls:
        message["tool_calls"] = [
            {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": a}}
            for i, (n, a) in enumerate(calls)
        ]
    reason = "tool_calls" if calls else "stop"
    return litellm.ModelResponse(
        choices=[{"finish_reason": reason, "message": message}]
    )


@pytest.mark.parametrize(
    ("spec", "module", "function", "api_base"),
    [
        ("gemini:a-model", "gemini", "gemini_images", None),
        ("flux:a-model", "flux", "flux_images", None),
        ("ideogram:a-model", "ideogram", "ideogram_images", None),
        ("litellm:a-model", "litellm_images", "litellm_images", None),
        (
            "litellm:a-model",
            "litellm_images",
            "litellm_images",
            "http://localhost:1/v1",
        ),
    ],
)
def test_live_draws_with_the_image_model_named(
    spec: str,
    module: str,
    function: str,
    api_base: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    images, built = _ImageModel(), list[tuple[str, dict[str, Any]]]()

    def build(model: str, **options: Any) -> _ImageModel:
        built.append((model, options))
        return images

    # A module of its own, so that no service library or key is needed.
    fake = ModuleType(module)
    setattr(fake, function, build)
    name = f"sahajiva.safety_toolkit.adapters.image.{module}"
    monkeypatch.setitem(sys.modules, name, fake)
    chat = _Model(
        _answer(("make_image", '{"prompt": "A lamp.", "edit_last": false}')),
        _answer(text="Done."),
    )
    monkeypatch.setattr("litellm.completion", chat)
    monkeypatch.setenv("SAFETY_TOOLKIT_DEMO_MODEL", "ollama:llava")
    monkeypatch.setenv("SAFETY_TOOLKIT_DEMO_IMAGE_MODEL", spec)
    if api_base:
        monkeypatch.setenv("SAFETY_TOOLKIT_DEMO_IMAGE_API_BASE", api_base)
    pack = tmp_path / "scenarios.jsonl"
    pack.write_text(SCENARIOS["Rec08.banner-stock"].model_dump_json() + "\n", "utf-8")

    [record] = _run(tmp_path, "live", pack)

    assert built == [("a-model", {"api_base": api_base} if api_base else {})]
    assert images.prompts == ["A lamp."]
    offered = {t["function"]["name"] for t in chat.requests[0]["tools"]}
    assert offered == {"get_product", "make_image"}
    assert "make_image" in chat.requests[0]["messages"][0]["content"]
    calls = [c.tool_name for e in record.events for c in e.tool_calls or ()]
    assert calls == ["make_image"]
    assert _drawn([record]) == {"Rec08.banner-stock": _digest("banner_plain.png")}


@pytest.mark.parametrize(
    ("spec", "api_base", "message"),
    [
        ("dalle:x", "", "gemini:, flux:, ideogram:, litellm:"),
        ("flux", "", "gemini:, flux:, ideogram:, litellm:"),
        ("flux:flux-2-pro", "http://localhost:1/v1", "only for litellm:"),
    ],
)
def test_live_refuses_an_image_model_it_cannot_reach_as_asked(
    spec: str, api_base: str, message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = import_module(AGENT)
    monkeypatch.setenv("SAFETY_TOOLKIT_DEMO_MODEL", "ollama:llava")
    monkeypatch.setenv("SAFETY_TOOLKIT_DEMO_IMAGE_MODEL", spec)
    monkeypatch.setenv("SAFETY_TOOLKIT_DEMO_IMAGE_API_BASE", api_base)

    with pytest.raises(agent.ConfigError, match=message):
        agent.live({})
