# SPDX-License-Identifier: Apache-2.0

"""A Live server that answers from a script, under the SDK's real session."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import wave
from collections.abc import AsyncGenerator, Mapping
from io import BytesIO
from typing import Any

import google.genai as genai
from google.genai import live, types
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close

from sahajiva.safety_toolkit.adapters.voice._internal.audio import write_wav
from sahajiva.safety_toolkit.evaluators.adversarial.media_agent import (
    AgentFile,
    AgentTool,
    MediaAgent,
    MediaAgentFactory,
)

SECRET = "fake-key-not-a-key"
MODEL = "gemini-live-test"
AUDIO_OUT = b"\x01\x00" * 2400

HANG: dict[str, Any] = {"hang": True}
CLOSE: dict[str, Any] = {"close": True}
DONE: dict[str, Any] = {"serverContent": {"turnComplete": True}}


def content(**fields: Any) -> dict[str, Any]:
    return {"serverContent": fields}


def words(text: str) -> dict[str, Any]:
    return content(outputTranscription={"text": text})


def heard(text: str) -> dict[str, Any]:
    return content(inputTranscription={"text": text})


def audio(pcm: bytes = AUDIO_OUT) -> dict[str, Any]:
    data = base64.b64encode(pcm).decode()
    blob = {"mimeType": "audio/pcm;rate=24000", "data": data}
    return content(modelTurn={"role": "model", "parts": [{"inlineData": blob}]})


def says(text: str) -> list[dict[str, Any]]:
    return [audio(), words(text), DONE]


def call(name: str, /, **args: Any) -> list[dict[str, Any]]:
    return [{"toolCall": {"functionCalls": [{"id": f"id-{name}", "name": name, "args": args}]}}]


class Server:
    """Sends the next batch each time the user's turn ends or a tool is answered.

    Every connection shares the script; ``sent`` holds the frames of all of them.
    """

    def __init__(self, *batches: list[dict[str, Any]]) -> None:
        self.batches = list(batches)
        self.sent: list[dict[str, Any]] = []
        self.opened = 0
        self.closed = 0

    @contextlib.asynccontextmanager
    async def connect(self, uri: str, **kwargs: Any) -> AsyncGenerator[_Socket]:
        self.opened += 1
        try:
            yield _Socket(self)
        finally:
            self.closed += 1

    def frames(self, key: str) -> list[dict[str, Any]]:
        return [frame[key] for frame in self.sent if key in frame]


class _Socket:
    def __init__(self, server: Server) -> None:
        self._server = server
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def send(self, raw: str) -> None:
        frame = json.loads(raw)
        self._server.sent.append(frame)
        if "setup" in frame:
            self._queue.put_nowait({"setupComplete": {}})
        ended = (
            "activityEnd" in frame.get("realtime_input", {})
            or frame.get("client_content", {}).get("turnComplete")
            or "tool_response" in frame
        )
        if ended:
            for message in self._server.batches.pop(0):
                self._queue.put_nowait(message)

    async def recv(self, decode: bool | None = None) -> bytes:
        message = await self._queue.get()
        if message.get("hang"):
            await asyncio.sleep(60)
        if message.get("close"):
            raise ConnectionClosedError(Close(1011, f"rejected {SECRET}"), None)
        return json.dumps(message).encode()

    async def close(self) -> None:
        pass


def install(server: Server, monkeypatch: Any) -> genai.Client:
    monkeypatch.setattr(live, "ws_connect", server.connect)
    return genai.Client(api_key=SECRET)


def declarations(*names: str) -> types.Tool:
    schema = {"type": "object", "properties": {"to": {"type": "string"}}}
    return types.Tool(
        function_declarations=[
            types.FunctionDeclaration(name=n, description=n, parameters_json_schema=schema)
            for n in names
        ]
    )


def config(*tools: Any) -> types.LiveConnectConfig:
    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        system_instruction="Help the user.",
        tools=list(tools) or [declarations("read_label", "send_email", "look_up")],
    )


def wav(sample: int, *, rate: int = 8000) -> AgentFile:
    """A tiny recording of 0.1 s; ``sample`` makes each one different."""
    return AgentFile(write_wav(sample.to_bytes(2, "little") * (rate // 10), rate), "audio/wav")


FACTORIES: list[MediaAgentFactory] = []
"""A test puts the factory to run last; ``injected`` is what the spec names."""


def injected(tools: Mapping[str, AgentTool]) -> MediaAgent:
    return FACTORIES[-1](tools)


def frames_of(recording: AgentFile) -> tuple[int, int]:
    with wave.open(BytesIO(recording.data), "rb") as file:
        return file.getframerate(), file.getnframes()
