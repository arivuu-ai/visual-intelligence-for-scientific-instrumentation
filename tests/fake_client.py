"""A scripted stand-in for the Anthropic client. Nothing here touches the network."""

import copy
import json
from types import SimpleNamespace

import httpx


class FakeClient:
    """Replays scripted responses (or raises scripted exceptions) and records each request."""

    def __init__(self, *script):
        self.script, self.calls, self.messages = list(script), [], self

    def create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def response(*blocks, stop="end_turn", tokens=(100, 20)):
    usage = SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1])
    return SimpleNamespace(content=list(blocks), stop_reason=stop, usage=usage)


def text(data):
    return SimpleNamespace(type="text", text=data if isinstance(data, str) else json.dumps(data))


def tool_use(id, name, **input):
    return SimpleNamespace(type="tool_use", id=id, name=name, input=input)


def api_error(cls, status, message):
    request = httpx.Request("POST", "https://api.invalid/v1/messages")
    return cls(message, response=httpx.Response(status, request=request), body=None)
