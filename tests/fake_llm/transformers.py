"""A stand-in for Hugging Face `transformers`, used only by test_routing.py.

Qwen3-4B is an 8 GB download and, on a machine without a GPU, minutes per turn. But the model's
only job in this app is to emit a JSON routing object, so replaying canned routing JSON exercises
every line of Homework2.py downstream of the model -- the guards, the tool routing, the
conversation memory, the MCP calls and the printing -- against the real RDKit and the real MCP
server.

This file sits in tests/fake_llm/ and is reachable only when a test puts that directory on
PYTHONPATH. It must never be importable from the repository root, where it would shadow the real
`transformers` for the real app.

The canned replies are passed in as a JSON list in FAKE_LLM_RESPONSES and returned one per turn.

Extra credit (tone): the app makes a second, separate generation for a tone-matched opening line.
Those calls are recognised by their system prompt and answered from FAKE_LLM_OPENERS (a JSON list,
default empty, in which case "" is returned and the app uses its fixed line), so they never consume
a routing reply.
"""
import json
import os

_QUEUE = list(json.loads(os.environ.get("FAKE_LLM_RESPONSES", "[]")))
_OPENERS = list(json.loads(os.environ.get("FAKE_LLM_OPENERS", "[]")))
_OPENER_PROMPT_START = "You write the opening line"


class _Ids:
    #: Homework2.py slices the generated tokens with inputs.input_ids.shape[1].
    shape = (1, 0)


class _Inputs(dict):
    """Mapping AND attribute access, like the real BatchEncoding.

    Homework2.py needs both: `model.generate(**inputs)` unpacks it as a mapping, and
    `inputs.input_ids.shape[1]` reads it as an attribute.
    """

    def to(self, device):
        return self

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


class _Generated:
    """Homework2.py indexes this as output[0, n:] before decoding it."""

    def __getitem__(self, key):
        return None


class _Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        self._opener_call = messages[0]["content"].startswith(_OPENER_PROMPT_START)
        # Returned so a test could assert on the prompt; the stub itself ignores it.
        return json.dumps(messages)

    def __call__(self, text, return_tensors=None, **kwargs):
        inputs = _Inputs()
        inputs["input_ids"] = _Ids()
        return inputs

    def decode(self, tokens, skip_special_tokens=True, **kwargs):
        if getattr(self, "_opener_call", False):
            return _OPENERS.pop(0) if _OPENERS else ""
        if not _QUEUE:
            raise AssertionError(
                "the app asked the model for more turns than the test supplied canned replies for"
            )
        return _QUEUE.pop(0)


class _Model:
    def to(self, device):
        return self

    def generate(self, **kwargs):
        return _Generated()


class AutoTokenizer:
    @staticmethod
    def from_pretrained(model_id, *args, **kwargs):
        return _Tokenizer()


class AutoModelForCausalLM:
    @staticmethod
    def from_pretrained(model_id, *args, **kwargs):
        return _Model()
