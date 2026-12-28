"""Chat with a local GGUF model through llama-cpp-python.

The defaults suit Qwen3.5-4B as downloaded by LM Studio; any GGUF chat model
with a built-in chat template works.

From Python::

    from llama_chat import ChatSession

    chat = ChatSession(system_prompt="You are a concise assistant.")
    print(chat.ask("What is a GGUF file?"))

    for chunk in chat.stream("What does Q4_K_M mean?"):
        if not chunk.thinking:  # skip the reasoning
            print(chunk.text, end="", flush=True)

From a terminal::

    python llama_chat.py                  # reasoning on, hidden while it runs
    python llama_chat.py --show-thinking  # print the reasoning, dimmed
    python llama_chat.py --no-think       # answer straight away
"""

from __future__ import annotations

import argparse
import ctypes
import sys
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import llama_cpp
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Jinja2ChatFormatter

DEFAULT_MODEL_PATH = (
    Path.home()
    / ".lmstudio/models/lmstudio-community/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf"
)
DEFAULT_N_CTX = 32_768

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


@dataclass(frozen=True)
class Sampling:
    """Sampling settings, passed as they are to ``Llama.create_completion``."""

    temperature: float
    top_p: float
    top_k: int
    min_p: float = 0.0
    presence_penalty: float = 1.5
    repeat_penalty: float = 1.0


# The Qwen3.5 model card's settings for general tasks.
THINKING_SAMPLING = Sampling(temperature=1.0, top_p=0.95, top_k=20)
NO_THINKING_SAMPLING = Sampling(temperature=0.7, top_p=0.8, top_k=20)


class Chunk(NamedTuple):
    """A piece of a streamed reply: reasoning when ``thinking`` is true, else answer."""

    text: str
    thinking: bool


class _Snapshot(NamedTuple):
    tokens: list[int]  # the prompt tokens the saved state covers
    data: ctypes.Array  # llama.cpp's saved state of sequence 0
    size: int


def load_model(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    *,
    n_ctx: int = DEFAULT_N_CTX,
    n_gpu_layers: int = -1,
    verbose: bool = False,
) -> Llama:
    """Load a GGUF model; ``n_gpu_layers=-1`` puts every layer on the GPU (Metal on a Mac)."""
    path = Path(model_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"model file not found: {path}")
    return Llama(
        model_path=str(path), n_ctx=n_ctx, n_gpu_layers=n_gpu_layers, verbose=verbose
    )


class ChatSession:
    """A conversation with a model: keeps the history and streams the replies.

    Only final answers are kept in the history, never the reasoning, as the
    Qwen3.5 model card recommends. When the conversation no longer fits the
    context window, the oldest exchanges are dropped.
    """

    def __init__(
        self,
        llm: Llama | None = None,
        *,
        system_prompt: str | None = None,
        thinking: bool = True,
        max_tokens: int | None = None,
        sampling: Sampling | None = None,
    ) -> None:
        """Start an empty conversation.

        Args:
            llm: A loaded model. ``None`` loads the default one with ``load_model()``.
            system_prompt: Instructions placed at the start of every prompt.
            thinking: Let the model reason before it answers (Qwen3.5 and similar).
            max_tokens: Most tokens per reply, reasoning included. ``None`` means
                until the context window is full.
            sampling: ``None`` picks the preset that matches ``thinking``.
        """
        self.llm = llm if llm is not None else load_model()
        self.system_prompt = system_prompt
        self.thinking = thinking
        self.max_tokens = max_tokens
        self.sampling = sampling
        self.history: list[dict[str, str]] = []
        # Why the last reply ended: "stop", "length" (token limit), or None if interrupted.
        self.last_finish_reason: str | None = None

        template = self.llm.metadata.get("tokenizer.chat_template")
        if not template:
            raise ValueError("the model file has no chat template")
        self._bos = self._token_text(self.llm.token_bos())
        eos = self._token_text(self.llm.token_eos())
        self._formatters = {
            reply_start: Jinja2ChatFormatter(
                template=template,
                eos_token=eos,
                bos_token=self._bos,
                add_generation_prompt=reply_start,
            )
            for reply_start in (True, False)
        }
        model = self.llm.model
        self._use_snapshots = bool(  # see _prefill
            llama_cpp.llama_model_is_recurrent(model)
            or llama_cpp.llama_model_is_hybrid(model)
        )
        self._snapshot: _Snapshot | None = None

    def reset(self) -> None:
        """Start a new conversation; the system prompt and settings stay."""
        self.history.clear()
        self._snapshot = None

    def ask(self, message: str) -> str:
        """Send a message and return the answer, without the reasoning."""
        return "".join(c.text for c in self.stream(message) if not c.thinking).strip()

    def stream(self, message: str) -> Iterator[Chunk]:
        """Send a message and yield the reply as it is generated.

        The exchange joins the history when the reply ends. A reply stopped
        early keeps the answer text it produced; one stopped before any answer
        text (while reasoning) is left out. Finish or close one reply before
        starting the next.
        """
        tokens, head, in_think = self._prompt(message)
        if self._use_snapshots:
            self._prefill(tokens, head)
        sampling = self.sampling or (
            THINKING_SAMPLING if self.thinking else NO_THINKING_SAMPLING
        )
        self.last_finish_reason = None

        def pieces() -> Iterator[str]:
            for part in self.llm.create_completion(
                tokens, max_tokens=self.max_tokens, stream=True, **asdict(sampling)
            ):
                choice = part["choices"][0]
                self.last_finish_reason = choice["finish_reason"]
                yield choice["text"]

        answer: list[str] = []
        try:
            for chunk in _split_reasoning(pieces(), in_think):
                if not chunk.thinking:
                    answer.append(chunk.text)
                yield chunk
        finally:
            reply = "".join(answer).strip()
            if reply:
                self.history.append({"role": "user", "content": message})
                self.history.append({"role": "assistant", "content": reply})

    def _messages(self, message: str) -> list[dict[str, str]]:
        system = (
            [{"role": "system", "content": self.system_prompt}]
            if self.system_prompt
            else []
        )
        return [*system, *self.history, {"role": "user", "content": message}]

    def _render(self, messages: list[dict[str, str]], reply_start: bool) -> str:
        formatter = self._formatters[reply_start]
        return formatter(messages=messages, enable_thinking=self.thinking).prompt

    def _tokenize(self, text: str) -> list[int]:
        # Add BOS unless the template already wrote it; llama.cpp skips it for
        # models that have none.
        add_bos = not (self._bos and text.startswith(self._bos))
        return self.llm.tokenize(text.encode("utf-8"), add_bos=add_bos, special=True)

    def _token_text(self, token: int) -> str:
        if token < 0:
            return ""
        return self.llm.detokenize([token], special=True).decode("utf-8", "replace")

    def _prompt(self, message: str) -> tuple[list[int], int, bool]:
        """Tokenize the prompt for ``message``, dropping old exchanges until it fits.

        Returns the tokens; how many of them come before the assistant's turn
        (the next prompt starts with these, see ``_prefill``), or 0 when that is
        unknown or unused; and whether the prompt leaves a <think> block open.
        """
        n_ctx = self.llm.n_ctx()
        room = min(self.max_tokens or n_ctx // 4, n_ctx // 2)  # kept free for the reply
        limit = n_ctx - room
        trimmed = False
        while True:
            messages = self._messages(message)
            text = self._render(messages, reply_start=True)
            tokens = self._tokenize(text)
            # Once trimming, go down to 3/4 of the limit: a trimmed prompt has a
            # new start, so it is read in full, and this keeps that rare.
            goal = limit * 3 // 4 if trimmed else limit
            if len(tokens) <= goal or (not self.history and len(tokens) <= limit):
                break
            if not self.history:
                raise ValueError(
                    f"message too long: the prompt needs {len(tokens)} tokens, but "
                    f"the context window is {n_ctx} and {room} are kept for the reply"
                )
            del self.history[:2]  # the oldest question and its answer
            trimmed = True
        in_think = text.rstrip().endswith(THINK_OPEN)
        if not self._use_snapshots:
            return tokens, 0, in_think
        head = self._tokenize(self._render(messages, reply_start=False))
        if len(head) < len(tokens) and tokens[: len(head)] == head:
            return tokens, len(head), in_think
        return tokens, 0, in_think

    def _prefill(self, tokens: list[int], head: int) -> None:
        """Evaluate the prompt, resuming from the saved state when it still applies.

        Hybrid models such as Qwen3.5 mix attention with recurrent layers, whose
        state cannot be rolled back to an earlier token. llama-cpp-python then
        re-reads the whole conversation on every turn (about 350 tokens/s for
        Qwen3.5-4B on an M1 Pro). Instead, save the state right after the user's
        message: the next prompt starts with exactly those tokens, so only the
        new answer and question need evaluating. Anything unexpected falls back
        to evaluating the whole prompt. Afterwards ``create_completion`` finds
        the prompt already evaluated and starts sampling at once.
        """
        llm = self.llm
        snapshot, self._snapshot = self._snapshot, None
        done = 0
        if (
            snapshot is not None
            and len(snapshot.tokens) <= head
            and tokens[: len(snapshot.tokens)] == snapshot.tokens
            and self._restore(snapshot)
        ):
            done = len(snapshot.tokens)
        else:
            llm.reset()
            snapshot = None
        if head > done:
            llm.eval(tokens[done:head])
            done = head
            snapshot = None  # free the old copy before taking the new one
            snapshot = self._save(tokens[:head])
        self._snapshot = snapshot
        llm.eval(tokens[done:])

    def _save(self, tokens: list[int]) -> _Snapshot | None:
        ctx = self.llm.ctx
        size = llama_cpp.llama_state_seq_get_size(ctx, 0)
        data = (ctypes.c_uint8 * size)()
        written = llama_cpp.llama_state_seq_get_data(ctx, data, size, 0)
        return _Snapshot(tokens, data, written) if written else None

    def _restore(self, snapshot: _Snapshot) -> bool:
        if not llama_cpp.llama_state_seq_set_data(
            self.llm.ctx, snapshot.data, snapshot.size, 0
        ):
            return False
        n = len(snapshot.tokens)
        self.llm.n_tokens = n  # tell llama-cpp-python what the context now holds
        self.llm.input_ids[:n] = snapshot.tokens
        return True


def _split_reasoning(pieces: Iterable[str], in_think: bool) -> Iterator[Chunk]:
    """Turn streamed text into chunks of reasoning and answer.

    Reasoning is the text inside <think>...</think>. The block is opened either
    by the prompt (``in_think``; Qwen3.5 does this when thinking is on) or by
    the model at the start of its answer. Text that might be the start of a tag
    cut in two by the stream is held back until the next piece arrives.
    """
    buf = ""
    fresh = True  # at the start of a section, where leading whitespace is dropped
    answered = False  # some answer text has been yielded
    for piece in pieces:
        buf += piece
        while buf:
            if fresh:
                buf = buf.lstrip()
                if not buf:
                    break
            if in_think:
                end = buf.find(THINK_CLOSE)
                if end >= 0:
                    if end:
                        yield Chunk(buf[:end], True)
                    buf = buf[end + len(THINK_CLOSE) :]
                    in_think, fresh = False, True
                    continue
                cut = len(buf) - _partial_tag_len(buf, THINK_CLOSE)
                if cut:
                    yield Chunk(buf[:cut], True)
                    buf, fresh = buf[cut:], False
                break
            if not answered and buf.startswith(THINK_OPEN):
                buf = buf[len(THINK_OPEN) :]
                in_think, fresh = True, True
            elif not answered and THINK_OPEN.startswith(buf):
                break  # could still become <think>
            else:
                yield Chunk(buf, False)
                buf, answered, fresh = "", True, False
    if fresh:
        buf = buf.lstrip()
    if buf:
        yield Chunk(buf, in_think)


def _partial_tag_len(text: str, tag: str) -> int:
    """Length of the longest end of ``text`` that ``tag`` starts with."""
    for n in range(min(len(text), len(tag) - 1), 0, -1):
        if text.endswith(tag[:n]):
            return n
    return 0


HELP = """\
Commands:
  /think   turn reasoning on or off
  /show    show or hide the reasoning while it runs
  /reset   start a new conversation
  /exit    quit (Ctrl+D also works)"""


def _print_reply(chat: ChatSession, message: str, show_thinking: bool) -> None:
    """Stream one reply to the terminal, with the reasoning dimmed or summarized."""
    tty = sys.stdout.isatty()

    def dim(text: str) -> str:
        return f"\033[2m{text}\033[0m" if tty else text

    start = time.monotonic()
    shown = -1  # seconds on the timer
    phase = "waiting"  # then "thinking", then "answer"
    try:
        for chunk in chat.stream(message):
            if chunk.thinking:
                if show_thinking:
                    print(dim(chunk.text), end="")
                elif tty:  # a timer, overwritten by the answer
                    elapsed = int(time.monotonic() - start)
                    if elapsed != shown:
                        print(f"\r{dim(f'thinking... {elapsed}s')}", end="")
                        shown = elapsed
                elif phase == "waiting":
                    print("thinking...", end="")
                phase = "thinking"
            else:
                if phase == "thinking":
                    print("\r\033[K" if tty and not show_thinking else "\n\n", end="")
                phase = "answer"
                print(chunk.text, end="")
            sys.stdout.flush()
    except KeyboardInterrupt:
        print(dim(" [stopped]"), end="")
    except ValueError as error:  # e.g. the message alone overflows the context
        print(f"error: {error}", end="")
    print()
    if chat.last_finish_reason == "length":
        print(dim("[cut off: token limit reached]"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Chat with a local GGUF model.")
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="path to a .gguf file (default: %(default)s)",
    )
    parser.add_argument(
        "--ctx",
        type=int,
        default=DEFAULT_N_CTX,
        help="context window in tokens (default: %(default)s)",
    )
    parser.add_argument("--system", help="system prompt")
    parser.add_argument(
        "--max-tokens", type=int, help="most tokens per reply, reasoning included"
    )
    parser.add_argument(
        "--no-think", action="store_true", help="answer without reasoning first"
    )
    parser.add_argument(
        "--show-thinking", action="store_true", help="print the reasoning, dimmed"
    )
    parser.add_argument("--verbose", action="store_true", help="show llama.cpp's logs")
    args = parser.parse_args(argv)

    try:
        import readline  # noqa: F401  (line editing and history for input())
    except ImportError:
        pass

    print(f"Loading {Path(args.model).name} ...")
    try:
        llm = load_model(args.model, n_ctx=args.ctx, verbose=args.verbose)
    except FileNotFoundError as error:
        parser.error(str(error))
    chat = ChatSession(
        llm,
        system_prompt=args.system,
        thinking=not args.no_think,
        max_tokens=args.max_tokens,
    )
    show_thinking = args.show_thinking
    print(f"Ready. Reasoning is {'on' if chat.thinking else 'off'}; /help lists the commands.")

    while True:
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        command = line.lower()
        if not line.startswith("/"):
            _print_reply(chat, line, show_thinking)
        elif command in ("/exit", "/quit"):
            break
        elif command == "/reset":
            chat.reset()
            print("New conversation.")
        elif command == "/think":
            chat.thinking = not chat.thinking
            print(f"Reasoning {'on' if chat.thinking else 'off'}.")
        elif command == "/show":
            show_thinking = not show_thinking
            print(f"Reasoning {'shown' if show_thinking else 'hidden'}.")
        else:
            print(HELP)


if __name__ == "__main__":
    main()
