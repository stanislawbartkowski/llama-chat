# llama_chat

Chat with a language model that runs entirely on your own machine. `llama_chat.py` loads a GGUF model file through [llama-cpp-python](https://github.com/abetlen/llama-cpp-python) and works both as a terminal chat and as a small Python module.

The defaults suit Qwen3.5-4B. Any GGUF chat model with a built-in chat template should work.

## Requirements

- Python 3.12 (the version this is tested with)
- A C/C++ compiler, because llama-cpp-python is compiled during installation. On a Mac, run `xcode-select --install` if you don't have the Command Line Tools.
- About 3 GB of disk space for the default model
- About 4 GB of free memory with the default settings

Tested on an Apple M1 Pro, where the model runs on the GPU through Metal.

## Installation

Run these commands from the project folder.

**1. Create the environment and install the package**

With [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python -e .
```

Or with plain Python:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e .
```

This installs llama-cpp-python, the `llama_chat` module and a `llama-chat` command. With `-e`, changes you make to `package/llama_chat.py` take effect without reinstalling.

The first installation compiles llama-cpp-python, which took a little over a minute on an M1 Pro. Slower machines will need longer.

**2. Download the model** (2.7 GB)

```bash
curl -L --create-dirs \
  -o ~/.lmstudio/models/lmstudio-community/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf \
  https://huggingface.co/lmstudio-community/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q4_K_M.gguf
```

This is the folder where LM Studio keeps its models, and where the script looks by default. If you already downloaded the Q4_K_M version of `lmstudio-community/Qwen3.5-4B-GGUF` in LM Studio, skip this step. LM Studio itself is not required.

**3. Check that it works**

```bash
.venv/bin/python package/llama_chat.py --no-think
```

You should see `Ready.` followed by a `you>` prompt.

## Chat in the terminal

```bash
.venv/bin/python package/llama_chat.py
```

By default the model reasons before it answers. The reasoning is hidden and a timer runs in its place.

| Option | What it does |
| --- | --- |
| `--no-think` | Answer straight away, without reasoning first |
| `--show-thinking` | Print the reasoning, dimmed |
| `--system "TEXT"` | Set a system prompt |
| `--model PATH` | Use another `.gguf` file |
| `--ctx N` | Context window in tokens (default: 32768); a smaller one uses less memory |
| `--max-tokens N` | Limit the length of each reply, reasoning included |
| `--verbose` | Show llama.cpp's logs |

Commands you can type during a chat:

| Command | What it does |
| --- | --- |
| `/think` | Turn reasoning on or off |
| `/show` | Show or hide the reasoning |
| `/reset` | Start a new conversation |
| `/help` | List the commands |
| `/exit` | Quit (`Ctrl+D` also works) |

Press `Ctrl+C` to stop a reply partway through.

## Use from Python

Once the package is installed, any script can import `llama_chat` if you run it with the Python from `.venv`:

```bash
.venv/bin/python your_script.py
```

```python
from llama_chat import ChatSession

chat = ChatSession(system_prompt="You are a concise assistant.", thinking=False)

# Get the whole answer at once
print(chat.ask("What is a GGUF file?"))

# Or print it as it is generated
for chunk in chat.stream("How is it different from safetensors?"):
    if not chunk.thinking:  # skip the reasoning
        print(chunk.text, end="", flush=True)
```

The session remembers earlier messages, so follow-up questions work. Call `chat.reset()` to start again.

To use another model or context size, load it yourself:

```python
from llama_chat import ChatSession, load_model

llm = load_model("~/models/another-model.gguf", n_ctx=8192)
chat = ChatSession(llm)
```

## Good to know

- When a conversation outgrows the context window, the oldest exchanges are dropped.
- Conversations are not saved when you quit.
- The default model is small and can state wrong facts with confidence. Check anything that matters.

## Troubleshooting

**`ModuleNotFoundError: No module named 'llama_cpp'`**
The script is running with a different Python from the one in `.venv`. Start it with `.venv/bin/python`. In VS Code, open the Command Palette, choose **Python: Select Interpreter**, pick `./.venv/bin/python`, and then open a new terminal.

**`model file not found`**
The model isn't in the default folder. Repeat step 2 of the installation, or pass its location with `--model`.

**Not enough memory, or the model fails to load**
Try a smaller context window, such as `--ctx 8192`. Add `--verbose` to see llama.cpp's own error messages.

**`[cut off: token limit reached]`**
The reply reached `--max-tokens` or filled the context window. Raise the limit, or use `--no-think` so that reasoning doesn't use up the tokens.
