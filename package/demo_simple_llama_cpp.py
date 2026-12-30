from llama_cpp import Llama

MODEL_PATH = "/Users/stanislaw.bartkowski/.lmstudio/models/lmstudio-community/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf"

llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=20248,
    verbose=False
)


def do_simple_chat():

    response = llm.create_chat_completion(
        messages=[{"role": "user",
                  "content": "When did the battle at Grunwald happen?"}],
        max_tokens=1000,
        temperature=0.7
    )
    print(response["choices"][0]["message"]["content"])


if __name__ == "__main__":
    do_simple_chat()
