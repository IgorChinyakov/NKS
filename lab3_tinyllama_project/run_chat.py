import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_PATH = os.getenv("MODEL_PATH", "./my_tinyllama_lab3_model")
MAX_HISTORY_TURNS = 8
SYSTEM_PROMPT = (
    "You are a study assistant for the book "
    "'Artificial Intelligence for Humans, Volume 3: Deep Learning and Neural Networks'. "
    "Answer clearly, accurately, and in an educational style. "
    "Prefer concise explanations about neural networks, deep learning, backpropagation, "
    "feedforward networks, convolutional neural networks, recurrent neural networks, "
    "dropout, activation functions, and related topics. "
    "Answer in the same language as the user question when possible."
)


def detect_device() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", torch.float32
    return "cpu", torch.float32


def load_model(model_path: str):
    device, dtype = detect_device()
    print("[INFO] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[INFO] Loading model on {device}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model = model.to(device)
    model.eval()
    return tokenizer, model, device


def generate_response(tokenizer, model, device: str, history: list[dict], user_input: str) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history + [
        {"role": "user", "content": user_input}
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = outputs[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


def main() -> None:
    tokenizer, model, device = load_model(MODEL_PATH)
    history: list[dict] = []

    print("\n=== TinyLlama Chat is ready. Enter 'выход' or 'exit' to stop. ===")
    while True:
        user_input = input("Вы: ").strip()
        if user_input.lower() in {"выход", "exit", "quit"}:
            break
        if not user_input:
            continue

        response = generate_response(tokenizer, model, device, history, user_input)
        print(f"Бот: {response}\n")

        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": response})

        if len(history) > MAX_HISTORY_TURNS * 2:
            history = history[-MAX_HISTORY_TURNS * 2 :]


if __name__ == "__main__":
    main()
