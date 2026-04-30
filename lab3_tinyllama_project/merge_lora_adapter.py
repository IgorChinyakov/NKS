import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def detect_device() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", torch.float32
    return "cpu", torch.float32


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge TinyLlama base model with a LoRA adapter from LR2."
    )
    parser.add_argument(
        "--base-model",
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        help="Base model name or path.",
    )
    parser.add_argument(
        "--adapter-path",
        default="./tinyllama_lora_adapter",
        help="Path to the saved LoRA adapter directory.",
    )
    parser.add_argument(
        "--output-path",
        default="./my_tinyllama_lab3_model",
        help="Directory where the merged model will be saved.",
    )
    args = parser.parse_args()

    device, dtype = detect_device()
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Dtype: {dtype}")
    print(f"[INFO] Base model: {args.base_model}")
    print(f"[INFO] Adapter path: {args.adapter_path}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model = model.to(device)

    model = PeftModel.from_pretrained(model, args.adapter_path)
    merged_model = model.merge_and_unload()

    merged_model.save_pretrained(args.output_path, safe_serialization=True)
    tokenizer.save_pretrained(args.output_path)

    print(f"[INFO] Merged model saved to: {args.output_path}")


if __name__ == "__main__":
    main()
