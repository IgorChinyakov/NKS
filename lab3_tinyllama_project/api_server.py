import os
from threading import Lock

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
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
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Loading tokenizer from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[INFO] Loading model into memory...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model = model.to(device)
    model.eval()
    print("[INFO] Model is ready.")
    return tokenizer, model, device


app = FastAPI(title="TinyLlama Chat API", version="1.0")
app.mount("/static", StaticFiles(directory="static"), name="static")

tokenizer, model, device = load_model(MODEL_PATH)
generation_lock = Lock()


class ChatTurn(BaseModel):
    user: str = Field(..., description="User message text")
    bot: str = Field(..., description="Assistant response text")


class ChatRequest(BaseModel):
    message: str = Field(..., description="Current user message")
    history: list[ChatTurn] = Field(default_factory=list)


class ChatResponse(BaseModel):
    response: str


def build_messages(request: ChatRequest) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    trimmed_history = request.history[-MAX_HISTORY_TURNS:]
    for turn in trimmed_history:
        messages.append({"role": "user", "content": turn.user})
        messages.append({"role": "assistant", "content": turn.bot})
    messages.append({"role": "user", "content": request.message})
    return messages


def generate_response(messages: list[dict]) -> str:
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1536,
    ).to(device)

    with generation_lock:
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


@app.get("/")
async def index():
    return FileResponse("static/index.html")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_path": MODEL_PATH,
        "device": device,
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        messages = build_messages(request)
        response = generate_response(messages)
        if not response:
            response = "[Model returned an empty response]"
        return ChatResponse(response=response)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
