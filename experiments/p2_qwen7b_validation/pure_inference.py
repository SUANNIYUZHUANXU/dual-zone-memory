import os
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    "path/to/Qwen2.5-7B-Instruct"
)

print("Loading model:", MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    device_map="cuda:0",
    torch_dtype=torch.float16,
    local_files_only=True
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)

print("Ready. Type 'exit' to quit.\n")

while True:
    q = input("You: ").strip()
    if q.lower() in ("exit", "quit"):
        break
    if not q:
        continue
    msgs = [{"role": "user", "content": q}]
    prompt = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    reply = tokenizer.decode(
        out[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    )
    print("AI:", reply, "\n")
