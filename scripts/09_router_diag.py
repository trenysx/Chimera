"""Xem router cua MoE chon expert nao cho tung loai prompt."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MID = r"output\qwen3-moe-v3"

tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(
    MID, dtype=torch.bfloat16, device_map="cpu", use_kernels=False
)
model.eval()
model.config.output_router_logits = True

PROMPTS = {
    "tool": "Bạn có tool get_weather(city). Người dùng hỏi: thời tiết Hà Nội hôm nay thế nào? Hãy gọi tool đúng cú pháp JSON.",
    "code": "Viết hàm Python kiểm tra số nguyên tố.",
    "math": "Giải phương trình x^2 - 5x + 6 = 0.",
    "vi_chat": "Xin chào, bạn là ai?",
}

# thu tu expert trong config merge: Code, Math, Medical, Odin
NAMES = ["Code", "Math", "Medical", "Odin"]

for name, prompt in PROMPTS.items():
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    inp = tok([text], return_tensors="pt")
    with torch.no_grad():
        out = model(**inp, output_router_logits=True)
    sel = torch.stack([x.argmax(-1) for x in out.router_logits])  # (layers, tokens)
    counts = torch.bincount(sel.flatten(), minlength=4).float()
    freq = counts / counts.sum() * 100
    print(f"{name:8s} " + "  ".join(f"{NAMES[i]}:{freq[i]:4.0f}%" for i in range(4)))
