import json
import time
import re
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent

TESTS = [
    {
        "id": "vi_chat",
        "skill": "Vietnamese Chat",
        "prompt": "Giải thích ngắn gọn trong 2 câu: Trí tuệ nhân tạo là gì?",
        "check": lambda out: len(out.strip()) > 15,
    },
    {
        "id": "code_py",
        "skill": "Python Coding",
        "prompt": "Write a Python function `is_prime(n)` that returns True if n is prime, else False. Output only code.",
        "check": lambda out: "def is_prime" in out and ("return" in out),
    },
    {
        "id": "json_tool",
        "skill": "JSON Tool Calling",
        "prompt": 'Trích xuất thông tin thành JSON hợp lệ với 2 khóa "action" và "target" từ câu: "Mở trình duyệt Chrome ngay". Chỉ trả về JSON, không giải thích.',
        "check": lambda out: _is_valid_json_with_keys(out, ["action", "target"]),
    },
    {
        "id": "logic_math",
        "skill": "Short Logic",
        "prompt": "Một cửa hàng có 12 quả táo, bán đi 5 quả rồi nhập thêm 8 quả. Hỏi còn bao nhiêu quả? Trả lời ngắn gọn chỉ con số.",
        "check": lambda out: "15" in out,
    },
]


def _is_valid_json_with_keys(text: str, keys: list[str]) -> bool:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return False
    try:
        data = json.loads(m.group(0))
        return all(k in data for k in keys)
    except Exception:
        return False


def benchmark_model(model_path: str, max_new_tokens: int = 128):
    print(f"\n{'='*60}")
    print(f"Benchmarking: {model_path}")
    print(f"{'='*60}")

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        use_kernels=False,
        trust_remote_code=True,
    )
    model.eval()
    load_time = time.perf_counter() - t0
    vram_mb = torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    print(f"Load time: {load_time:.2f}s | VRAM allocated: {vram_mb:.1f} MB")

    results = []
    passed = 0
    total_tokens = 0
    total_gen_time = 0.0

    for t in TESTS:
        messages = [
            {"role": "system", "content": "Bạn là trợ lý AI phản ứng siêu nhanh, trả lời chính xác và ngắn gọn."},
            {"role": "user", "content": t["prompt"]},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt").to(model.device)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
        num_tokens = len(gen_ids)
        out_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        ok = bool(t["check"](out_text))
        passed += int(ok)
        total_tokens += num_tokens
        total_gen_time += elapsed
        tps = num_tokens / elapsed if elapsed > 0 else 0

        print(f"[{t['skill']}] Pass={ok} | {num_tokens} tok in {elapsed*1000:.0f}ms ({tps:.1f} tok/s)")
        print(f"  -> {out_text.strip()[:140].replace(chr(10), ' ')}")
        results.append({
            "id": t["id"],
            "skill": t["skill"],
            "pass": ok,
            "tokens": num_tokens,
            "latency_ms": round(elapsed * 1000, 1),
            "tok_per_sec": round(tps, 1),
        })

    avg_tps = total_tokens / total_gen_time if total_gen_time > 0 else 0
    score = (passed / len(TESTS)) * 100
    print(f"\nSUMMARY: Score={score:.0f}% ({passed}/{len(TESTS)}) | Avg Speed={avg_tps:.1f} tok/s | VRAM={vram_mb:.1f} MB")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model": str(model_path),
        "vram_mb": round(vram_mb, 1),
        "score_pct": score,
        "avg_tok_per_sec": round(avg_tps, 1),
        "details": results,
    }


if __name__ == "__main__":
    import sys
    targets = sys.argv[1:] if len(sys.argv) > 1 else [
        str(BASE_DIR / "models" / "raw" / "Qwen2.5-0.5B-Instruct"),
        str(BASE_DIR / "models" / "raw" / "Qwen2.5-Coder-0.5B-Instruct"),
        str(BASE_DIR / "models" / "raw" / "SmolLM2-360M-Instruct"),
    ]
    report = [benchmark_model(t) for t in targets]
    out_file = BASE_DIR / "benchmarks" / "baseline_report.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved report -> {out_file}")
