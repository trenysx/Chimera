"""Cham diem model qua OpenAI-compatible API (llama-server, Ollama, LM Studio...).

Cach dung:
  1. Chay server, vi du:
     tools\\llama.cpp\\llama-server.exe -m output\\qwen3-moe-4x0.6b-Q4_K_M.gguf -ngl 99 -c 4096 --port 8081
  2. python -X utf8 scripts/03_eval.py --base-url http://127.0.0.1:8081 --model local --no-think

Moi dong trong eval_set.jsonl co the co "check":
  {"min_words": N}  {"contains": ["..."]}  {"any": ["..."]}
Ket qua ghi ra output/eval_results.md va in bang tong ket.
"""

import argparse
import json
import time
import urllib.request
from pathlib import Path


def wait_for_server(base_url: str, timeout_s: int = 120) -> None:
    health = base_url.rstrip("/") + "/health"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1)
    raise RuntimeError(f"Server khong san sang sau {timeout_s}s: {health}")


def chat(base_url: str, model: str, prompt: str, max_tokens: int) -> str:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.load(resp)
    return data["choices"][0]["message"]["content"]


def evaluate_check(text: str, spec: dict) -> tuple[bool, str]:
    low = text.lower()
    if "min_words" in spec:
        n = len(text.split())
        if n < spec["min_words"]:
            return False, f"min_words {n} < {spec['min_words']}"
    if "contains" in spec:
        for needle in spec["contains"]:
            if needle.lower() not in low:
                return False, f"thieu '{needle}'"
    if "any" in spec:
        if not any(x.lower() in low for x in spec["any"]):
            return False, f"khong co muc nao trong {spec['any']}"
    return True, "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8081")
    ap.add_argument("--model", default="local")
    ap.add_argument("--eval-file", default="eval/eval_set.jsonl")
    ap.add_argument("--out", default="output/eval_results.md")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--no-think", action="store_true", help="them /no_think cho Qwen3")
    ap.add_argument("--wait", type=int, default=120, help="giay cho server san sang")
    args = ap.parse_args()

    wait_for_server(args.base_url, args.wait)

    items = [
        json.loads(line)
        for line in Path(args.eval_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    lines = ["# Ket qua eval", "", f"Model: `{args.model}` @ {args.base_url}", ""]
    passed = 0
    total_time = 0.0

    for item in items:
        prompt = item["prompt"] + (" /no_think" if args.no_think else "")
        t0 = time.time()
        try:
            answer = chat(args.base_url, args.model, prompt, args.max_tokens)
            error = None
        except Exception as exc:  # noqa: BLE001
            answer = f"[LOI] {exc}"
            error = str(exc)
        dt = time.time() - t0
        total_time += dt

        ok, why = (False, "loi goi API") if error else evaluate_check(answer, item.get("check", {}))
        passed += int(ok)
        print(f"[{item['id']}] {'PASS' if ok else 'FAIL'} ({why}) {dt:.1f}s")

        lines += [
            f"## {item['id']} ({item['skill']}) - {'PASS' if ok else 'FAIL'}",
            "",
            f"> {item['prompt']}",
            "",
            answer.strip(),
            "",
        ]

    score = passed / len(items) * 100 if items else 0.0
    summary = f"TONG: {passed}/{len(items)} ({score:.0f}%) | {total_time:.1f}s"
    print(summary)
    lines += ["---", summary]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print(f"Da ghi {args.out}")


if __name__ == "__main__":
    main()
