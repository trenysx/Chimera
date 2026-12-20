import json
import time
import urllib.request

PROMPTS = [
    ("Vi Chat", "Giải thích ngắn gọn trong 2 câu: Machine Learning là gì?"),
    ("Python Code", "Viết hàm Python `reverse_words(s)` đảo ngược thứ tự các từ trong câu. Chỉ trả về code."),
    ("JSON Tool", 'Trích xuất thành JSON với 2 khóa "action" và "target": "Tắt Wi-Fi ngay". Chỉ trả về JSON.'),
    ("Logic", "Có 20 chiếc kẹo, chia đều cho 4 bạn rồi mỗi bạn ăn mất 2 chiếc. Hỏi tổng cộng cả 4 bạn còn lại bao nhiêu chiếc kẹo?"),
]

for name, p in PROMPTS:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/chat/completions",
        data=json.dumps(
            {
                "model": "chimera-gold-0.5b",
                "messages": [{"role": "user", "content": p}],
                "temperature": 0.0,
                "max_tokens": 160,
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        res = json.loads(r.read().decode("utf-8"))
    ms = (time.perf_counter() - t0) * 1000
    tel = res.get("chimera_telemetry", {})
    print(f"=== [{name}] {ms:.0f}ms | expert={tel.get('expert')} | ttft={tel.get('ttft_ms')}ms | {tel.get('tok_per_sec')} tok/s ===")
    print(res["choices"][0]["message"]["content"])
    print()
