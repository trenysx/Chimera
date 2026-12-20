import json
import re
import time
import urllib.request

CASES = [
    ("1_reflex_hi", [{"role": "user", "content": "Xin chào"}], "reflex"),
    ("2_time_tool", [{"role": "user", "content": "Hôm nay ngày mấy, mấy giờ rồi?"}], "tool_time"),
    ("3_calc_tool", [{"role": "user", "content": "Tính giúp tôi (125 * 48) + sqrt(144)"}], "tool_calc"),
    ("4_calc_word", [{"role": "user", "content": "Có 20 chiếc kẹo, chia đều cho 4 bạn rồi mỗi bạn ăn 2 chiếc. Còn lại tổng cộng bao nhiêu chiếc?"}], "any"),
    ("5_json_mode", [{"role": "user", "content": 'Trích xuất thành JSON 2 khóa "action" và "target": "Mở trình duyệt Chrome ngay". Chỉ trả về JSON.'}], "tool_json"),
    ("6_code_py", [{"role": "user", "content": "Viết hàm Python `is_palindrome(s)` kiểm tra chuỗi đối xứng. Chỉ trả về code."}], "code"),
    ("7_code_followup", [
        {"role": "user", "content": "Viết hàm Python tính giai thừa factorial(n) bằng đệ quy."},
        {"role": "assistant", "content": "def factorial(n):\n    if n <= 1: return 1\n    return n * factorial(n - 1)"},
        {"role": "user", "content": "Sửa lại dùng vòng lặp for cho nhanh hơn."}
    ], "code"),
    ("8_confide", [{"role": "user", "content": "Hôm nay đi làm về mệt và áp lực quá..."}], "confide"),
    ("9_work_plan", [{"role": "user", "content": "Lập checklist 3 việc cần làm để học lập trình Python hiệu quả."}], "work"),
    ("10_vi_explain", [{"role": "user", "content": "Giải thích ngắn gọn trong 2 câu: RAM và SSD khác nhau thế nào?"}], "quick_chat"),
]

def run():
    for name, msgs, expected_mode in CASES:
        req = urllib.request.Request(
            "http://127.0.0.1:8000/api/chat/stream",
            data=json.dumps({"model": "chimera-auto", "messages": msgs}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        chunks, tools, meta = [], [], {}
        for line in urllib.request.urlopen(req, timeout=25):
            s = line.decode("utf-8", errors="replace").strip()
            if not s.startswith("data:"):
                continue
            ev = json.loads(s[5:].strip())
            if ev.get("type") == "tool":
                tools.append(ev.get("tool"))
            elif ev.get("type") == "delta":
                chunks.append(ev["content"])
            elif ev.get("type") == "done":
                meta = ev

        out = "".join(chunks).strip()
        issues = []
        if "</think>" in out or "<think>" in out:
            issues.append("LEAKED_THINK_TAG")
        if re.search(r"[\u4e00-\u9fff]", out):
            issues.append("CHINESE_CHAR_LEAK")
        if not out:
            issues.append("EMPTY_REPLY")
        if expected_mode != "any" and meta.get("intent") != expected_mode:
            issues.append(f"MODE_MISMATCH(got={meta.get('intent')}, exp={expected_mode})")
        if name == "3_calc_tool" and "6012" not in out:
            issues.append("WRONG_CALC")
        if name == "5_json_mode":
            try:
                m = re.search(r"\{.*\}", out, re.DOTALL)
                data = json.loads(m.group(0)) if m else {}
                if not ("action" in data and "target" in data):
                    issues.append("BAD_JSON_KEYS")
            except Exception:
                issues.append("INVALID_JSON")

        print(f"[{name}] mode={meta.get('intent')} tools={tools} ttft={meta.get('ttft_ms')}ms tps={meta.get('tok_per_sec')} | ISSUES={issues}")
        print("  OUT:", out[:180].replace("\n", " "))

if __name__ == "__main__":
    run()
