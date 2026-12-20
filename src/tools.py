import ast
import contextlib
import datetime
import io
import json
import math
import os
import re
import statistics
import time
import urllib.parse
import urllib.request
from pathlib import Path

import psutil
import torch

BASE_DIR = Path(__file__).resolve().parent.parent

TOOL_SPECS = [
    {
        "name": "get_current_time",
        "description": "Lấy ngày, giờ, thứ hiện tại của hệ thống.",
        "args": {},
    },
    {
        "name": "calculate",
        "description": "Tính chính xác biểu thức toán học (vd: '(125 * 48) / 3 + sqrt(144)').",
        "args": {"expression": "biểu thức toán học Python"},
    },
    {
        "name": "run_python",
        "description": "Chạy một đoạn code Python ngắn (hỗ trợ math, statistics, json, datetime, re) và trả về kết quả print.",
        "args": {"code": "đoạn code Python cần chạy"},
    },
    {
        "name": "get_system_info",
        "description": "Xem thông số CPU, RAM, ổ đĩa và GPU đang chạy.",
        "args": {},
    },
    {
        "name": "list_project_files",
        "description": "Liệt kê các file và thư mục trong dự án Chimera.",
        "args": {"subdir": "thư mục con tùy chọn, mặc định rỗng"},
    },
    {
        "name": "read_project_file",
        "description": "Đọc nhanh nội dung một file trong dự án (tối đa 3000 ký tự).",
        "args": {"path": "đường dẫn tương đối từ thư mục dự án"},
    },
    {
        "name": "web_search",
        "description": "Tìm kiếm nhanh thông tin thực tế trên Internet (Wikipedia / DuckDuckGo).",
        "args": {"query": "từ khóa tìm kiếm"},
    },
    {
        "name": "save_golden_example",
        "description": "Lưu một cặp (prompt, response) chuẩn 100% của con người hoặc code đã kiểm chứng vào Golden Dataset để huấn luyện model AI hoàn hảo.",
        "args": {"prompt": "câu hỏi/đề bài", "response": "đáp án chuẩn 100%", "category": "code|json|logic|vietnamese_chat"},
    },
]


def _tool_get_current_time() -> dict:
    now = datetime.datetime.now()
    weekdays = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]
    return {
        "datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
        "date": now.strftime("%d/%m/%Y"),
        "time": now.strftime("%H:%M:%S"),
        "weekday": weekdays[now.weekday()],
    }


def _tool_calculate(expression: str = "") -> dict:
    expr = str(expression).strip()
    if not expr:
        return {"error": "Thiếu biểu thức expression"}
    expr = expr.replace("^", "**").replace("×", "*").replace("÷", "/")
    safe_env = {
        "__builtins__": {},
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "sum": sum,
        "pow": pow,
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "log": math.log,
        "log10": math.log10,
        "pi": math.pi,
        "e": math.e,
        "factorial": math.factorial,
    }
    try:
        node = ast.parse(expr, mode="eval")
        for n in ast.walk(node):
            if isinstance(n, (ast.Import, ast.ImportFrom, ast.Attribute, ast.Lambda)):
                return {"error": "Biểu thức không hợp lệ"}
        val = eval(compile(node, "<calc>", "eval"), safe_env, {})
        return {"expression": expr, "result": val}
    except Exception as exc:
        return {"expression": expr, "error": str(exc)}


def _tool_run_python(code: str = "") -> dict:
    src = str(code).strip()
    if not src:
        return {"error": "Thiếu code Python"}
    blocked = ["import os", "import sys", "subprocess", "open(", "__import__", "eval(", "exec(", "shutil", "socket"]
    low = src.lower()
    for b in blocked:
        if b in low:
            return {"error": f"Lệnh bị chặn trong sandbox: {b}"}

    safe_globals = {
        "__builtins__": {
            "print": print,
            "range": range,
            "len": len,
            "int": int,
            "float": float,
            "str": str,
            "list": list,
            "dict": dict,
            "set": set,
            "tuple": tuple,
            "sum": sum,
            "min": min,
            "max": max,
            "abs": abs,
            "round": round,
            "sorted": sorted,
            "enumerate": enumerate,
            "zip": zip,
            "any": any,
            "all": all,
            "pow": pow,
        },
        "math": math,
        "statistics": statistics,
        "json": json,
        "re": re,
        "datetime": datetime,
    }
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(src, safe_globals, {})
        out = buf.getvalue().strip()
        return {"stdout": out[:2000] if out else "(Chạy thành công, không có output print)"}
    except Exception as exc:
        return {"error": str(exc)}


def _tool_get_system_info() -> dict:
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage(str(BASE_DIR))
    info = {
        "cpu_percent": psutil.cpu_percent(interval=0.1),
        "cpu_cores": os.cpu_count(),
        "ram_used_gb": round(vm.used / (1024 ** 3), 2),
        "ram_total_gb": round(vm.total / (1024 ** 3), 2),
        "disk_free_gb": round(disk.free / (1024 ** 3), 2),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["vram_allocated_mb"] = round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
    return info


def _safe_project_path(rel_path: str) -> Path | None:
    rel = str(rel_path or "").strip().lstrip("/\\")
    target = (BASE_DIR / rel).resolve()
    try:
        target.relative_to(BASE_DIR.resolve())
        return target
    except ValueError:
        return None


def _tool_list_project_files(subdir: str = "") -> dict:
    target = _safe_project_path(subdir)
    if target is None or not target.exists():
        return {"error": f"Không tìm thấy thư mục: {subdir}"}
    items = []
    for p in sorted(target.iterdir()):
        if p.name in (".git", "__pycache__"):
            continue
        items.append({"name": p.name, "type": "dir" if p.is_dir() else "file"})
    return {"path": str(target.relative_to(BASE_DIR)) if target != BASE_DIR else ".", "items": items[:50]}


def _tool_read_project_file(path: str = "") -> dict:
    target = _safe_project_path(path)
    if target is None or not target.is_file():
        return {"error": f"Không tìm thấy file: {path}"}
    if target.suffix.lower() in (".safetensors", ".bin", ".pt", ".gguf", ".png", ".jpg"):
        return {"error": "Không đọc file nhị phân"}
    try:
        content = target.read_text(encoding="utf-8", errors="replace")
        return {"path": path, "content": content[:3000], "truncated": len(content) > 3000}
    except Exception as exc:
        return {"error": str(exc)}


def _tool_web_search(query: str = "") -> dict:
    q = str(query).strip()
    if not q:
        return {"error": "Thiếu từ khóa tìm kiếm"}
    headers = {"User-Agent": "ChimeraLocalHub/1.0"}
    results = []

    # 1. Try DuckDuckGo Instant Answer API
    try:
        url = "https://api.duckduckgo.com/?" + urllib.parse.urlencode(
            {"q": q, "format": "json", "no_html": 1, "skip_disambig": 1}
        )
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=4.5) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        if data.get("AbstractText"):
            results.append({"title": data.get("Heading", q), "snippet": data["AbstractText"], "url": data.get("AbstractURL", "")})
        for topic in data.get("RelatedTopics", [])[:3]:
            if isinstance(topic, dict) and topic.get("Text"):
                results.append({"title": q, "snippet": topic["Text"], "url": topic.get("FirstURL", "")})
    except Exception:
        pass

    # 2. Fallback to Wikipedia search API (vi + en) if DDG is empty
    if not results:
        for lang in ("vi", "en"):
            try:
                w_url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
                    {"action": "query", "list": "search", "srsearch": q, "format": "json", "srlimit": 2}
                )
                req = urllib.request.Request(w_url, headers=headers)
                with urllib.request.urlopen(req, timeout=4.0) as resp:
                    wdata = json.loads(resp.read().decode("utf-8", errors="replace"))
                for hit in wdata.get("query", {}).get("search", []):
                    clean = re.sub(r"<[^>]+>", "", hit.get("snippet", ""))
                    results.append({"title": hit.get("title", ""), "snippet": clean, "source": f"{lang}.wikipedia.org"})
                if results:
                    break
            except Exception:
                continue

    if not results:
        return {"query": q, "results": [], "note": "Không tìm thấy kết quả tóm tắt nhanh."}
    return {"query": q, "results": results[:3]}


def _tool_save_golden_example(prompt: str = "", response: str = "", category: str = "general") -> dict:
    p = str(prompt).strip()
    r = str(response).strip()
    cat = str(category or "general").strip()
    if not p or not r:
        return {"error": "Thiếu prompt hoặc response"}

    # Auto-verify Python syntax if category is code
    if cat == "code":
        code_m = re.search(r"```(?:python)?\n([\s\S]*?)```", r)
        code_src = code_m.group(1) if code_m else r
        try:
            ast.parse(code_src)
        except SyntaxError as exc:
            return {"error": f"Code Python bị lỗi cú pháp, không thể lưu làm mẫu 100%: {exc}"}

    data_file = BASE_DIR / "data" / "golden_dataset.jsonl"
    data_file.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "prompt": p,
        "response": r,
        "category": cat,
        "verified_by": "human_or_tool",
    }
    with data_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    total = sum(1 for line in data_file.read_text(encoding="utf-8").splitlines() if line.strip())
    return {"saved": True, "category": cat, "total_golden_samples": total}


TOOL_HANDLERS = {
    "get_current_time": lambda args: _tool_get_current_time(),
    "calculate": lambda args: _tool_calculate(args.get("expression", "")),
    "run_python": lambda args: _tool_run_python(args.get("code", "")),
    "get_system_info": lambda args: _tool_get_system_info(),
    "list_project_files": lambda args: _tool_list_project_files(args.get("subdir", "")),
    "read_project_file": lambda args: _tool_read_project_file(args.get("path", "")),
    "web_search": lambda args: _tool_web_search(args.get("query", "")),
    "save_golden_example": lambda args: _tool_save_golden_example(
        args.get("prompt", ""), args.get("response", ""), args.get("category", "general")
    ),
}


def execute_tool(name: str, args: dict | None = None) -> dict:
    t0 = time.perf_counter()
    handler = TOOL_HANDLERS.get(name)
    if not handler:
        return {"ok": False, "tool": name, "error": f"Tool '{name}' không tồn tại", "ms": 0.0}
    try:
        res = handler(args or {})
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"ok": "error" not in res, "tool": name, "args": args or {}, "result": res, "ms": ms}
    except Exception as exc:
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"ok": False, "tool": name, "args": args or {}, "error": str(exc), "ms": ms}
