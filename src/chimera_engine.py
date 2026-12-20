import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Generator
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from router.thalamus_router import ThalamusRouter
from router.knowledge_vault import VerifiedKnowledgeVault
from src.tools import TOOL_HANDLERS, TOOL_SPECS, execute_tool


class EventStoppingCriteria(StoppingCriteria):
    def __init__(self, stop_event: threading.Event):
        super().__init__()
        self.stop_event = stop_event

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        return self.stop_event.is_set()


MODEL_CATALOG = [
    {
        "id": "chimera-auto",
        "name": "Chimera-0.5B Auto (Thalamus Router)",
        "params": "118M Router + 2x 0.5B Experts",
        "badge": "AUTO ROUTER",
        "desc": "Tự động phân tích ý định (<25ms) và điều phối giữa Lõi Ngôn ngữ/JSON/Logic & Chuyên gia Code.",
    },
    {
        "id": "qwen2.5-0.5b",
        "name": "Qwen2.5-0.5B-Instruct",
        "params": "494M",
        "badge": "GENERAL / VI / JSON",
        "desc": "Chuyên hội thoại Tiếng Việt/Anh, suy luận ngắn và trích xuất JSON chuẩn.",
    },
    {
        "id": "qwen2.5-coder-0.5b",
        "name": "Qwen2.5-Coder-0.5B-Instruct",
        "params": "494M",
        "badge": "CODING",
        "desc": "Chuyên viết code Python/JS/SQL/Regex, sửa bug và giải thích thuật toán ngắn gọn.",
    },
    {
        "id": "chimera-gold-0.5b",
        "name": "Chimera-Gold-0.5B (Huấn luyện từ Dữ liệu Chuẩn 100%)",
        "params": "494M",
        "badge": "GOLDEN DISTILLED",
        "desc": "Model AI mới được tinh chỉnh LoRA trực tiếp từ tập dữ liệu đúng 100% của con người & unit test.",
    },
    {
        "id": "smollm2-360m",
        "name": "SmolLM2-360M-Instruct",
        "params": "360M",
        "badge": "ULTRA-LIGHT",
        "desc": "Model siêu nhỏ 360M của HuggingFace (tự động hoán đổi VRAM an toàn dưới 2.1GB).",
    },
]


class ChimeraEngine:
    """
    Unified Ultra-Light Multi-Skill Engine (Chimera-0.5B) with Streaming & Law-2 VRAM Governor:
    - Tier 0 (CPU): ThalamusRouter (multilingual-e5-small 118M) -> ~15-25ms routing, 0 MB VRAM
    - Tier 1 (GPU Hot-Resident):
        * 'general': Qwen2.5-0.5B-Instruct (~942 MB VRAM)
        * 'code':    Qwen2.5-Coder-0.5B-Instruct (~951 MB VRAM)
    - Tier 1 Standby (RAM -> Hot-Swap GPU under 2.1GB VRAM cap):
        * 'smol':    SmolLM2-360M-Instruct (~698 MB)
    """

    VRAM_CAP_MB = 2100.0

    def __init__(self):
        t0 = time.perf_counter()
        self._lock = threading.Lock()
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"

        print("[Chimera] Loading Tier-0 Thalamus Router on CPU...")
        self.router = ThalamusRouter()
        self.vault = VerifiedKnowledgeVault(self.router)

        self.experts: dict[str, AutoModelForCausalLM] = {}
        self.tokenizers: dict[str, AutoTokenizer] = {}
        self.resident_on_gpu: set[str] = set()

        expert_specs = [
            ("general", BASE_DIR / "models" / "raw" / "Qwen2.5-0.5B-Instruct", True),
            ("code", BASE_DIR / "models" / "raw" / "Qwen2.5-Coder-0.5B-Instruct", True),
            ("gold", BASE_DIR / "models" / "merged" / "Chimera-Gold-0.5B", False),
            ("smol", BASE_DIR / "models" / "raw" / "SmolLM2-360M-Instruct", False),
        ]

        for name, path, preload_gpu in expert_specs:
            if not path.exists():
                continue
            target_dev = self.device if preload_gpu else "cpu"
            print(f"[Chimera] Loading Expert '{name}' -> {target_dev}...")
            tok = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)
            mdl = AutoModelForCausalLM.from_pretrained(
                str(path),
                dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map=target_dev,
                attn_implementation="sdpa" if torch.cuda.is_available() else "eager",
                use_kernels=False,
                trust_remote_code=True,
            )
            mdl.eval()
            self.tokenizers[name] = tok
            self.experts[name] = mdl
            if preload_gpu and self.device.startswith("cuda"):
                self.resident_on_gpu.add(name)

        self.boot_time_s = round(time.perf_counter() - t0, 2)
        # Quick 1-token CUDA kernel warmup so first user query has ultra-low TTFT
        if "general" in self.experts and self.device.startswith("cuda"):
            with torch.inference_mode():
                w_in = self.tokenizers["general"](["Hi"], return_tensors="pt").to(self.device)
                self.experts["general"].generate(**w_in, max_new_tokens=1, do_sample=False)
        print(f"[Chimera] Ready in {self.boot_time_s}s | Total VRAM: {self.get_vram_mb():.1f} MB")

    def get_vram_mb(self) -> float:
        if torch.cuda.is_available():
            return round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
        return 0.0

    def get_status(self) -> dict:
        vram_mb = self.get_vram_mb()
        total_vram_mb = (
            round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 0)
            if torch.cuda.is_available()
            else 0
        )
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU Only"
        return {
            "gpu_name": gpu_name,
            "vram_allocated_mb": vram_mb,
            "vram_budget_mb": self.VRAM_CAP_MB,
            "vram_total_mb": total_vram_mb,
            "resident_gpu_experts": sorted(list(self.resident_on_gpu)),
            "loaded_experts": list(self.experts.keys()),
            "boot_time_s": self.boot_time_s,
            "models": MODEL_CATALOG,
        }

    def _ensure_on_gpu(self, expert_key: str) -> float:
        """Law-2 VRAM Governor: ensures requested expert is on GPU while keeping VRAM <= 2.1GB."""
        if not self.device.startswith("cuda") or expert_key in self.resident_on_gpu:
            return 0.0

        t0 = time.perf_counter()
        # Evict non-general secondary expert first so total VRAM stays < 1.9 GB
        evict_order = [k for k in ["smol", "gold", "code"] if k in self.resident_on_gpu and k != expert_key]
        for victim in evict_order:
            self.experts[victim].to("cpu")
            self.resident_on_gpu.discard(victim)
        torch.cuda.empty_cache()

        self.experts[expert_key].to(self.device)
        self.resident_on_gpu.add(expert_key)
        return (time.perf_counter() - t0) * 1000.0

    def _resolve_expert(self, model_id: str, latest_user_text: str) -> tuple[str, str, float, float]:
        """Returns (expert_key, intent, confidence, route_ms)."""
        if model_id == "qwen2.5-0.5b":
            return "general", "manual_general", 1.0, 0.0
        if model_id == "qwen2.5-coder-0.5b":
            return "code", "manual_code", 1.0, 0.0
        if model_id == "chimera-gold-0.5b" and "gold" in self.experts:
            return "gold", "manual_gold", 1.0, 0.0
        if model_id == "smollm2-360m" and "smol" in self.experts:
            return "smol", "manual_smol", 1.0, 0.0

        # Default: chimera-auto via ThalamusRouter
        intent, conf, route_ms = self.router.route(latest_user_text)
        expert_key = "code" if intent == "code" else "general"
        return expert_key, intent, conf, route_ms

    def _plan_tool_call(self, user_text: str) -> dict | None:
        """Uses resident 0.5B general model to pick a local tool and JSON arguments."""
        tok = self.tokenizers["general"]
        mdl = self.experts["general"]
        tools_summary = "\n".join(
            f"- {t['name']}({', '.join(t['args'].keys())}): {t['description']}"
            for t in TOOL_SPECS
        )
        sys_p = (
            "Bạn là bộ chọn công cụ (Tool Caller). Dựa vào câu hỏi, hãy chọn 1 công cụ phù hợp nhất và trả về DUY NHẤT 1 JSON:\n"
            '{"tool": "<tên_tool>", "args": {<tham_số>}}\n'
            'Nếu không cần công cụ, trả về: {"tool": "none", "args": {}}\n\n'
            f"Danh sách công cụ:\n{tools_summary}\n\n"
            "Ví dụ:\n"
            'User: "Bây giờ là mấy giờ?" -> {"tool": "get_current_time", "args": {}}\n'
            'User: "Tính 125 * 48 + sqrt(144)" -> {"tool": "calculate", "args": {"expression": "125 * 48 + sqrt(144)"}}\n'
            'User: "Tìm kiếm thông tin về Nikola Tesla" -> {"tool": "web_search", "args": {"query": "Nikola Tesla"}}'
        )
        msgs = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": user_text},
        ]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok([txt], return_tensors="pt").to(mdl.device)
        with torch.inference_mode():
            out = mdl.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
        raw = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            return None
        try:
            parsed = json.loads(m.group(0))
            t_name = parsed.get("tool")
            if t_name in TOOL_HANDLERS:
                return {"tool": t_name, "args": parsed.get("args") or {}}
        except Exception:
            return None
        return None

    def _default_system_prompt(self, expert_key: str, intent: str, json_mode: bool) -> str:
        if json_mode or intent == "tool_json":
            return (
                "Bạn là bộ xử lý AI tốc độ cao. Nếu người dùng yêu cầu JSON hoặc trích xuất dữ liệu, "
                "chỉ trả về JSON hợp lệ đúng yêu cầu, không giải thích dài dòng."
            )
        if expert_key == "code":
            return (
                "Bạn là chuyên gia lập trình siêu tốc Chimera-Coder. "
                "Viết code sạch, tối ưu, đúng chuẩn và giải thích cực kỳ ngắn gọn."
            )
        return (
            "Bạn là Chimera-0.5B, trợ lý AI đa kỹ năng phản ứng siêu nhanh. "
            "Trả lời chính xác, rõ ràng, tự nhiên và đi thẳng vào trọng tâm."
        )

    def stream_chat(
        self,
        messages: list[dict],
        model_id: str = "chimera-auto",
        temperature: float = 0.2,
        top_p: float = 0.9,
        max_new_tokens: int = 512,
        system_prompt: str | None = None,
        json_mode: bool = False,
        tools_enabled: bool = True,
        strict_mode: bool = True,
        stop_event: threading.Event | None = None,
    ) -> Generator[dict, None, None]:
        """
        Streams events:
          {"type": "meta", ...routing & hardware info...}
          {"type": "delta", "content": "...", "ttft_ms": ...}
          {"type": "done", ...final speed & VRAM stats...}
        """
        latest_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                latest_user = str(m.get("content", ""))
                break

        expert_key, intent, conf, route_ms = self._resolve_expert(model_id, latest_user)

        # Layer 2: Verified Knowledge Vault (0 MB VRAM, ~12ms CPU lookup)
        vault_hit = None
        if strict_mode and latest_user and not json_mode and intent != "tool_use":
            vault_hit = self.vault.lookup(latest_user)
            if vault_hit and vault_hit["score"] >= 0.93:
                rec = vault_hit["record"]
                ans = rec["response"]
                yield {
                    "type": "meta",
                    "model_id": model_id,
                    "expert": "verified_vault",
                    "intent": "exact_truth",
                    "confidence": vault_hit["score"],
                    "route_ms": vault_hit["ms"],
                    "prompt_tokens": 0,
                    "vram_mb": self.get_vram_mb(),
                }
                yield {
                    "type": "tool",
                    "ok": True,
                    "tool": "verified_knowledge_vault",
                    "args": {"similarity": vault_hit["score"]},
                    "result": {"verified_by": rec.get("verified_by", "human_verified"), "category": rec.get("category", "general")},
                    "ms": vault_hit["ms"],
                }
                yield {"type": "delta", "content": ans, "ttft_ms": vault_hit["ms"]}
                yield {
                    "type": "done",
                    "expert": "verified_vault",
                    "intent": "exact_truth",
                    "confidence": vault_hit["score"],
                    "route_ms": vault_hit["ms"],
                    "ttft_ms": vault_hit["ms"],
                    "gen_ms": vault_hit["ms"],
                    "prompt_tokens": 0,
                    "tokens": len(ans.split()),
                    "tok_per_sec": 999.0,
                    "vram_mb": self.get_vram_mb(),
                    "stopped": False,
                }
                return

        with self._lock:
            swap_ms = self._ensure_on_gpu(expert_key)
            tok = self.tokenizers[expert_key]
            mdl = self.experts[expert_key]

            tool_exec = None
            if tools_enabled and not json_mode and intent == "tool_use" and latest_user:
                plan = self._plan_tool_call(latest_user)
                if plan:
                    tool_exec = execute_tool(plan["tool"], plan["args"])
                    yield {"type": "tool", **tool_exec}

            sys_text = (
                system_prompt.strip()
                if system_prompt and system_prompt.strip()
                else self._default_system_prompt(expert_key, intent, json_mode)
            )
            if json_mode and "JSON" not in sys_text.upper():
                sys_text += " Bắt buộc chỉ trả về định dạng JSON hợp lệ."

            chat_msgs = [{"role": "system", "content": sys_text}]
            for m in messages[-12:]:
                role = m.get("role", "user")
                content = str(m.get("content", "")).strip()
                if role in ("user", "assistant") and content:
                    chat_msgs.append({"role": role, "content": content})

            if tool_exec is not None and chat_msgs[-1]["role"] == "user":
                tool_json = json.dumps(tool_exec.get("result", tool_exec), ensure_ascii=False)
                chat_msgs[-1]["content"] = (
                    f"{chat_msgs[-1]['content']}\n\n"
                    f"[Kết quả thực tế từ công cụ `{tool_exec['tool']}`]:\n{tool_json}\n"
                    "Hãy dựa vào kết quả thực tế trên để trả lời ngắn gọn, chính xác bằng tiếng Việt."
                )
            elif strict_mode and vault_hit and vault_hit["score"] >= 0.85 and chat_msgs[-1]["role"] == "user":
                ref_ans = vault_hit["record"]["response"]
                chat_msgs[-1]["content"] = (
                    f"{chat_msgs[-1]['content']}\n\n"
                    f"[Tham chiếu từ Kho Sự Thật Chuẩn 100% (score={vault_hit['score']})]:\n{ref_ans}\n"
                    "Chỉ trả lời dựa trên sự thật đã kiểm chứng, không suy diễn sai lệch."
                )

            prompt_text = tok.apply_chat_template(
                chat_msgs, tokenize=False, add_generation_prompt=True
            )
            inputs = tok([prompt_text], return_tensors="pt").to(mdl.device)
            prompt_tokens = int(inputs["input_ids"].shape[1])

            yield {
                "type": "meta",
                "model_id": model_id,
                "expert": expert_key,
                "intent": intent,
                "confidence": round(conf, 3),
                "route_ms": round(route_ms, 1),
                "swap_ms": round(swap_ms, 1),
                "prompt_tokens": prompt_tokens,
                "vram_mb": self.get_vram_mb(),
            }

            streamer = TextIteratorStreamer(
                tok, skip_prompt=True, skip_special_tokens=True, timeout=30.0
            )
            stop_criteria = StoppingCriteriaList()
            if stop_event is not None:
                stop_criteria.append(EventStoppingCriteria(stop_event))

            do_sample = temperature > 0.05
            gen_kwargs = dict(
                **inputs,
                streamer=streamer,
                max_new_tokens=max(16, min(int(max_new_tokens), 1536)),
                do_sample=do_sample,
                repetition_penalty=1.08,
                pad_token_id=tok.eos_token_id,
                stopping_criteria=stop_criteria,
            )
            if do_sample:
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)

            def _run_gen():
                try:
                    with torch.inference_mode():
                        mdl.generate(**gen_kwargs)
                except Exception as exc:
                    print(f"[Chimera] Generation error: {exc}")
                    streamer.end()

            t_start = time.perf_counter()
            worker = threading.Thread(target=_run_gen, daemon=True)
            worker.start()

            ttft_ms = None
            full_chunks: list[str] = []
            for piece in streamer:
                if not piece:
                    continue
                now = time.perf_counter()
                if ttft_ms is None:
                    ttft_ms = round((now - t_start) * 1000.0, 1)
                full_chunks.append(piece)
                yield {
                    "type": "delta",
                    "content": piece,
                    "ttft_ms": ttft_ms,
                }

            worker.join(timeout=2.0)
            total_gen_s = max(1e-6, time.perf_counter() - t_start)
            full_reply = "".join(full_chunks)
            completion_tokens = len(tok.encode(full_reply, add_special_tokens=False))
            tps = completion_tokens / total_gen_s

            yield {
                "type": "done",
                "expert": expert_key,
                "intent": intent,
                "confidence": round(conf, 3),
                "route_ms": round(route_ms, 1),
                "ttft_ms": ttft_ms if ttft_ms is not None else round(total_gen_s * 1000.0, 1),
                "gen_ms": round(total_gen_s * 1000.0, 1),
                "prompt_tokens": prompt_tokens,
                "tokens": completion_tokens,
                "tok_per_sec": round(tps, 1),
                "vram_mb": self.get_vram_mb(),
                "stopped": bool(stop_event and stop_event.is_set()),
            }

    def ask(self, prompt: str, max_new_tokens: int = 160, model_id: str = "chimera-auto") -> dict:
        reply_parts = []
        done_info = {}
        for ev in self.stream_chat(
            messages=[{"role": "user", "content": prompt}],
            model_id=model_id,
            temperature=0.0,
            max_new_tokens=max_new_tokens,
        ):
            if ev["type"] == "delta":
                reply_parts.append(ev["content"])
            elif ev["type"] == "done":
                done_info = ev
        done_info["reply"] = "".join(reply_parts).strip()
        return done_info


if __name__ == "__main__":
    engine = ChimeraEngine()
    res = engine.ask("Xin chào! Giới thiệu bản thân trong 1 câu ngắn.")
    print(res)
