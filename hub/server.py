import json
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
HUB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.chimera_engine import ChimeraEngine, MODEL_CATALOG
from src.tools import TOOL_SPECS, execute_tool

app = FastAPI(title="Chimera-0.5B AI Chat Hub", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine: Optional[ChimeraEngine] = None
active_stop_events: dict[str, threading.Event] = {}


@app.on_event("startup")
def startup_load_engine():
    global engine
    if engine is None:
        engine = ChimeraEngine()


class ChatMessage(BaseModel):
    role: str
    content: str


class HubChatRequest(BaseModel):
    request_id: Optional[str] = None
    model: str = "chimera-auto"
    messages: list[ChatMessage]
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.05, le=1.0)
    max_tokens: int = Field(default=512, ge=16, le=1536)
    system_prompt: Optional[str] = None
    json_mode: bool = False
    tools_enabled: bool = True
    strict_mode: bool = True


class StopRequest(BaseModel):
    request_id: Optional[str] = None


class OpenAIChatRequest(BaseModel):
    model: str = "chimera-auto"
    messages: list[ChatMessage]
    temperature: float = 0.2
    top_p: float = 0.9
    max_tokens: int = 512
    stream: bool = False


@app.get("/")
def serve_index():
    return FileResponse(HUB_DIR / "index.html")


class GoldenSampleRequest(BaseModel):
    prompt: str
    response: str
    category: str = "general"


@app.get("/api/tools")
def api_tools():
    return {"tools": TOOL_SPECS}


@app.post("/api/golden")
def api_save_golden(req: GoldenSampleRequest):
    return execute_tool(
        "save_golden_example",
        {"prompt": req.prompt, "response": req.response, "category": req.category},
    )


class WrongSampleRequest(BaseModel):
    prompt: str
    wrong_response: str
    reason: str = "user_flagged_error"


@app.post("/api/wrong")
def api_save_wrong(req: WrongSampleRequest):
    wrong_file = BASE_DIR / "data" / "wrong_dataset.jsonl"
    wrong_file.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "prompt": req.prompt.strip(),
        "wrong_response": req.wrong_response.strip(),
        "reason": req.reason.strip(),
    }
    with wrong_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    total = sum(1 for ln in wrong_file.read_text(encoding="utf-8").splitlines() if ln.strip())
    return {"ok": True, "total_wrong_samples": total}


@app.get("/api/status")
def api_status():
    if engine is None:
        return JSONResponse({"ready": False}, status_code=503)
    data = engine.get_status()
    data["ready"] = True
    return data


@app.post("/api/chat/stop")
def api_stop(req: StopRequest):
    if req.request_id and req.request_id in active_stop_events:
        active_stop_events[req.request_id].set()
        return {"stopped": True, "request_id": req.request_id}
    for ev in list(active_stop_events.values()):
        ev.set()
    return {"stopped": True, "all": True}


@app.post("/api/chat/stream")
def api_chat_stream(req: HubChatRequest):
    req_id = req.request_id or str(uuid.uuid4())
    stop_ev = threading.Event()
    active_stop_events[req_id] = stop_ev

    msgs = [{"role": m.role, "content": m.content} for m in req.messages]

    def event_gen():
        try:
            for ev in engine.stream_chat(
                messages=msgs,
                model_id=req.model,
                temperature=req.temperature,
                top_p=req.top_p,
                max_new_tokens=req.max_tokens,
                system_prompt=req.system_prompt,
                json_mode=req.json_mode,
                tools_enabled=req.tools_enabled,
                strict_mode=req.strict_mode,
                stop_event=stop_ev,
            ):
                ev["request_id"] = req_id
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        finally:
            active_stop_events.pop(req_id, None)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------- OpenAI-Compatible API (/v1/models, /v1/chat/completions) ----------------


@app.get("/v1/models")
def openai_list_models():
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {
                "id": m["id"],
                "object": "model",
                "created": now,
                "owned_by": "chimera-local",
            }
            for m in MODEL_CATALOG
        ],
    }


@app.post("/v1/chat/completions")
def openai_chat_completions(req: OpenAIChatRequest):
    comp_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    sys_prompt = None
    msgs = []
    for m in req.messages:
        if m.role == "system":
            sys_prompt = m.content
        else:
            msgs.append({"role": m.role, "content": m.content})

    if req.stream:
        def oai_stream():
            for ev in engine.stream_chat(
                messages=msgs,
                model_id=req.model,
                temperature=req.temperature,
                top_p=req.top_p,
                max_new_tokens=req.max_tokens,
                system_prompt=sys_prompt,
            ):
                if ev["type"] == "delta":
                    chunk = {
                        "id": comp_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": ev["content"]},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                elif ev["type"] == "done":
                    end_chunk = {
                        "id": comp_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    yield f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"

        return StreamingResponse(oai_stream(), media_type="text/event-stream")

    parts = []
    done_meta = {}
    for ev in engine.stream_chat(
        messages=msgs,
        model_id=req.model,
        temperature=req.temperature,
        top_p=req.top_p,
        max_new_tokens=req.max_tokens,
        system_prompt=sys_prompt,
    ):
        if ev["type"] == "delta":
            parts.append(ev["content"])
        elif ev["type"] == "done":
            done_meta = ev

    content = "".join(parts).strip()
    p_tok = done_meta.get("prompt_tokens", 0)
    c_tok = done_meta.get("tokens", 0)
    return {
        "id": comp_id,
        "object": "chat.completion",
        "created": created,
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "total_tokens": p_tok + c_tok,
        },
        "chimera_telemetry": done_meta,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
