import json
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
GOLDEN_PATH = BASE_DIR / "data" / "golden_dataset.jsonl"
WRONG_PATH = BASE_DIR / "data" / "wrong_dataset.jsonl"
MEMORY_PATH = BASE_DIR / "data" / "self_memory.json"
ENTROPY_PATH = BASE_DIR / "benchmarks" / "entropy_probe_report.json"
NOTES_PATH = BASE_DIR / "benchmarks" / "workspace_notes.json"


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def run_workspace_reflection() -> dict:
    """
    Continuous Global Workspace Self-Monitoring Cycle:
    1. Reads memories, flagged wrong samples, and entropy probe reports.
    2. Finds high-entropy uncertain topics (FinalEnt > 1.5 or AvgGenEnt > 1.2)
       and flagged errors not yet covered by golden_dataset.jsonl.
    3. Writes actionable study notes to benchmarks/workspace_notes.json.
    """
    t0 = time.perf_counter()
    golden = _load_jsonl(GOLDEN_PATH)
    wrong = _load_jsonl(WRONG_PATH)
    memories = []
    if MEMORY_PATH.exists():
        try:
            memories = json.loads(MEMORY_PATH.read_text(encoding="utf-8"))
        except Exception:
            memories = []

    entropy_results = []
    if ENTROPY_PATH.exists():
        try:
            entropy_results = json.loads(ENTROPY_PATH.read_text(encoding="utf-8")).get("results", [])
        except Exception:
            entropy_results = []

    golden_prompts = {g.get("prompt", "").strip().lower() for g in golden}

    knowledge_gaps = []
    seen_prompts = set()

    # 1. Flag high-entropy probes (model uncertainty)
    for item in entropy_results:
        p = item.get("prompt", "").strip()
        f_ent = float(item.get("final_layer_entropy", 0.0))
        g_ent = float(item.get("avg_generation_entropy", 0.0))
        if (f_ent > 1.5 or g_ent > 1.2) and p.lower() not in golden_prompts and p.lower() not in seen_prompts:
            seen_prompts.add(p.lower())
            knowledge_gaps.append({
                "source": "high_entropy_probe",
                "prompt": p,
                "final_entropy": f_ent,
                "gen_entropy": g_ent,
                "action_needed": "Cần bổ sung đáp án chuẩn 100% vào golden_dataset.jsonl",
            })

    # 2. Flag wrong answers not yet resolved in golden_dataset
    for w in wrong:
        p = w.get("prompt", "").strip()
        if p and p.lower() not in golden_prompts and p.lower() not in seen_prompts:
            seen_prompts.add(p.lower())
            knowledge_gaps.append({
                "source": "flagged_wrong",
                "prompt": p,
                "wrong_sample": w.get("wrong_response", "")[:100],
                "action_needed": "Đã đánh dấu sai — cần thêm đáp án đúng để train bù",
            })

    notes = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cycle_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "summary": {
            "golden_count": len(golden),
            "wrong_count": len(wrong),
            "memory_count": len(memories),
            "unresolved_gaps": len(knowledge_gaps),
        },
        "knowledge_gaps": knowledge_gaps,
    }
    NOTES_PATH.write_text(json.dumps(notes, indent=2, ensure_ascii=False), encoding="utf-8")
    return notes


if __name__ == "__main__":
    import sys
    if "--daemon" in sys.argv:
        print("[WorkspaceLoop] Started continuous self-monitoring loop (every 60s)...")
        while True:
            res = run_workspace_reflection()
            print(f"[{res['updated_at']}] Gaps={res['summary']['unresolved_gaps']} | Golden={res['summary']['golden_count']}")
            time.sleep(60)
    else:
        res = run_workspace_reflection()
        print(json.dumps(res, indent=2, ensure_ascii=False))
