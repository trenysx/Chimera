import json
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.steal_knowledge import harvest_knowledge
from src.train_golden import train_golden_model
from src.purify_weights import purify_model
from benchmarks.eval_suite import benchmark_model

LOG_PATH = BASE_DIR / "benchmarks" / "evolution_log.json"
GOLD_DIR = BASE_DIR / "models" / "merged" / "Chimera-Gold-0.5B"
GGUF_OUT = BASE_DIR / "models" / "gguf" / "Chimera-Gold-0.5B-Q8_0.gguf"
CONVERTER = BASE_DIR / "bin" / "llama_conv" / "convert_hf_to_gguf.py"


def export_gguf_if_possible() -> dict:
    if not CONVERTER.exists():
        return {"exported": False, "reason": "converter_not_found"}
    GGUF_OUT.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(CONVERTER),
        str(GOLD_DIR),
        "--outfile",
        str(GGUF_OUT),
        "--outtype",
        "q8_0",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return {"exported": proc.returncode == 0, "gguf": str(GGUF_OUT)}


def run_cycle(epochs: int = 3, retrain: bool = True) -> dict:
    cycle_start = time.perf_counter()
    print("=" * 60)
    print("CHIMERA KNOWLEDGE DISTILLATION + PURIFICATION + GGUF CYCLE")
    print("=" * 60)

    harvest_res = harvest_knowledge()
    print(f"[Harvest] {harvest_res}")
    train_res = train_golden_model(epochs=epochs) if retrain else {"skipped": True}
    purify_res = purify_model()
    bench_res = benchmark_model(str(GOLD_DIR))

    passed_law6 = bench_res["score_pct"] >= 90.0
    gguf_res = export_gguf_if_possible() if passed_law6 else {"exported": False, "reason": "failed_law6"}
    entry = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "passed_law6": passed_law6,
        "harvest": harvest_res,
        "train": train_res,
        "purify": purify_res,
        "gguf": gguf_res,
        "benchmark": {
            "score_pct": bench_res["score_pct"],
            "avg_tok_per_sec": bench_res["avg_tok_per_sec"],
            "vram_mb": bench_res["vram_mb"],
            "details": bench_res["details"],
        },
        "total_cycle_s": round(time.perf_counter() - cycle_start, 2),
    }

    history = []
    if LOG_PATH.exists():
        try:
            history = json.loads(LOG_PATH.read_text(encoding="utf-8"))
        except Exception:
            history = []
    history.append(entry)
    LOG_PATH.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[AutoImprove] Cycle finished | Law-6 Pass={passed_law6} | Log -> {LOG_PATH}")
    return entry


if __name__ == "__main__":
    retrain_flag = "--purify-only" not in sys.argv
    run_cycle(epochs=5, retrain=retrain_flag)
