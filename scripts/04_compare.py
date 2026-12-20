"""So sanh nhieu model bang dung bo benchmark cua du an Chimera.

- Tai su dung benchmarks/eval_suite.py (4 bai test: VI chat, code, JSON tool, logic).
- Ket qua ghi ra output/comparison_report.json (KHONG ghi de baseline_report.json).

Cach dung:
  python scripts/04_compare.py
  python scripts/04_compare.py <path-model-1> <path-model-2> ...
"""

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from benchmarks.eval_suite import benchmark_model  # noqa: E402

DEFAULT_TARGETS = [
    BASE_DIR / "models" / "raw" / "Qwen2.5-0.5B-Instruct",
    BASE_DIR / "models" / "raw" / "Qwen2.5-Coder-0.5B-Instruct",
    BASE_DIR / "models" / "raw" / "SmolLM2-360M-Instruct",
    BASE_DIR / "models" / "merged" / "Chimera-0.5B-SLERP",
    BASE_DIR / "models" / "merged" / "Chimera-Gold-0.5B",
]


def main() -> None:
    targets = sys.argv[1:] or [str(t) for t in DEFAULT_TARGETS]
    report = []
    for target in targets:
        if not Path(target).exists():
            print(f"[skip] khong thay: {target}")
            continue
        report.append(benchmark_model(target))

    out_file = BASE_DIR / "output" / "comparison_report.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_file}")


if __name__ == "__main__":
    main()
