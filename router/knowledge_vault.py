import json
import time
from pathlib import Path
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
GOLDEN_PATH = BASE_DIR / "data" / "golden_dataset.jsonl"


class VerifiedKnowledgeVault:
    """
    Layer 2 Zero-Hallucination Guard:
    Indexes 100%-verified facts/code/answers from `data/golden_dataset.jsonl`
    using the CPU-resident multilingual-e5-small embedder (0 MB VRAM).
    Auto-reloads whenever golden_dataset.jsonl is updated.
    """

    def __init__(self, router, data_path: Path = GOLDEN_PATH):
        self.router = router
        self.data_path = data_path
        self._last_mtime = 0.0
        self.records: list[dict] = []
        self.vectors: torch.Tensor | None = None
        self.refresh_if_needed()

    def refresh_if_needed(self):
        if not self.data_path.exists():
            return
        mtime = self.data_path.stat().st_mtime
        if mtime == self._last_mtime and self.vectors is not None:
            return

        recs = []
        for line in self.data_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get("prompt") and obj.get("response"):
                    recs.append(obj)
            except Exception:
                continue

        self.records = recs
        if recs:
            texts = [f"passage: {r['prompt']}" for r in recs]
            self.vectors = self.router._embed(texts)
        else:
            self.vectors = None
        self._last_mtime = mtime

    def lookup(self, user_text: str) -> dict | None:
        """
        Returns best verified match with similarity score and latency_ms.
        - score >= 0.92: Exact/near-exact verified truth -> return directly!
        - score >= 0.85: Strong grounding hint -> inject into prompt!
        """
        self.refresh_if_needed()
        if self.vectors is None or not self.records:
            return None

        t0 = time.perf_counter()
        q_vec = self.router._embed([f"query: {user_text}"])[0]
        sims = torch.matmul(self.vectors, q_vec)
        best_idx = int(torch.argmax(sims).item())
        best_score = float(sims[best_idx].item())
        ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "score": round(best_score, 4),
            "ms": ms,
            "record": self.records[best_idx],
        }
