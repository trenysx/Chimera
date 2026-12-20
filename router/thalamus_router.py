import time
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

BASE_DIR = Path(__file__).resolve().parent.parent
E5_DIR = BASE_DIR / "models" / "raw" / "multilingual-e5-small"

INTENT_PROTOTYPES = {
    "tool_use": [
        "query: mấy giờ rồi hôm nay ngày bao nhiêu xem giờ hiện tại",
        "query: tính toán phép tính căn bậc hai phần trăm biểu thức toán",
        "query: chạy thử code python thực thi đoạn code xem kết quả",
        "query: kiểm tra cấu hình máy cpu ram ổ đĩa dung lượng trống",
        "query: liệt kê file thư mục dự án đọc file trong máy",
        "query: tìm kiếm trên mạng tra cứu thông tin internet wikipedia",
    ],
    "code": [
        "query: write python code function script debug algorithm sql regex",
        "query: viết hàm python javascript sửa lỗi lập trình giải thuật",
    ],
    "tool_json": [
        "query: trích xuất thành json chỉ trả về json format json",
        "query: extract json payload convert text to json schema",
    ],
    "reflex_chat": [
        "query: hello hi xin chào cảm ơn tạm biệt là gì giải thích ngắn gọn",
        "query: tóm tắt dịch câu này hỏi đáp kiến thức thông thường",
    ],
}


class ThalamusRouter:
    """CPU-resident ultra-fast Semantic Router (<15ms) using multilingual-e5-small (118M)."""

    def __init__(self, model_dir: str | Path = E5_DIR):
        self.device = torch.device("cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModel.from_pretrained(str(model_dir)).to(self.device)
        self.model.eval()
        self.proto_vecs = self._build_prototypes()

    @torch.no_grad()
    def _embed(self, texts: list[str]) -> torch.Tensor:
        batch = self.tokenizer(
            texts, max_length=128, padding=True, truncation=True, return_tensors="pt"
        ).to(self.device)
        out = self.model(**batch)
        mask = batch["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
        pooled = torch.sum(out.last_hidden_state * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
        return F.normalize(pooled, p=2, dim=1)

    def _build_prototypes(self) -> dict[str, torch.Tensor]:
        protos = {}
        for intent, examples in INTENT_PROTOTYPES.items():
            vecs = self._embed(examples)
            mean_vec = F.normalize(vecs.mean(dim=0, keepdim=True), p=2, dim=1)
            protos[intent] = mean_vec.squeeze(0)
        return protos

    def route(self, user_text: str) -> tuple[str, float, float]:
        """Returns (intent, confidence, latency_ms)."""
        t0 = time.perf_counter()
        q_vec = self._embed([f"query: {user_text}"])[0]
        scores = {intent: float(torch.dot(q_vec, p_vec)) for intent, p_vec in self.proto_vecs.items()}
        best_intent = max(scores, key=scores.get)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return best_intent, scores[best_intent], latency_ms


if __name__ == "__main__":
    router = ThalamusRouter()
    for q in [
        "Viết hàm Python kiểm tra số nguyên tố",
        "Mở trình duyệt Chrome và xuất JSON",
        "Xin chào, bạn khỏe không?",
    ]:
        intent, conf, ms = router.route(q)
        print(f"[{ms:5.1f} ms] '{q}' -> {intent} (score={conf:.3f})")
