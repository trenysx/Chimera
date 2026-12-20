use axum::{
    extract::State,
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        Html, IntoResponse, Json,
    },
    routing::{get, post},
    Router,
};
use chrono::Local;
use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    convert::Infallible,
    fs::{self, OpenOptions},
    io::Write,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};
use tower_http::cors::CorsLayer;
use uuid::Uuid;

#[derive(Clone)]
struct AppState {
    base_dir: PathBuf,
    http: Client,
    llama_url: String,
    stop_flags: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>>,
}

#[derive(Deserialize)]
struct ChatMsg {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct HubChatReq {
    request_id: Option<String>,
    model: Option<String>,
    messages: Vec<ChatMsg>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    max_tokens: Option<u32>,
    system_prompt: Option<String>,
    json_mode: Option<bool>,
    tools_enabled: Option<bool>,
    strict_mode: Option<bool>,
}

#[derive(Deserialize)]
struct StopReq {
    request_id: Option<String>,
}

#[derive(Deserialize)]
struct GoldenReq {
    prompt: String,
    response: String,
    category: Option<String>,
}

#[derive(Deserialize)]
struct WrongReq {
    prompt: String,
    wrong_response: String,
    reason: Option<String>,
}

#[derive(Deserialize)]
struct LabRunReq {
    prompt: String,
}

#[derive(Deserialize)]
struct OpenAIChatReq {
    model: Option<String>,
    messages: Vec<ChatMsg>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    max_tokens: Option<u32>,
    stream: Option<bool>,
}

/* ---------------- Fast Pure-Rust Math Evaluator ---------------- */
fn eval_math(expr: &str) -> Result<f64, String> {
    let cleaned = expr
        .replace('^', "**")
        .replace('×', "*")
        .replace('÷', "/")
        .replace(' ', "");
    let chars: Vec<char> = cleaned.chars().collect();
    let mut pos = 0;

    fn parse_expr(c: &[char], p: &mut usize) -> Result<f64, String> {
        let mut val = parse_term(c, p)?;
        while *p < c.len() {
            match c[*p] {
                '+' => {
                    *p += 1;
                    val += parse_term(c, p)?;
                }
                '-' => {
                    *p += 1;
                    val -= parse_term(c, p)?;
                }
                _ => break,
            }
        }
        Ok(val)
    }

    fn parse_term(c: &[char], p: &mut usize) -> Result<f64, String> {
        let mut val = parse_power(c, p)?;
        while *p < c.len() {
            match c[*p] {
                '*' => {
                    *p += 1;
                    val *= parse_power(c, p)?;
                }
                '/' => {
                    *p += 1;
                    let d = parse_power(c, p)?;
                    if d.abs() < 1e-12 {
                        return Err("Division by zero".into());
                    }
                    val /= d;
                }
                _ => break,
            }
        }
        Ok(val)
    }

    fn parse_power(c: &[char], p: &mut usize) -> Result<f64, String> {
        let base = parse_unary(c, p)?;
        if *p + 1 < c.len() && c[*p] == '*' && c[*p + 1] == '*' {
            *p += 2;
            let exp = parse_power(c, p)?;
            return Ok(base.powf(exp));
        }
        Ok(base)
    }

    fn parse_unary(c: &[char], p: &mut usize) -> Result<f64, String> {
        if *p < c.len() && c[*p] == '-' {
            *p += 1;
            return Ok(-parse_unary(c, p)?);
        }
        if *p < c.len() && c[*p] == '+' {
            *p += 1;
            return parse_unary(c, p);
        }
        parse_primary(c, p)
    }

    fn parse_primary(c: &[char], p: &mut usize) -> Result<f64, String> {
        if *p >= c.len() {
            return Err("Unexpected end".into());
        }
        if c[*p] == '(' {
            *p += 1;
            let v = parse_expr(c, p)?;
            if *p >= c.len() || c[*p] != ')' {
                return Err("Missing ')'".into());
            }
            *p += 1;
            return Ok(v);
        }
        // Function name like sqrt(...)
        if c[*p].is_alphabetic() {
            let start = *p;
            while *p < c.len() && c[*p].is_alphabetic() {
                *p += 1;
            }
            let name: String = c[start..*p].iter().collect();
            if name == "pi" {
                return Ok(std::f64::consts::PI);
            }
            if *p < c.len() && c[*p] == '(' {
                *p += 1;
                let arg = parse_expr(c, p)?;
                if *p >= c.len() || c[*p] != ')' {
                    return Err("Missing ')'".into());
                }
                *p += 1;
                return match name.as_str() {
                    "sqrt" => Ok(arg.sqrt()),
                    "abs" => Ok(arg.abs()),
                    "sin" => Ok(arg.sin()),
                    "cos" => Ok(arg.cos()),
                    "tan" => Ok(arg.tan()),
                    "log" => Ok(arg.ln()),
                    "log10" => Ok(arg.log10()),
                    _ => Err(format!("Unknown fn: {}", name)),
                };
            }
            return Err(format!("Unknown ident: {}", name));
        }
        let start = *p;
        while *p < c.len() && (c[*p].is_ascii_digit() || c[*p] == '.') {
            *p += 1;
        }
        if start == *p {
            return Err("Expected number".into());
        }
        let num_str: String = c[start..*p].iter().collect();
        num_str.parse::<f64>().map_err(|e| e.to_string())
    }

    let res = parse_expr(&chars, &mut pos)?;
    if pos != chars.len() {
        return Err("Trailing characters".into());
    }
    Ok(res)
}

/* ---------------- Fast Rust Reflex Router & Vault ---------------- */
fn route_intent(text: &str) -> &'static str {
    let low = text.to_lowercase();
    let words = text.split_whitespace().count();

    // 1. Live System / Math Tools
    if low.contains("mấy giờ") || low.contains("ngày mấy") || low.contains("hôm nay ngày") {
        return "tool_time";
    }
    if (low.contains("tính") || low.contains("sqrt") || low.contains("=") || low.contains("+") || low.contains("*"))
        && low.chars().any(|c| c.is_ascii_digit())
        && !low.contains("python")
    {
        return "tool_calc";
    }
    if low.contains("json") || low.contains("trích xuất") {
        return "tool_json";
    }

    // 2. Work / Structured Mode (check BEFORE generic code keywords like "python" when user asks for a plan/checklist/report)
    let work_cues = [
        "viết mail", "email", "kế hoạch", "tóm tắt", "báo cáo", "checklist",
        "phân tích", "so sánh", "lịch trình", "đề xuất", "slide", "cv",
        "hợp đồng", "quy trình", "tài liệu", "dự án", "việc cần làm",
    ];
    if work_cues.iter().any(|k| low.contains(k)) && !low.contains("viết code") && !low.contains("viết hàm") {
        return "work";
    }

    // 3. Code Mode
    if low.contains("python")
        || low.contains("code")
        || low.contains("hàm ")
        || low.contains("function")
        || low.contains("def ")
        || low.contains("sql")
        || low.contains("rust")
        || low.contains("javascript")
        || low.contains("bug")
        || low.contains("lỗi ")
        || text.contains("```")
        || (text.contains('{') && text.contains('}'))
    {
        return "code";
    }

    // 4. Word Math / Logic Mode (has digits + question words)
    if low.chars().any(|c| c.is_ascii_digit())
        && (low.contains("bao nhiêu") || low.contains("còn lại") || low.contains("tổng cộng") || low.contains("mấy giờ") == false && low.contains("hỏi "))
    {
        return "math_logic";
    }

    // 5. Confide / Emotional Support Mode (Tâm sự)
    let emotional_cues = [
        "mệt", "buồn", "chán", "áp lực", "stress", "cô đơn", "tâm sự",
        "khó khăn", "lo lắng", "thất vọng", "nản", "khóc", "tủi", "bế tắc",
        "không ổn", "mất ngủ", "căng thẳng", "chia sẻ",
    ];
    if emotional_cues.iter().any(|k| low.contains(k)) {
        return "confide";
    }

    // 5.5 Self-capability questions -> quick_chat (never truncate in reflex)
    if low.contains("làm được gì") || low.contains("bạn là ai") || low.contains("chức năng gì") || low.contains("giúp được gì") {
        return "quick_chat";
    }

    // 6. Ultra-Fast Reflex Mode (Phản ứng nhanh: câu rất ngắn)
    if words <= 5 && text.chars().count() <= 28 {
        return "reflex";
    }

    // 7. Quick Casual Chat Mode (Trò chuyện nhanh)
    "quick_chat"
}

fn route_intent_with_context(messages: &[ChatMsg], latest: &str) -> &'static str {
    let direct = route_intent(latest);
    // Keep explicit strong modes immediately
    if matches!(direct, "tool_time" | "tool_calc" | "tool_json" | "code" | "confide" | "work") {
        return direct;
    }

    // For short / ambiguous follow-ups ("sửa lại", "ừ đúng rồi", "cụ thể hơn"...),
    // inherit the active mode from recent user turns so context stays unbroken.
    let word_count = latest.split_whitespace().count();
    let low = latest.to_lowercase();
    let is_followup = word_count <= 12
        || low.contains("trên")
        || low.contains("đó")
        || low.contains("nó")
        || low.contains("sửa")
        || low.contains("thêm")
        || low.contains("ngắn")
        || low.contains("ví dụ")
        || low.contains("tại sao")
        || low.contains("chi tiết")
        || low.contains("thật")
        || low.contains("vậy");

    if is_followup && messages.len() > 1 {
        for m in messages.iter().rev().skip(1).take(4) {
            if m.role == "user" {
                let prev = route_intent(&m.content);
                if matches!(prev, "code" | "confide" | "work" | "tool_json") {
                    return prev;
                }
            }
        }
    }
    direct
}

fn extract_math_expr(text: &str) -> Option<String> {
    let mut out = String::new();
    let allowed = |c: char| {
        c.is_ascii_digit() || "+-*/().^ ".contains(c)
    };
    let s = text.replace("sqrt", "S");
    for ch in s.chars() {
        if ch == 'S' {
            out.push_str("sqrt");
        } else if allowed(ch) {
            out.push(ch);
        }
    }
    let trimmed = out.trim().to_string();
    if trimmed.chars().any(|c| "+-*/^".contains(c)) && trimmed.chars().any(|c| c.is_ascii_digit()) {
        Some(trimmed)
    } else {
        None
    }
}

fn lookup_vault(base_dir: &PathBuf, query: &str) -> Option<(String, String)> {
    let path = base_dir.join("data").join("golden_dataset.jsonl");
    let raw = fs::read_to_string(path).ok()?;
    let q_norm = query.trim().to_lowercase();
    for line in raw.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<Value>(l) {
            let p = v.get("prompt").and_then(|x| x.as_str()).unwrap_or("");
            let r = v.get("response").and_then(|x| x.as_str()).unwrap_or("");
            if !p.is_empty() && !r.is_empty() && p.trim().to_lowercase() == q_norm {
                let cat = v.get("category").and_then(|x| x.as_str()).unwrap_or("general").to_string();
                return Some((r.to_string(), cat));
            }
        }
    }
    None
}

/* ---------------- Persistent Long-Term Memory (data/self_memory.json) ---------------- */
fn load_memories(base_dir: &PathBuf) -> Vec<String> {
    let path = base_dir.join("data").join("self_memory.json");
    fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<Vec<String>>(&s).ok())
        .unwrap_or_default()
}

fn save_memories(base_dir: &PathBuf, mems: &[String]) {
    let path = base_dir.join("data").join("self_memory.json");
    if let Some(p) = path.parent() {
        let _ = fs::create_dir_all(p);
    }
    if let Ok(json_str) = serde_json::to_string_pretty(mems) {
        let _ = fs::write(path, json_str);
    }
}

fn maybe_remember_user_fact(base_dir: &PathBuf, user_text: &str) -> Option<String> {
    let low = user_text.to_lowercase();
    let triggers = [
        "nhớ giúp", "hãy nhớ", "ghi nhớ", "tôi tên là", "mình tên là",
        "gọi tôi là", "gọi mình là", "tôi thích", "sở thích của tôi", "tôi làm nghề",
    ];
    if !triggers.iter().any(|t| low.contains(t)) {
        return None;
    }
    let clean: String = user_text.trim().chars().take(180).collect();
    if clean.len() < 6 {
        return None;
    }
    let mut mems = load_memories(base_dir);
    if !mems.iter().any(|m| m.eq_ignore_ascii_case(&clean)) {
        mems.push(clean.clone());
        if mems.len() > 25 {
            let drain_n = mems.len() - 25;
            mems.drain(0..drain_n);
        }
        save_memories(base_dir, &mems);
    }
    Some(clean)
}

/* ---------------- HTTP Handlers ---------------- */
async fn serve_index(State(st): State<AppState>) -> impl IntoResponse {
    let html_path = st.base_dir.join("hub").join("index.html");
    match fs::read_to_string(html_path) {
        Ok(content) => Html(content).into_response(),
        Err(_) => (StatusCode::NOT_FOUND, "index.html not found").into_response(),
    }
}

async fn serve_lab(State(st): State<AppState>) -> impl IntoResponse {
    let html_path = st.base_dir.join("hub").join("lab.html");
    match fs::read_to_string(html_path) {
        Ok(content) => Html(content).into_response(),
        Err(_) => (StatusCode::NOT_FOUND, "lab.html not found").into_response(),
    }
}

async fn api_lab_data(State(st): State<AppState>) -> Json<Value> {
    let read_json = |rel: &str| -> Value {
        fs::read_to_string(st.base_dir.join(rel))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(Value::Null)
    };
    let count_lines = |rel: &str| -> usize {
        fs::read_to_string(st.base_dir.join(rel))
            .map(|s| s.lines().filter(|l| !l.trim().is_empty()).count())
            .unwrap_or(0)
    };
    let mems = load_memories(&st.base_dir);
    Json(json!({
        "entropy": read_json("benchmarks/entropy_probe_report.json"),
        "diagnosis": read_json("benchmarks/layer_diagnosis.json"),
        "evolution": read_json("benchmarks/evolution_log.json"),
        "workspace": read_json("benchmarks/workspace_notes.json"),
        "counts": {
            "golden": count_lines("data/golden_dataset.jsonl"),
            "wrong": count_lines("data/wrong_dataset.jsonl"),
            "memory": mems.len()
        }
    }))
}

async fn api_lab_run(State(st): State<AppState>, Json(req): Json<LabRunReq>) -> Json<Value> {
    let prompt = req.prompt.trim().to_string();
    if prompt.is_empty() {
        return Json(json!({"ok": false, "error": "Thiếu nội dung prompt thí nghiệm"}));
    }
    let script = st.base_dir.join("benchmarks").join("entropy_probe.py");
    let out = tokio::process::Command::new("python")
        .arg(&script)
        .arg("--prompt")
        .arg("custom_probe")
        .arg(&prompt)
        .current_dir(&st.base_dir)
        .output()
        .await;

    match out {
        Ok(res) if res.status.success() => {
            let report = fs::read_to_string(st.base_dir.join("benchmarks").join("entropy_probe_report.json"))
                .ok()
                .and_then(|s| serde_json::from_str::<Value>(&s).ok())
                .unwrap_or(Value::Null);
            Json(json!({"ok": true, "entropy": report}))
        }
        Ok(res) => Json(json!({
            "ok": false,
            "error": String::from_utf8_lossy(&res.stderr).to_string()
        })),
        Err(e) => Json(json!({"ok": false, "error": e.to_string()})),
    }
}

async fn api_status(State(st): State<AppState>) -> Json<Value> {
    let llama_ok = st
        .http
        .get(format!("{}/health", st.llama_url))
        .send()
        .await
        .map(|r| r.status().is_success())
        .unwrap_or(false);

    Json(json!({
        "ready": llama_ok,
        "backend": "Rust (Axum) + llama.cpp CUDA 12.4 (GGUF Q8_0)",
        "models": [
            {"id": "chimera-auto", "name": "Chimera-0.5B Auto (Rust + CUDA)"},
            {"id": "chimera-gold-0.5b", "name": "Chimera-Gold-0.5B (GGUF Q8_0)"},
            {"id": "qwen2.5-0.5b", "name": "Qwen2.5-0.5B-Instruct"},
            {"id": "qwen2.5-coder-0.5b", "name": "Qwen2.5-Coder-0.5B"}
        ]
    }))
}

async fn api_stop(State(st): State<AppState>, Json(req): Json<StopReq>) -> Json<Value> {
    let flags = st.stop_flags.lock().unwrap();
    if let Some(id) = req.request_id {
        if let Some(f) = flags.get(&id) {
            f.store(true, Ordering::Relaxed);
        }
    } else {
        for f in flags.values() {
            f.store(true, Ordering::Relaxed);
        }
    }
    Json(json!({"stopped": true}))
}

async fn api_save_golden(State(st): State<AppState>, Json(req): Json<GoldenReq>) -> Json<Value> {
    let path = st.base_dir.join("data").join("golden_dataset.jsonl");
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let entry = json!({
        "prompt": req.prompt.trim(),
        "response": req.response.trim(),
        "category": req.category.unwrap_or_else(|| "general".into()),
        "verified_by": "human_verified"
    });
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&path) {
        let _ = writeln!(f, "{}", entry);
    }
    let count = fs::read_to_string(&path)
        .map(|s| s.lines().filter(|l| !l.trim().is_empty()).count())
        .unwrap_or(0);
    Json(json!({"ok": true, "result": {"saved": true, "total_golden_samples": count}}))
}

async fn api_save_wrong(State(st): State<AppState>, Json(req): Json<WrongReq>) -> Json<Value> {
    let path = st.base_dir.join("data").join("wrong_dataset.jsonl");
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let entry = json!({
        "prompt": req.prompt.trim(),
        "wrong_response": req.wrong_response.trim(),
        "reason": req.reason.unwrap_or_else(|| "user_flagged_error".into())
    });
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&path) {
        let _ = writeln!(f, "{}", entry);
    }
    let count = fs::read_to_string(&path)
        .map(|s| s.lines().filter(|l| !l.trim().is_empty()).count())
        .unwrap_or(0);
    Json(json!({"ok": true, "total_wrong_samples": count}))
}

async fn api_get_memories(State(st): State<AppState>) -> Json<Value> {
    let mems = load_memories(&st.base_dir);
    Json(json!({"memories": mems}))
}

async fn api_clear_memories(State(st): State<AppState>) -> Json<Value> {
    save_memories(&st.base_dir, &[]);
    Json(json!({"ok": true, "memories": []}))
}

async fn api_chat_stream(
    State(st): State<AppState>,
    Json(req): Json<HubChatReq>,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
    let req_id = req.request_id.unwrap_or_else(|| Uuid::new_v4().to_string());
    let stop_flag = Arc::new(AtomicBool::new(false));
    {
        let mut map = st.stop_flags.lock().unwrap();
        map.insert(req_id.clone(), stop_flag.clone());
    }

    let latest_user = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.clone())
        .unwrap_or_default();

    let t_route = Instant::now();
    let intent = route_intent_with_context(&req.messages, &latest_user);
    let route_ms = (t_route.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;

    let strict_mode = req.strict_mode.unwrap_or(true);
    let tools_enabled = req.tools_enabled.unwrap_or(true);
    let json_mode = req.json_mode.unwrap_or(false);
    let model_id = req.model.clone().unwrap_or_else(|| "chimera-auto".into());

    let stream = async_stream::stream! {
        // 1. Check Verified Knowledge Vault in <0.5ms
        if strict_mode && !json_mode && intent != "tool_time" && intent != "tool_calc" {
            if let Some((ans, cat)) = lookup_vault(&st.base_dir, &latest_user) {
                let ms = (t_route.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
                yield Ok(Event::default().data(json!({
                    "type": "meta", "request_id": req_id, "expert": "verified_vault",
                    "intent": cat, "route_ms": ms
                }).to_string()));
                yield Ok(Event::default().data(json!({
                    "type": "tool", "ok": true, "tool": "verified_knowledge_vault",
                    "args": {"match": "exact_100%"}, "result": {"verified": true}, "ms": ms
                }).to_string()));
                yield Ok(Event::default().data(json!({
                    "type": "delta", "request_id": req_id, "content": ans, "ttft_ms": ms
                }).to_string()));
                yield Ok(Event::default().data(json!({
                    "type": "done", "request_id": req_id, "expert": "verified_vault",
                    "intent": cat, "route_ms": ms, "ttft_ms": ms, "gen_ms": ms,
                    "tokens": ans.split_whitespace().count(), "tok_per_sec": 999.0
                }).to_string()));
                st.stop_flags.lock().unwrap().remove(&req_id);
                return;
            }
        }

        // 2. Native Rust Ultra-Fast Tool Execution (<0.5ms)
        let mut tool_context: Option<String> = None;
        if let Some(saved_fact) = maybe_remember_user_fact(&st.base_dir, &latest_user) {
            yield Ok(Event::default().data(json!({
                "type": "tool", "ok": true, "tool": "long_term_memory",
                "args": {"action": "remember"}, "result": {"saved": saved_fact}, "ms": 0.2
            }).to_string()));
        }
        if tools_enabled && !json_mode {
            if intent == "tool_time" {
                let t0 = Instant::now();
                let now_dt = Local::now();
                let now = now_dt.format("%H:%M:%S ngày %d/%m/%Y").to_string();
                let tms = (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
                yield Ok(Event::default().data(json!({
                    "type": "tool", "ok": true, "tool": "get_current_time",
                    "args": {}, "result": {"datetime": now}, "ms": tms
                }).to_string()));
                tool_context = Some(format!("[Thời gian hệ thống chính xác: {}]. Hãy nêu rõ đầy đủ giờ, phút và ngày tháng năm.", now));
            } else if intent == "tool_calc" {
                if let Some(expr) = extract_math_expr(&latest_user) {
                    let t0 = Instant::now();
                    if let Ok(val) = eval_math(&expr) {
                        let tms = (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
                        yield Ok(Event::default().data(json!({
                            "type": "tool", "ok": true, "tool": "calculate",
                            "args": {"expression": expr}, "result": {"value": val}, "ms": tms
                        }).to_string()));
                        tool_context = Some(format!("[Kết quả chính xác từ công cụ calculate: {} = {}]. Trả lời ngắn gọn.", expr, val));
                    }
                }
            }
        }

        yield Ok(Event::default().data(json!({
            "type": "meta", "request_id": req_id, "expert": "rust+cuda-gguf",
            "intent": intent, "route_ms": route_ms
        }).to_string()));

        // 3. Dynamic System Prompt + Temperature + Max-Tokens per Cognitive Mode (Always Active)
        let (sys_default, mode_temp, mode_max_tok): (&str, f64, u32) = match intent {
            "tool_json" => (
                "Bạn là bộ xử lý dữ liệu tốc độ cao. Chỉ trả về duy nhất JSON hợp lệ đúng yêu cầu, không giải thích.",
                0.05,
                256,
            ),
            "code" => (
                "Bạn là kỹ sư lập trình Chimera. Viết code sạch, tối ưu, đúng ngữ cảnh và giải thích cực kỳ ngắn gọn.",
                0.05,
                512,
            ),
            "work" => (
                "Bạn là trợ lý công việc chuyên nghiệp. Trình bày bằng tiếng Việt rõ ràng, có cấu trúc gạch đầu dòng mạch lạc, đi thẳng vào giải pháp.",
                0.15,
                512,
            ),
            "math_logic" => (
                "Bạn là chuyên gia giải toán logic. Bắt buộc tính từng bước phép tính rõ ràng (ví dụ: Bước 1..., Bước 2...) trước khi chốt đáp án cuối cùng bằng tiếng Việt.",
                0.05,
                256,
            ),
            "confide" => (
                "Bạn là người bạn lắng nghe ấm áp và đồng cảm. KHÔNG tự nhận mình đi làm hay 'tôi cũng mệt'. Hãy hỏi han, động viên người dùng một cách tự nhiên bằng tiếng Việt, KHÔNG liệt kê gạch đầu dòng.",
                0.55,
                220,
            ),
            "reflex" => (
                "Bạn là trợ lý phản xạ siêu tốc. Trả lời cực kỳ ngắn gọn chỉ trong 1 câu đúng trọng tâm.",
                0.15,
                72,
            ),
            _ => (
                "Bạn là Chimera, trợ lý AI siêu tốc chạy cục bộ trên Rust + CUDA. Bạn có thể: (1) viết & sửa code, (2) tính toán & xem giờ chính xác bằng công cụ, (3) lập kế hoạch/checklist công việc, (4) trò chuyện & lắng nghe tâm sự. Trả lời tự nhiên, thân thiện và ngắn gọn.",
                0.35,
                200,
            ),
        };
        let sys_default = if json_mode {
            "Bạn là bộ xử lý dữ liệu tốc độ cao. Chỉ trả về duy nhất JSON hợp lệ đúng yêu cầu, không giải thích."
        } else {
            sys_default
        };
        let sys_final = req
            .system_prompt
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(sys_default);

        // Inject persistent long-term user memories (if any) + topic anchor on multi-turn chats
        let mems = load_memories(&st.base_dir);
        let mem_block = if !mems.is_empty() {
            format!("\n\n[Trí nhớ dài hạn về người dùng]:\n- {}", mems.join("\n- "))
        } else {
            String::new()
        };

        let topic_anchor = if req.messages.len() > 1 {
            req.messages
                .iter()
                .find(|m| m.role == "user")
                .map(|m| {
                    let snippet: String = m.content.chars().take(160).collect();
                    format!(
                        "{}{}\n\n[Ngữ cảnh chính]: Chủ đề ban đầu: \"{}\". Chế độ hiện tại: [{}]. Hãy bám sát mạch hội thoại. /no_think",
                        sys_final, mem_block, snippet, intent
                    )
                })
                .unwrap_or_else(|| format!("{}{} /no_think", sys_final, mem_block))
        } else {
            format!("{}{} /no_think", sys_final, mem_block)
        };

        let mut payload_msgs = vec![json!({"role": "system", "content": topic_anchor})];
        let msg_count = req.messages.len();
        let start_idx = msg_count.saturating_sub(10);
        for (i, m) in req.messages.iter().enumerate().skip(start_idx) {
            if m.role == "user" || m.role == "assistant" {
                let mut c = m.content.clone();
                if i + 1 == msg_count && m.role == "user" {
                    if let Some(ref tc) = tool_context {
                        c = format!("{}\n\n{}", c, tc);
                    }
                }
                payload_msgs.push(json!({"role": m.role, "content": c}));
            }
        }

        // Use mode-tuned temperature/max_tokens unless user explicitly customized them away from Hub defaults
        let eff_temp = req.temperature.filter(|&t| (t - 0.1).abs() > 0.02).unwrap_or(mode_temp);
        let eff_max_tok = req.max_tokens.filter(|&m| m != 384 && m != 512).unwrap_or(mode_max_tok);

        let body = json!({
            "model": model_id,
            "messages": payload_msgs,
            "temperature": eff_temp,
            "top_p": req.top_p.unwrap_or(0.9),
            "max_tokens": eff_max_tok,
            "stream": true
        });

        let t_gen = Instant::now();
        let mut ttft_ms: Option<f64> = None;
        let mut first_tok_instant: Option<Instant> = None;
        let mut token_count: usize = 0;
        let mut sent_visible_char = false;

        match st.http.post(format!("{}/v1/chat/completions", st.llama_url)).json(&body).send().await {
            Ok(resp) => {
                let mut byte_stream = resp.bytes_stream();
                let mut buf = String::new();
                while let Some(item) = byte_stream.next().await {
                    if stop_flag.load(Ordering::Relaxed) {
                        break;
                    }
                    if let Ok(chunk) = item {
                        buf.push_str(&String::from_utf8_lossy(&chunk));
                        while let Some(pos) = buf.find('\n') {
                            let line = buf[..pos].trim().to_string();
                            buf = buf[pos + 1..].to_string();
                            if !line.starts_with("data:") {
                                continue;
                            }
                            let data_str = line[5..].trim();
                            if data_str == "[DONE]" {
                                break;
                            }
                            if let Ok(v) = serde_json::from_str::<Value>(data_str) {
                                if let Some(raw_delta) = v["choices"][0]["delta"]["content"].as_str() {
                                    // Strip stray <think> / </think> tags & leading blank newlines before first visible text
                                    let mut clean = raw_delta.replace("<think>", "").replace("</think>", "");
                                    if !sent_visible_char {
                                        clean = clean.trim_start_matches(['\n', '\r', ' ']).to_string();
                                    }
                                    if !clean.is_empty() {
                                        sent_visible_char = true;
                                        if ttft_ms.is_none() {
                                            ttft_ms = Some((t_gen.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0);
                                            first_tok_instant = Some(Instant::now());
                                        }
                                        token_count += 1;
                                        yield Ok(Event::default().data(json!({
                                            "type": "delta",
                                            "request_id": req_id,
                                            "content": clean,
                                            "ttft_ms": ttft_ms.unwrap_or(0.0)
                                        }).to_string()));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Err(e) => {
                yield Ok(Event::default().data(json!({
                    "type": "delta",
                    "request_id": req_id,
                    "content": format!("\n\n[Lỗi kết nối llama-server CUDA: {}]", e),
                    "ttft_ms": 0.0
                }).to_string()));
            }
        }

        let gen_s = t_gen.elapsed().as_secs_f64().max(1e-6);
        let decode_s = first_tok_instant
            .map(|inst| inst.elapsed().as_secs_f64())
            .unwrap_or(gen_s)
            .max(0.005);
        // True decode tokens/sec (excluding initial prompt prefill TTFT)
        let tps = if token_count > 1 {
            (((token_count - 1) as f64 / decode_s) * 10.0).round() / 10.0
        } else {
            ((token_count as f64 / gen_s) * 10.0).round() / 10.0
        };
        let gen_ms = (gen_s * 1000.0 * 10.0).round() / 10.0;

        yield Ok(Event::default().data(json!({
            "type": "done",
            "request_id": req_id,
            "expert": "rust+cuda-gguf",
            "intent": intent,
            "route_ms": route_ms,
            "ttft_ms": ttft_ms.unwrap_or(gen_ms),
            "gen_ms": gen_ms,
            "tokens": token_count,
            "tok_per_sec": tps
        }).to_string()));

        st.stop_flags.lock().unwrap().remove(&req_id);
    };

    Sse::new(stream).keep_alive(KeepAlive::default())
}

async fn openai_models() -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [
            {"id": "chimera-auto", "object": "model", "owned_by": "chimera-rust"},
            {"id": "chimera-gold-0.5b", "object": "model", "owned_by": "chimera-rust"}
        ]
    }))
}

async fn openai_completions(State(st): State<AppState>, Json(req): Json<OpenAIChatReq>) -> impl IntoResponse {
    let body = json!({
        "model": req.model.unwrap_or_else(|| "chimera-gold-0.5b".into()),
        "messages": req.messages.iter().map(|m| json!({"role": m.role, "content": m.content})).collect::<Vec<_>>(),
        "temperature": req.temperature.unwrap_or(0.1),
        "top_p": req.top_p.unwrap_or(0.9),
        "max_tokens": req.max_tokens.unwrap_or(512),
        "stream": false
    });
    match st.http.post(format!("{}/v1/chat/completions", st.llama_url)).json(&body).send().await {
        Ok(r) => match r.json::<Value>().await {
            Ok(v) => Json(v).into_response(),
            Err(e) => (StatusCode::BAD_GATEWAY, e.to_string()).into_response(),
        },
        Err(e) => (StatusCode::BAD_GATEWAY, e.to_string()).into_response(),
    }
}

#[tokio::main]
async fn main() {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));

    // Find project root containing hub/index.html
    let mut base_dir = std::env::current_dir().unwrap_or(exe_dir.clone());
    if !base_dir.join("hub").join("index.html").exists() {
        if let Some(p) = exe_dir.parent().and_then(|x| x.parent()).and_then(|x| x.parent()) {
            if p.join("hub").join("index.html").exists() {
                base_dir = p.to_path_buf();
            }
        }
    }

    let state = AppState {
        base_dir,
        http: Client::new(),
        llama_url: "http://127.0.0.1:8001".into(),
        stop_flags: Arc::new(Mutex::new(HashMap::new())),
    };

    let app = Router::new()
        .route("/", get(serve_index))
        .route("/lab", get(serve_lab))
        .route("/api/lab/data", get(api_lab_data))
        .route("/api/lab/run", post(api_lab_run))
        .route("/api/status", get(api_status))
        .route("/api/chat/stream", post(api_chat_stream))
        .route("/api/chat/stop", post(api_stop))
        .route("/api/golden", post(api_save_golden))
        .route("/api/wrong", post(api_save_wrong))
        .route("/api/memory", get(api_get_memories).delete(api_clear_memories))
        .route("/v1/models", get(openai_models))
        .route("/v1/chat/completions", post(openai_completions))
        .layer(CorsLayer::permissive())
        .with_state(state);

    let addr = "127.0.0.1:8000";
    println!("============================================================");
    println!("  CHIMERA RUST HUB (Axum + Tokio) -> http://{}", addr);
    println!("  CUDA GGUF Backend               -> http://127.0.0.1:8001");
    println!("============================================================");
    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}
