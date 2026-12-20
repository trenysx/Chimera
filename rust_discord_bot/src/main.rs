use reqwest::Client as HttpClient;
use serde_json::{json, Value};
use serenity::{
    async_trait,
    builder::{
        CreateCommand, CreateCommandOption, CreateEmbed, CreateInteractionResponse,
        CreateInteractionResponseMessage, EditInteractionResponse,
    },
    model::{
        application::{CommandOptionType, Interaction},
        channel::Message,
        gateway::{GatewayIntents, Ready},
        id::GuildId,
    },
    prelude::*,
};
use std::{
    collections::HashMap,
    env, fs,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

struct BotState {
    http: HttpClient,
    chimera_url: String,
    db_path: PathBuf,
    db_lock: Mutex<()>,
    history: Mutex<HashMap<u64, Vec<Value>>>,
    bank_id: String,
    account_no: String,
    account_name: String,
}

fn load_db(st: &BotState) -> Value {
    let _g = st.db_lock.lock().unwrap();
    fs::read_to_string(&st.db_path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| json!({"stock": {}, "users": {}}))
}

fn save_db(st: &BotState, db: &Value) {
    let _g = st.db_lock.lock().unwrap();
    if let Ok(pretty) = serde_json::to_string_pretty(db) {
        let _ = fs::write(&st.db_path, pretty);
    }
}

fn find_matching_products(db: &Value, query: &str) -> Vec<(String, String, u64, usize)> {
    let q = query.to_lowercase();
    let mut hits = Vec::new();
    if let Some(stock) = db.get("stock").and_then(|s| s.as_object()) {
        for (code, item) in stock {
            let name = item.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let cat = item.get("category").and_then(|v| v.as_str()).unwrap_or("");
            let price = item.get("price").and_then(|v| v.as_u64()).unwrap_or(0);
            let qty = item.get("items").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0);
            let hay = format!("{} {} {}", code, name, cat).to_lowercase();
            let matched = q
                .split_whitespace()
                .filter(|w| w.len() >= 2)
                .any(|w| hay.contains(w));
            if matched {
                hits.push((code.clone(), name.to_string(), price, qty));
            }
        }
    }
    hits.truncate(5);
    hits
}

async fn ask_chimera(st: &BotState, channel_id: u64, user_text: &str) -> (String, String) {
    let db = load_db(st);
    let products = find_matching_products(&db, user_text);
    let mut prompt_with_shop = user_text.to_string();
    if !products.is_empty() {
        let list: Vec<String> = products
            .iter()
            .map(|(c, n, p, q)| format!("- [{}] {}: {} VND (còn {} sp)", c, n, p, q))
            .collect();
        prompt_with_shop = format!(
            "{}\n\n[Thông tin kho Treny Shop liên quan]:\n{}\nHãy trả lời ngắn gọn, thân thiện dựa trên thông tin trên nếu khách hỏi mua.",
            user_text,
            list.join("\n")
        );
    }

    let mut msgs = {
        let mut hist = st.history.lock().unwrap();
        let entry = hist.entry(channel_id).or_default();
        entry.push(json!({"role": "user", "content": prompt_with_shop}));
        if entry.len() > 8 {
            let drain_n = entry.len() - 8;
            entry.drain(0..drain_n);
        }
        entry.clone()
    };

    // Call Chimera Rust Hub /api/chat/stream and collect SSE output
    let body = json!({
        "model": "chimera-auto",
        "messages": msgs,
        "tools_enabled": true,
        "strict_mode": true
    });

    let t0 = Instant::now();
    let resp = st
        .http
        .post(format!("{}/api/chat/stream", st.chimera_url))
        .timeout(std::time::Duration::from_secs(20))
        .json(&body)
        .send()
        .await;

    let mut reply = String::new();
    let mut meta_str = String::new();

    match resp {
        Ok(mut r) => {
            let mut buf = String::new();
            let mut is_done = false;
            while !is_done {
                match r.chunk().await {
                    Ok(Some(chunk)) => {
                        buf.push_str(&String::from_utf8_lossy(&chunk));
                        while let Some(pos) = buf.find('\n') {
                            let l = buf[..pos].trim().to_string();
                            buf = buf[pos + 1..].to_string();
                            if !l.starts_with("data:") {
                                continue;
                            }
                            if let Ok(ev) = serde_json::from_str::<Value>(l[5..].trim()) {
                                match ev.get("type").and_then(|t| t.as_str()) {
                                    Some("delta") => {
                                        if let Some(c) = ev.get("content").and_then(|x| x.as_str()) {
                                            reply.push_str(c);
                                        }
                                    }
                                    Some("done") => {
                                        let mode = ev.get("intent").and_then(|x| x.as_str()).unwrap_or("auto");
                                        let ttft = ev.get("ttft_ms").and_then(|x| x.as_f64()).unwrap_or(0.0);
                                        let tps = ev.get("tok_per_sec").and_then(|x| x.as_f64()).unwrap_or(0.0);
                                        meta_str = format!("mode: {} · ttft {:.0}ms · {:.1} tok/s", mode, ttft, tps);
                                        is_done = true;
                                        break;
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    _ => break,
                }
            }
        }
        Err(e) => {
            reply = format!("⚠️ Không kết nối được Chimera Hub ({}): {}", st.chimera_url, e);
        }
    }

    let clean = reply.trim().to_string();
    if clean.is_empty() {
        return ("(Chimera chưa phản hồi, hãy thử lại)".into(), meta_str);
    }

    // Store assistant reply in channel history (capped)
    {
        let mut hist = st.history.lock().unwrap();
        if let Some(entry) = hist.get_mut(&channel_id) {
            // Replace last user message with clean user_text to keep history light
            if let Some(last) = entry.last_mut() {
                *last = json!({"role": "user", "content": user_text});
            }
            entry.push(json!({"role": "assistant", "content": clean}));
        }
    }

    if meta_str.is_empty() {
        meta_str = format!("{:.0}ms", t0.elapsed().as_secs_f64() * 1000.0);
    }
    let _ = &mut msgs;
    (clean, meta_str)
}

struct Handler {
    state: Arc<BotState>,
}

#[async_trait]
impl EventHandler for Handler {
    async fn message(&self, ctx: Context, msg: Message) {
        if msg.author.bot {
            return;
        }
        let bot_id = ctx.cache.current_user().id;
        let is_dm = msg.guild_id.is_none();
        let mentioned = msg.mentions_user_id(bot_id);
        let low = msg.content.to_lowercase();

        // Prefix quick commands from old Treny Bot
        if low == "owo" || low == "!hunt" {
            let pets = [
                ("🐭 Chuột Đồng", 20),
                ("🦊 Cáo Tuyết", 60),
                ("🐼 Gấu Trúc", 120),
                ("🦅 Đại Bàng Lửa", 250),
                ("🐉 Hắc Long Treny (Mythic)", 800),
            ];
            let idx = (rand::random::<usize>()) % pets.len();
            let (pet, reward) = pets[idx];
            let mut db = load_db(&self.state);
            let uid = msg.author.id.to_string();
            let coins = db["users"][&uid]["coins"].as_u64().unwrap_or(0) + reward;
            db["users"][&uid]["coins"] = json!(coins);
            save_db(&self.state, &db);
            let _ = msg
                .reply(&ctx.http, format!("🐾 Bạn săn được **{}**! (+`{}` Xu | Số dư: `{}` Xu)", pet, reward, coins))
                .await;
            return;
        }

        // Check channel name if in guild
        let mut in_ai_channel = false;
        if let Some(ch) = msg.channel(&ctx).await.ok().and_then(|c| c.guild()) {
            let cname = ch.name.to_lowercase();
            in_ai_channel = cname.contains("hỏi-đáp")
                || cname.contains("hoi-dap")
                || cname.contains("tư-vấn")
                || cname.contains("tu-van")
                || cname.contains("ticket-")
                || cname.contains("ai-chat");
        }

        if !(is_dm || mentioned || in_ai_channel) {
            return;
        }

        let clean_prompt = msg
            .content
            .replace(&format!("<@{}>", bot_id), "")
            .replace(&format!("<@!{}>", bot_id), "")
            .trim()
            .to_string();

        if clean_prompt.is_empty() {
            return;
        }

        let _ = msg.channel_id.broadcast_typing(&ctx.http).await;
        let (reply, meta) = ask_chimera(&self.state, msg.channel_id.get(), &clean_prompt).await;
        let final_msg = if reply.len() > 1850 {
            format!("{}...\n-# ⚡ {}", &reply[..1800], meta)
        } else {
            format!("{}\n-# ⚡ {}", reply, meta)
        };
        let _ = msg.reply(&ctx.http, final_msg).await;
    }

    async fn interaction_create(&self, ctx: Context, interaction: Interaction) {
        if let Interaction::Command(cmd) = interaction {
            let name = cmd.data.name.as_str();
            let uid = cmd.user.id.to_string();

            match name {
                "ping" => {
                    let t0 = Instant::now();
                    let hub_ok = self
                        .state
                        .http
                        .get(format!("{}/api/status", self.state.chimera_url))
                        .send()
                        .await
                        .map(|r| r.status().is_success())
                        .unwrap_or(false);
                    let ms = t0.elapsed().as_secs_f64() * 1000.0;
                    let text = format!(
                        "🦀 **Chimera Rust Bot** Online!\n• Chimera Hub: {} (`{:.1} ms`)",
                        if hub_ok { "🟢 Sẵn sàng" } else { "🔴 Chưa bật" },
                        ms
                    );
                    let _ = cmd
                        .create_response(
                            &ctx.http,
                            CreateInteractionResponse::Message(CreateInteractionResponseMessage::new().content(text)),
                        )
                        .await;
                }
                "ai" => {
                    let prompt = cmd
                        .data
                        .options
                        .first()
                        .and_then(|o| o.value.as_str())
                        .unwrap_or("Xin chào")
                        .to_string();
                    let _ = cmd.defer(&ctx.http).await;
                    let (reply, meta) = ask_chimera(&self.state, cmd.channel_id.get(), &prompt).await;
                    let body = format!("> **{}**\n{}\n-# ⚡ {}", prompt, reply, meta);
                    let _ = cmd
                        .edit_response(&ctx.http, EditInteractionResponse::new().content(body))
                        .await;
                }
                "kho-hang" => {
                    let kw = cmd
                        .data
                        .options
                        .first()
                        .and_then(|o| o.value.as_str())
                        .unwrap_or("")
                        .to_lowercase();
                    let db = load_db(&self.state);
                    let mut lines = Vec::new();
                    if let Some(stock) = db.get("stock").and_then(|s| s.as_object()) {
                        for (code, item) in stock {
                            let pname = item.get("name").and_then(|v| v.as_str()).unwrap_or("");
                            let price = item.get("price").and_then(|v| v.as_u64()).unwrap_or(0);
                            let qty = item.get("items").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0);
                            if kw.is_empty() || code.to_lowercase().contains(&kw) || pname.to_lowercase().contains(&kw) {
                                lines.push(format!("• `{}` — **{}**: `{}` VND (còn `{}`)", code, pname, price, qty));
                            }
                        }
                    }
                    lines.truncate(15);
                    let desc = if lines.is_empty() {
                        "Không tìm thấy sản phẩm phù hợp.".to_string()
                    } else {
                        lines.join("\n")
                    };
                    let embed = CreateEmbed::new()
                        .title("🛒 Kho Hàng Treny Shop (Rust Engine)")
                        .description(desc)
                        .color(0x10B981);
                    let _ = cmd
                        .create_response(
                            &ctx.http,
                            CreateInteractionResponse::Message(CreateInteractionResponseMessage::new().embed(embed)),
                        )
                        .await;
                }
                "vi-tien" => {
                    let db = load_db(&self.state);
                    let coins = db["users"][&uid]["coins"].as_u64().unwrap_or(0);
                    let xp = db["users"][&uid]["xp"].as_u64().unwrap_or(0);
                    let lvl = (xp / 100) + 1;
                    let text = format!("💰 Ví của <@{}>: **`{}` Xu** | Cấp **`{}`** (`{}` XP)", uid, coins, lvl, xp);
                    let _ = cmd
                        .create_response(
                            &ctx.http,
                            CreateInteractionResponse::Message(CreateInteractionResponseMessage::new().content(text)),
                        )
                        .await;
                }
                "diem-danh" => {
                    let mut db = load_db(&self.state);
                    let now_day = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() / 86400;
                    let last_day = db["users"][&uid]["lastDailyDay"].as_u64().unwrap_or(0);
                    let text = if last_day == now_day {
                        "⏳ Hôm nay bạn đã điểm danh rồi! Quay lại vào ngày mai nhé.".to_string()
                    } else {
                        let coins = db["users"][&uid]["coins"].as_u64().unwrap_or(0) + 500;
                        db["users"][&uid]["coins"] = json!(coins);
                        db["users"][&uid]["lastDailyDay"] = json!(now_day);
                        save_db(&self.state, &db);
                        format!("🎁 Điểm danh thành công! +`500` Xu (Số dư: **`{}` Xu**)", coins)
                    };
                    let _ = cmd
                        .create_response(
                            &ctx.http,
                            CreateInteractionResponse::Message(CreateInteractionResponseMessage::new().content(text)),
                        )
                        .await;
                }
                "minigame" => {
                    let pick = cmd
                        .data
                        .options
                        .first()
                        .and_then(|o| o.value.as_str())
                        .unwrap_or("tai")
                        .to_lowercase();
                    let d1 = (rand::random::<u8>() % 6) + 1;
                    let d2 = (rand::random::<u8>() % 6) + 1;
                    let d3 = (rand::random::<u8>() % 6) + 1;
                    let sum = d1 + d2 + d3;
                    let res_str = if sum >= 11 { "tai" } else { "xiu" };
                    let win = (pick == "tai" && res_str == "tai") || (pick == "xiu" && res_str == "xiu");
                    let mut db = load_db(&self.state);
                    let cur = db["users"][&uid]["coins"].as_i64().unwrap_or(500);
                    let next = if win { cur + 100 } else { (cur - 100).max(0) };
                    db["users"][&uid]["coins"] = json!(next);
                    save_db(&self.state, &db);
                    let text = format!(
                        "🎲 Xúc xắc: `[{} + {} + {} = {}]` (**{}**) — {} (`100` Xu | Số dư: `{}` Xu)",
                        d1,
                        d2,
                        d3,
                        sum,
                        if res_str == "tai" { "TÀI" } else { "XỈU" },
                        if win { "🎉 THẮNG!" } else { "💸 THUA!" },
                        next
                    );
                    let _ = cmd
                        .create_response(
                            &ctx.http,
                            CreateInteractionResponse::Message(CreateInteractionResponseMessage::new().content(text)),
                        )
                        .await;
                }
                "qr" => {
                    let amount = cmd.data.options.first().and_then(|o| o.value.as_i64()).unwrap_or(0).max(0) as u64;
                    let note = cmd
                        .data
                        .options
                        .get(1)
                        .and_then(|o| o.value.as_str())
                        .unwrap_or("TRENY SHOP");
                    let encoded_note = note.replace(' ', "%20");
                    let url = format!(
                        "https://img.vietqr.io/image/{}-{}-compact2.png?amount={}&addInfo={}",
                        self.state.bank_id, self.state.account_no, amount, encoded_note
                    );
                    let embed = CreateEmbed::new()
                        .title("💳 Mã Thanh Toán VietQR — Treny Shop")
                        .description(format!(
                            "• Ngân hàng: **{}**\n• STK: `{}` ({})\n• Số tiền: **`{}` VND**\n• Nội dung: `{}`",
                            self.state.bank_id, self.state.account_no, self.state.account_name, amount, note
                        ))
                        .image(url)
                        .color(0x3B82F6);
                    let _ = cmd
                        .create_response(
                            &ctx.http,
                            CreateInteractionResponse::Message(CreateInteractionResponseMessage::new().embed(embed)),
                        )
                        .await;
                }
                _ => {
                    let help_txt = "**🦀 Chimera + Treny Shop Rust Bot**\n• `/ai <câu hỏi>` hoặc `@tag` bot để chat với Chimera CUDA (`150+ tok/s`)\n• `/kho-hang`, `/vi-tien`, `/diem-danh`, `/minigame`, `/qr`, `owo` / `!hunt`, `/ping`";
                    let _ = cmd
                        .create_response(
                            &ctx.http,
                            CreateInteractionResponse::Message(CreateInteractionResponseMessage::new().content(help_txt)),
                        )
                        .await;
                }
            }
        }
    }

    async fn ready(&self, ctx: Context, ready: Ready) {
        println!("[Discord Rust Bot] Logged in as {} (ID: {})", ready.user.name, ready.user.id);
        let cmds = vec![
            CreateCommand::new("ping").description("Kiểm tra độ trễ Bot & Chimera Hub"),
            CreateCommand::new("help").description("Danh sách lệnh Chimera Rust Bot"),
            CreateCommand::new("ai")
                .description("Hỏi Chimera AI cục bộ (Rust + CUDA)")
                .add_option(CreateCommandOption::new(CommandOptionType::String, "cau_hoi", "Nội dung cần hỏi").required(true)),
            CreateCommand::new("kho-hang")
                .description("Xem kho sản phẩm Treny Shop")
                .add_option(CreateCommandOption::new(CommandOptionType::String, "tu_khoa", "Tìm theo tên/mã")),
            CreateCommand::new("vi-tien").description("Xem số dư Xu và cấp độ XP"),
            CreateCommand::new("diem-danh").description("Điểm danh nhận 500 Xu mỗi ngày"),
            CreateCommand::new("minigame")
                .description("Chơi Tài Xỉu 3 xúc xắc (+/- 100 Xu)")
                .add_option(CreateCommandOption::new(CommandOptionType::String, "chon", "tai hoặc xiu").required(true)),
            CreateCommand::new("qr")
                .description("Tạo mã chuyển khoản VietQR")
                .add_option(CreateCommandOption::new(CommandOptionType::Integer, "so_tien", "Số tiền VND").required(true))
                .add_option(CreateCommandOption::new(CommandOptionType::String, "noi_dung", "Nội dung chuyển khoản")),
        ];

        if let Ok(gid_str) = env::var("GUILD_ID") {
            if let Ok(gid) = gid_str.trim().parse::<u64>() {
                let _ = GuildId::new(gid).set_commands(&ctx.http, cmds.clone()).await;
            }
        }
        let _ = serenity::model::application::Command::set_global_commands(&ctx.http, cmds).await;
        println!("[Discord Rust Bot] Slash commands registered & ready!");
    }
}

#[tokio::main]
async fn main() {
    let _ = dotenvy::dotenv();
    let token = env::var("DISCORD_TOKEN").expect("Missing DISCORD_TOKEN in .env");

    let exe_dir = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));
    let mut base_dir = env::current_dir().unwrap_or(exe_dir.clone());
    if !base_dir.join("data").join("database.json").exists() {
        if let Some(p) = exe_dir.parent().and_then(|x| x.parent()) {
            if p.join("data").join("database.json").exists() {
                base_dir = p.to_path_buf();
            }
        }
    }

    let state = Arc::new(BotState {
        http: HttpClient::new(),
        chimera_url: env::var("CHIMERA_URL").unwrap_or_else(|_| "http://127.0.0.1:8000".into()),
        db_path: base_dir.join("data").join("database.json"),
        db_lock: Mutex::new(()),
        history: Mutex::new(HashMap::new()),
        bank_id: env::var("BANK_ID").unwrap_or_else(|_| "MB".into()),
        account_no: env::var("ACCOUNT_NO").unwrap_or_else(|_| "0000000000".into()),
        account_name: env::var("ACCOUNT_NAME").unwrap_or_else(|_| "TRENY SHOP".into()),
    });

    let intents = GatewayIntents::GUILD_MESSAGES
        | GatewayIntents::DIRECT_MESSAGES
        | GatewayIntents::MESSAGE_CONTENT
        | GatewayIntents::GUILDS;

    let mut client = Client::builder(&token, intents)
        .event_handler(Handler { state })
        .await
        .expect("Error creating Discord client");

    if let Err(why) = client.start().await {
        eprintln!("[Discord Rust Bot] Error: {:?}", why);
    }
}
