#![windows_subsystem = "windows"]

use eframe::egui::{self, Color32, RichText, Rounding, Stroke, Vec2};
use std::{
    collections::HashMap,
    fs,
    os::windows::process::CommandExt,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
};

const CREATE_NO_WINDOW: u32 = 0x08000000;

// Color Palette sampled from the uploaded icon ("AI For bot DIS" - Ice Sky & Ocean Blue)
const BG_DEEP: Color32 = Color32::from_rgb(10, 18, 36);       // #0A1224 Deep Midnight Blue
const BG_CARD: Color32 = Color32::from_rgb(17, 29, 56);       // #111D38 Ocean Card
const BG_ELEVATED: Color32 = Color32::from_rgb(24, 41, 77);   // #18294D Frosted Blue
const ACCENT_SKY: Color32 = Color32::from_rgb(56, 189, 248);  // #38BDF8 Ice Sky Blue
const ACCENT_BLUE: Color32 = Color32::from_rgb(37, 99, 235);  // #2563EB Deep Iris Blue
const TEXT_ICE: Color32 = Color32::from_rgb(240, 249, 255);   // #F0F9FF Ice White
const TEXT_MUTED: Color32 = Color32::from_rgb(148, 179, 214); // #94B3D6 Soft Sky Gray
const GREEN_OK: Color32 = Color32::from_rgb(52, 211, 153);
const RED_ERR: Color32 = Color32::from_rgb(248, 113, 113);

#[derive(PartialEq)]
enum Tab {
    Dashboard,
    Setup,
}

struct LauncherApp {
    base_dir: PathBuf,
    tab: Tab,
    icon_tex: Option<egui::TextureHandle>,
    selected_model: usize,
    models: Vec<(&'static str, &'static str)>,

    llama_proc: Option<Child>,
    hub_proc: Option<Child>,
    bot_proc: Option<Child>,

    // Setup .env fields
    discord_token: String,
    guild_id: String,
    bank_id: String,
    account_no: String,
    account_name: String,
    show_token: bool,
    status_msg: String,
}

impl LauncherApp {
    fn new(cc: &eframe::CreationContext<'_>, base_dir: PathBuf) -> Self {
        // Load Windows Segoe UI font so Vietnamese diacritics render crisply (no □ boxes)
        if let Ok(font_bytes) = fs::read(r"C:\Windows\Fonts\segoeui.ttf") {
            let mut fonts = egui::FontDefinitions::default();
            fonts.font_data.insert(
                "segoeui".to_owned(),
                egui::FontData::from_owned(font_bytes),
            );
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .insert(0, "segoeui".to_owned());
            cc.egui_ctx.set_fonts(fonts);
        }

        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = BG_DEEP;
        visuals.window_fill = BG_CARD;
        visuals.widgets.noninteractive.bg_fill = BG_CARD;
        visuals.widgets.inactive.bg_fill = BG_ELEVATED;
        visuals.widgets.hovered.bg_fill = Color32::from_rgb(30, 54, 102);
        visuals.widgets.active.bg_fill = ACCENT_BLUE;
        visuals.selection.bg_fill = ACCENT_BLUE;
        cc.egui_ctx.set_visuals(visuals);

        let icon_tex = load_texture_from_png(&cc.egui_ctx, include_bytes!("../../assets/app_icon.png"));

        let mut app = Self {
            base_dir,
            tab: Tab::Dashboard,
            icon_tex,
            selected_model: 0,
            models: vec![
                ("Chimera-Gold-0.5B-Q8_0.gguf (Mặc định · 184 tok/s)", "models\\gguf\\Chimera-Gold-0.5B-Q8_0.gguf"),
                ("Qwen3-0.6B-Q8_0.gguf (Ngữ cảnh 40K · 170+ tok/s)", "models\\gguf\\Qwen3-0.6B-Q8_0.gguf"),
            ],
            llama_proc: None,
            hub_proc: None,
            bot_proc: None,
            discord_token: String::new(),
            guild_id: String::new(),
            bank_id: "MB".into(),
            account_no: String::new(),
            account_name: "TRENY SHOP".into(),
            show_token: false,
            status_msg: "Sẵn sàng khởi động hệ thống.".into(),
        };
        app.load_env();
        app
    }

    fn env_path(&self) -> PathBuf {
        self.base_dir.join("rust_discord_bot").join(".env")
    }

    fn load_env(&mut self) {
        if let Ok(raw) = fs::read_to_string(self.env_path()) {
            let mut map = HashMap::new();
            for line in raw.lines() {
                let l = line.trim();
                if l.is_empty() || l.starts_with('#') {
                    continue;
                }
                if let Some((k, v)) = l.split_once('=') {
                    map.insert(k.trim().to_string(), v.trim().to_string());
                }
            }
            if let Some(v) = map.get("DISCORD_TOKEN") { self.discord_token = v.clone(); }
            if let Some(v) = map.get("GUILD_ID") { self.guild_id = v.clone(); }
            if let Some(v) = map.get("BANK_ID") { self.bank_id = v.clone(); }
            if let Some(v) = map.get("ACCOUNT_NO") { self.account_no = v.clone(); }
            if let Some(v) = map.get("ACCOUNT_NAME") { self.account_name = v.clone(); }
        }
    }

    fn save_env(&mut self) {
        let mut lines = Vec::new();
        if let Ok(raw) = fs::read_to_string(self.env_path()) {
            for line in raw.lines() {
                let k = line.split_once('=').map(|(a, _)| a.trim()).unwrap_or("");
                if !matches!(k, "DISCORD_TOKEN" | "GUILD_ID" | "BANK_ID" | "ACCOUNT_NO" | "ACCOUNT_NAME") {
                    lines.push(line.to_string());
                }
            }
        }
        lines.push(format!("DISCORD_TOKEN={}", self.discord_token.trim()));
        lines.push(format!("GUILD_ID={}", self.guild_id.trim()));
        lines.push(format!("BANK_ID={}", self.bank_id.trim()));
        lines.push(format!("ACCOUNT_NO={}", self.account_no.trim()));
        lines.push(format!("ACCOUNT_NAME={}", self.account_name.trim()));

        if let Some(p) = self.env_path().parent() {
            let _ = fs::create_dir_all(p);
        }
        match fs::write(self.env_path(), lines.join("\n") + "\n") {
            Ok(_) => self.status_msg = "✓ Đã lưu cấu hình .env thành công!".into(),
            Err(e) => self.status_msg = format!("⚠ Lỗi lưu .env: {}", e),
        }
    }

    fn poll_children(&mut self) {
        if let Some(ref mut c) = self.llama_proc {
            if let Ok(Some(_)) = c.try_wait() { self.llama_proc = None; }
        }
        if let Some(ref mut c) = self.hub_proc {
            if let Ok(Some(_)) = c.try_wait() { self.hub_proc = None; }
        }
        if let Some(ref mut c) = self.bot_proc {
            if let Ok(Some(_)) = c.try_wait() { self.bot_proc = None; }
        }
    }

    fn kill_existing_by_name(exe_name: &str) {
        let _ = Command::new("taskkill")
            .args(["/F", "/IM", exe_name])
            .creation_flags(CREATE_NO_WINDOW)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }

    fn start_llama(&mut self) {
        if self.llama_proc.is_some() { return; }
        Self::kill_existing_by_name("llama-server.exe");
        let exe = self.base_dir.join("bin").join("llama").join("llama-server.exe");
        let model_rel = self.models[self.selected_model].1;
        let model_path = self.base_dir.join(model_rel);
        let mut cmd = Command::new(&exe);
        cmd.args([
            "-m", model_path.to_str().unwrap_or(""),
            "-ngl", "99", "-c", "4096", "-fa", "on", "-np", "1",
            "--host", "127.0.0.1", "--port", "8001",
        ])
        .current_dir(&self.base_dir)
        .creation_flags(CREATE_NO_WINDOW)
        .stdout(Stdio::null())
        .stderr(Stdio::null());

        if self.selected_model == 1 {
            cmd.args(["--reasoning-budget", "0"]);
        }
        match cmd.spawn() {
            Ok(c) => {
                self.llama_proc = Some(c);
                self.status_msg = "✓ Đã bật CUDA GGUF Engine (port 8001).".into();
            }
            Err(e) => self.status_msg = format!("⚠ Không mở được llama-server.exe: {}", e),
        }
    }

    fn start_hub(&mut self) {
        if self.hub_proc.is_some() { return; }
        Self::kill_existing_by_name("chimera_rust_hub.exe");
        let exe = self.base_dir.join("rust_hub").join("target").join("release").join("chimera_rust_hub.exe");
        match Command::new(&exe)
            .current_dir(&self.base_dir)
            .creation_flags(CREATE_NO_WINDOW)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(c) => {
                self.hub_proc = Some(c);
                self.status_msg = "✓ Đã bật Chimera Rust Hub (http://127.0.0.1:8000).".into();
            }
            Err(e) => self.status_msg = format!("⚠ Không mở được chimera_rust_hub.exe: {}", e),
        }
    }

    fn start_bot(&mut self) {
        if self.bot_proc.is_some() { return; }
        Self::kill_existing_by_name("chimera_discord_bot.exe");
        let bot_dir = self.base_dir.join("rust_discord_bot");
        let exe = bot_dir.join("target").join("release").join("chimera_discord_bot.exe");
        match Command::new(&exe)
            .current_dir(&bot_dir)
            .creation_flags(CREATE_NO_WINDOW)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(c) => {
                self.bot_proc = Some(c);
                self.status_msg = "✓ Đã bật Discord Rust Bot (Treny Shop Bot).".into();
            }
            Err(e) => self.status_msg = format!("⚠ Không mở được chimera_discord_bot.exe: {}", e),
        }
    }

    fn stop_all(&mut self) {
        for slot in [&mut self.bot_proc, &mut self.hub_proc, &mut self.llama_proc] {
            if let Some(mut c) = slot.take() {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
        self.status_msg = "■ Đã dừng toàn bộ tiến trình.".into();
    }
}

impl Drop for LauncherApp {
    fn drop(&mut self) {
        self.stop_all();
    }
}

impl eframe::App for LauncherApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_children();
        ctx.request_repaint_after(std::time::Duration::from_millis(500));

        egui::TopBottomPanel::top("header")
            .frame(egui::Frame::none().fill(BG_CARD).inner_margin(egui::Margin::symmetric(18.0, 14.0)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if let Some(tex) = &self.icon_tex {
                        ui.add(egui::Image::new(tex).fit_to_exact_size(Vec2::splat(46.0)).rounding(Rounding::same(10.0)));
                        ui.add_space(10.0);
                    }
                    ui.vertical(|ui| {
                        ui.label(RichText::new("AI For Bot DIS").size(19.0).strong().color(TEXT_ICE));
                        ui.label(RichText::new("Chimera Rust + CUDA Control Center").size(12.0).color(ACCENT_SKY));
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.selectable_label(self.tab == Tab::Setup, RichText::new("⚙ Cài đặt Bot").size(13.5)).clicked() {
                            self.tab = Tab::Setup;
                        }
                        if ui.selectable_label(self.tab == Tab::Dashboard, RichText::new("⚡ Điều khiển").size(13.5)).clicked() {
                            self.tab = Tab::Dashboard;
                        }
                    });
                });
            });

        egui::TopBottomPanel::bottom("footer")
            .frame(egui::Frame::none().fill(BG_CARD).inner_margin(egui::Margin::symmetric(16.0, 9.0)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(&self.status_msg).size(12.0).color(TEXT_MUTED));
                });
            });

        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(BG_DEEP).inner_margin(egui::Margin::same(18.0)))
            .show(ctx, |ui| {
                if self.tab == Tab::Dashboard {
                    // Quick All-in-One Action Row
                    ui.horizontal(|ui| {
                        let btn_all = egui::Button::new(RichText::new("▶ Khởi động Tất cả").strong().color(Color32::WHITE))
                            .fill(ACCENT_BLUE)
                            .rounding(Rounding::same(9.0))
                            .min_size(Vec2::new(165.0, 36.0));
                        if ui.add(btn_all).clicked() {
                            self.start_llama();
                            self.start_hub();
                            self.start_bot();
                        }

                        let btn_web = egui::Button::new(RichText::new("🌐 Mở Web Hub").color(TEXT_ICE))
                            .fill(BG_ELEVATED)
                            .stroke(Stroke::new(1.0, ACCENT_SKY))
                            .rounding(Rounding::same(9.0))
                            .min_size(Vec2::new(135.0, 36.0));
                        if ui.add(btn_web).clicked() {
                            let _ = Command::new("cmd").args(["/C", "start", "http://127.0.0.1:8000"]).creation_flags(CREATE_NO_WINDOW).spawn();
                        }

                        let btn_stop = egui::Button::new(RichText::new("■ Dừng hết").color(RED_ERR))
                            .fill(BG_CARD)
                            .rounding(Rounding::same(9.0))
                            .min_size(Vec2::new(95.0, 36.0));
                        if ui.add(btn_stop).clicked() {
                            self.stop_all();
                        }
                    });

                    ui.add_space(16.0);

                    // Model Selector
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Não chính CUDA:").color(TEXT_MUTED).size(13.0));
                        egui::ComboBox::from_id_salt("model_pick")
                            .selected_text(self.models[self.selected_model].0)
                            .width(360.0)
                            .show_ui(ui, |ui| {
                                for (i, (label, _)) in self.models.iter().enumerate() {
                                    ui.selectable_value(&mut self.selected_model, i, *label);
                                }
                            });
                    });

                    ui.add_space(14.0);

                    // Service Cards
                    let llama_running = self.llama_proc.is_some();
                    if service_card(ui, "1. CUDA GGUF Engine (RTX 3050)", "Chạy model Q8_0 ở tốc độ ~184 tok/s (127.0.0.1:8001)", llama_running) {
                        if llama_running {
                            if let Some(mut c) = self.llama_proc.take() { let _ = c.kill(); }
                        } else {
                            self.start_llama();
                        }
                    }

                    ui.add_space(10.0);

                    let hub_running = self.hub_proc.is_some();
                    if service_card(ui, "2. Chimera Rust Web Hub", "Giao diện Chat + 6 Chế độ + Tools + Vault (127.0.0.1:8000)", hub_running) {
                        if hub_running {
                            if let Some(mut c) = self.hub_proc.take() { let _ = c.kill(); }
                        } else {
                            self.start_hub();
                        }
                    }

                    ui.add_space(10.0);

                    let bot_running = self.bot_proc.is_some();
                    if service_card(ui, "3. Discord Rust Bot (Treny Shop)", "Kết nối Discord Gateway + 43 sản phẩm kho + /ai", bot_running) {
                        if bot_running {
                            if let Some(mut c) = self.bot_proc.take() { let _ = c.kill(); }
                        } else {
                            self.start_bot();
                        }
                    }
                } else {
                    ui.label(RichText::new("Cấu hình Discord Bot & VietQR (.env)").size(16.0).strong().color(TEXT_ICE));
                    ui.add_space(12.0);

                    egui::Frame::none()
                        .fill(BG_CARD)
                        .rounding(Rounding::same(12.0))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(35, 58, 104)))
                        .inner_margin(egui::Margin::same(16.0))
                        .show(ui, |ui| {
                            egui::Grid::new("env_grid").num_columns(2).spacing([14.0, 10.0]).show(ui, |ui| {
                                ui.label(RichText::new("Discord Bot Token:").color(TEXT_MUTED));
                                ui.horizontal(|ui| {
                                    ui.add(egui::TextEdit::singleline(&mut self.discord_token).password(!self.show_token).desired_width(270.0));
                                    if ui.button(if self.show_token { "🙈" } else { "👁" }).clicked() {
                                        self.show_token = !self.show_token;
                                    }
                                });
                                ui.end_row();

                                ui.label(RichText::new("Guild ID (Server):").color(TEXT_MUTED));
                                ui.add(egui::TextEdit::singleline(&mut self.guild_id).desired_width(310.0));
                                ui.end_row();

                                ui.label(RichText::new("Ngân hàng (VietQR):").color(TEXT_MUTED));
                                ui.add(egui::TextEdit::singleline(&mut self.bank_id).desired_width(310.0));
                                ui.end_row();

                                ui.label(RichText::new("Số tài khoản:").color(TEXT_MUTED));
                                ui.add(egui::TextEdit::singleline(&mut self.account_no).desired_width(310.0));
                                ui.end_row();

                                ui.label(RichText::new("Tên chủ TK:").color(TEXT_MUTED));
                                ui.add(egui::TextEdit::singleline(&mut self.account_name).desired_width(310.0));
                                ui.end_row();
                            });

                            ui.add_space(14.0);
                            if ui.add(
                                egui::Button::new(RichText::new("💾 Lưu cấu hình .env").strong().color(Color32::WHITE))
                                    .fill(ACCENT_BLUE)
                                    .rounding(Rounding::same(8.0))
                                    .min_size(Vec2::new(160.0, 34.0)),
                            ).clicked() {
                                self.save_env();
                            }
                        });
                }
            });
    }
}

fn service_card(ui: &mut egui::Ui, title: &str, desc: &str, running: bool) -> bool {
    let mut clicked = false;
    egui::Frame::none()
        .fill(BG_CARD)
        .rounding(Rounding::same(12.0))
        .stroke(Stroke::new(
            1.0,
            if running { ACCENT_SKY } else { Color32::from_rgb(33, 52, 92) },
        ))
        .inner_margin(egui::Margin::symmetric(16.0, 12.0))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        let dot_color = if running { GREEN_OK } else { Color32::from_rgb(100, 116, 139) };
                        ui.label(RichText::new("●").color(dot_color).size(14.0));
                        ui.label(RichText::new(title).strong().size(14.5).color(TEXT_ICE));
                    });
                    ui.label(RichText::new(desc).size(12.0).color(TEXT_MUTED));
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let btn_txt = if running { "Dừng" } else { "Khởi động" };
                    let btn_fill = if running { Color32::from_rgb(127, 29, 29) } else { ACCENT_BLUE };
                    if ui.add(
                        egui::Button::new(RichText::new(btn_txt).color(Color32::WHITE).strong())
                            .fill(btn_fill)
                            .rounding(Rounding::same(8.0))
                            .min_size(Vec2::new(88.0, 30.0)),
                    ).clicked() {
                        clicked = true;
                    }
                });
            });
        });
    clicked
}

fn load_texture_from_png(ctx: &egui::Context, bytes: &[u8]) -> Option<egui::TextureHandle> {
    let img = image::load_from_memory(bytes).ok()?.to_rgba8();
    let size = [img.width() as usize, img.height() as usize];
    let color_image = egui::ColorImage::from_rgba_unmultiplied(size, img.as_raw());
    Some(ctx.load_texture("app_icon", color_image, egui::TextureOptions::LINEAR))
}

fn load_window_icon(bytes: &[u8]) -> Option<egui::IconData> {
    let img = image::load_from_memory(bytes).ok()?.to_rgba8();
    Some(egui::IconData {
        width: img.width(),
        height: img.height(),
        rgba: img.into_raw(),
    })
}

fn find_project_root() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        let mut cur: Option<&Path> = exe.parent();
        for _ in 0..5 {
            if let Some(p) = cur {
                if p.join("models").exists() && p.join("rust_hub").exists() {
                    return p.to_path_buf();
                }
                cur = p.parent();
            }
        }
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn main() -> eframe::Result<()> {
    let base_dir = find_project_root();
    let mut viewport = egui::ViewportBuilder::default()
        .with_inner_size([560.0, 500.0])
        .with_min_inner_size([500.0, 440.0])
        .with_title("AI For Bot DIS — Chimera Control Center");

    if let Some(icon) = load_window_icon(include_bytes!("../../assets/app_icon.png")) {
        viewport = viewport.with_icon(std::sync::Arc::new(icon));
    }

    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    eframe::run_native(
        "AI For Bot DIS",
        options,
        Box::new(move |cc| Ok(Box::new(LauncherApp::new(cc, base_dir)))),
    )
}
