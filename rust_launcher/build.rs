fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default() == "windows" {
        let mut res = winres::WindowsResource::new();
        let ico = std::path::Path::new("../assets/app_icon.ico");
        if ico.exists() {
            res.set_icon(ico.to_str().unwrap());
        }
        let _ = res.compile();
    }
}
