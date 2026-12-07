//! Q4RT Studio desktop shell.
//!
//! The same split as Strata's shell (app/desktop/src-tauri/src/main.rs there; rewritten, much smaller):
//!   - release: start the Node host (bundled `node/node.exe`, `host/server/index.mjs`) on a loopback port, wait for
//!     `/api/health`, open the window on `http://127.0.0.1:<port>/`, stop the host when the app exits;
//!   - debug (`tauri dev`): `beforeDevCommand` already runs the host (47811) and Vite (5173); the window loads devUrl.
//!
//! The host stops with us: its stdin is a pipe we hold (Q4RT_WATCH_STDIN=1), and we also kill it on exit.
//!
//! Linux (AppImage / deb): the host is `node/node` in the resource folder (`<prefix>/lib/Q4RT Studio`). Before WebKitGTK starts, two
//! window workarounds from Strata are applied to this process only: the DMA-BUF renderer is switched off where it is known to give a
//! blank window (renderer_choice.rs), and COLRv1 colour emoji fonts are hidden from the window (fontguard.rs). The host gets the
//! environment without them. Strata's separate window process (`--window-child`, a shell that survives a WebKit crash) is not ported.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tauri::{Manager, RunEvent, WebviewUrl, WebviewWindowBuilder};

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod fontguard;
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod renderer_choice;

const PREFERRED_PORT: u16 = 47811;

/// Variables this process set for its own window (Linux); the host is started without them.
#[cfg(target_os = "linux")]
static OWN_WINDOW_VARS: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// The host's data folder, as app/host/server/util.mjs `dataDir` (Linux: $XDG_DATA_HOME/Q4RTStudio, else ~/.local/share/Q4RTStudio).
#[cfg(target_os = "linux")]
fn linux_data_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("Q4RT_DATA_DIR").filter(|d| !d.is_empty()) {
        return PathBuf::from(d);
    }
    let xdg = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).filter(|d| d.is_absolute());
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/tmp"));
    xdg.unwrap_or_else(|| home.join(".local").join("share")).join("Q4RTStudio")
}

/// Linux, before GTK/WebKit start: the two window workarounds (see the top of this file). A variable the person set wins.
#[cfg(target_os = "linux")]
fn prepare_linux_window() {
    let mut own = OWN_WINDOW_VARS.lock().unwrap();
    if std::env::var_os("WEBKIT_DISABLE_DMABUF_RENDERER").is_none() && renderer_choice::disable_dmabuf_here(Path::new("/sys")) {
        std::env::set_var("WEBKIT_DISABLE_DMABUF_RENDERER", "1");
        own.push("WEBKIT_DISABLE_DMABUF_RENDERER");
    }
    let env = |k: &str| std::env::var(k).ok();
    let dirs = fontguard::font_dirs(&env);
    if let Some(conf) = fontguard::config_for(&env, &linux_data_dir().join("fonts"), &dirs, Path::new(fontguard::SYSTEM_CONFIG)) {
        std::env::set_var("FONTCONFIG_FILE", conf);
        own.push("FONTCONFIG_FILE");
    }
}

struct HostChild(Mutex<Option<Child>>);

fn free_port() -> u16 {
    if TcpListener::bind(("127.0.0.1", PREFERRED_PORT)).is_ok() {
        return PREFERRED_PORT;
    }
    TcpListener::bind(("127.0.0.1", 0)).and_then(|l| l.local_addr()).map(|a| a.port()).unwrap_or(PREFERRED_PORT + 1)
}

/// GET /api/health on the loopback port; true when the Q4RT host answers.
fn host_healthy(port: u16) -> bool {
    let Ok(mut s) = TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), Duration::from_millis(500)) else { return false };
    let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
    if s.write_all(format!("GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n").as_bytes()).is_err() {
        return false;
    }
    let mut body = String::new();
    let _ = s.read_to_string(&mut body);
    body.starts_with("HTTP/1.1 200") && body.contains("Q4RT Studio")
}

fn node_binary(res: &Path) -> PathBuf {
    let bundled = res.join("node").join(if cfg!(windows) { "node.exe" } else { "node" });
    if bundled.exists() { bundled } else { PathBuf::from(if cfg!(windows) { "node.exe" } else { "node" }) }
}

/// Paths from the resource folder may carry the `\\?\` prefix on Windows; Node and the agent want plain paths.
fn plain(p: PathBuf) -> PathBuf {
    let s = p.to_string_lossy().to_string();
    PathBuf::from(s.strip_prefix(r"\\?\").unwrap_or(&s))
}

fn start_host(res: &Path, port: u16) -> Result<Child, String> {
    let script = res.join("host").join("server").join("index.mjs");
    if !script.exists() {
        return Err(format!("The app is incomplete: {} is missing.", script.display()));
    }
    let mut cmd = Command::new(node_binary(res));
    cmd.arg(&script)
        .arg("--port").arg(port.to_string())
        .arg("--dist").arg(res.join("host").join("dist"))
        .env("Q4RT_WATCH_STDIN", "1")
        .env("Q4RT_HARNESS_DIR", res.join("harness"))
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(target_os = "linux")]
    for k in OWN_WINDOW_VARS.lock().unwrap().iter() {
        cmd.env_remove(k);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd.spawn().map_err(|e| format!("Could not start the host with {}: {e}", node_binary(res).display()))
}

fn error_page(message: &str) -> String {
    let escaped = message.replace('&', "&amp;").replace('<', "&lt;");
    format!("data:text/html,<html><body style='font:15px Segoe UI,Ubuntu,Cantarell,sans-serif;padding:40px;background:%23141518;color:%23e8e8ea'><h2>Q4RT Studio could not start</h2><p>{}</p></body></html>", escaped.replace('#', "%23"))
}

fn main() {
    #[cfg(target_os = "linux")]
    prepare_linux_window();
    let app = tauri::Builder::default()
        .manage(HostChild(Mutex::new(None)))
        .setup(|app| {
            let handle = app.handle().clone();
            if cfg!(debug_assertions) {
                // tauri dev: the dev server (Vite + host) is started by beforeDevCommand.
                WebviewWindowBuilder::new(&handle, "main", WebviewUrl::App("index.html".into()))
                    .title("Q4RT Studio (dev)").inner_size(1400.0, 900.0).min_inner_size(900.0, 600.0).build()?;
                return Ok(());
            }
            let res = plain(app.path().resource_dir().map_err(|e| e.to_string())?);
            let port = free_port();
            let url = match start_host(&res, port) {
                Ok(child) => {
                    app.state::<HostChild>().0.lock().unwrap().replace(child);
                    let deadline = Instant::now() + Duration::from_secs(30);
                    while !host_healthy(port) && Instant::now() < deadline {
                        std::thread::sleep(Duration::from_millis(150));
                    }
                    if host_healthy(port) { format!("http://127.0.0.1:{port}/") } else { error_page("The host did not answer within 30 seconds.") }
                }
                Err(e) => error_page(&e),
            };
            let parsed: tauri::Url = url.parse().map_err(|_| "bad url".to_string())?;
            WebviewWindowBuilder::new(&handle, "main", WebviewUrl::External(parsed))
                .title("Q4RT Studio").inner_size(1400.0, 900.0).min_inner_size(900.0, 600.0).build()?;
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Q4RT Studio");

    app.run(|handle, event| {
        if let RunEvent::Exit = event {
            if let Some(mut child) = handle.state::<HostChild>().0.lock().unwrap().take() {
                drop(child.stdin.take()); // the host sees stdin close and stops the agent cleanly
                let deadline = Instant::now() + Duration::from_secs(3);
                while Instant::now() < deadline {
                    if let Ok(Some(_)) = child.try_wait() { return; }
                    std::thread::sleep(Duration::from_millis(100));
                }
                let _ = child.kill();
            }
        }
    });
}
