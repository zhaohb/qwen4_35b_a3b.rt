# Q4RT Studio

Desktop chat + agent app for the `qwen4_35b_a3b.rt` engine (`q4rt serve`). Tauri 2 shell, Node host, React UI, and the
DeepSeek Harness (`dsh`) as the agent. Third-party code: [THIRD_PARTY.md](THIRD_PARTY.md).

## Run (development)

Needs Node 24+ and, for the window, Rust (rustup).

```sh
cd app/host && npm install
node ../desktop/scripts/stage-harness.mjs     # once: install + verify the pinned dsh into vendor/harness (agent modes)
npm run dev                                   # browser mode: host on 127.0.0.1:47811, UI on http://127.0.0.1:5173/
cd ../desktop && npm install && npm run tauri:dev   # the same UI in a Tauri window
```

No server running? `node tools/mock-q4rt.mjs --port 8011` and add a connection to `http://127.0.0.1:8011/v1` in Settings -> Models.

## Build the installer

```sh
cd app/desktop && npm run build    # UI build, Node runtime, pruned Harness, tauri build
```

- Windows: `src-tauri/target/release/bundle/nsis/Q4RT Studio_<ver>_x64-setup.exe`; `scripts/tauri.mjs` uses the GNU Rust toolchain
  when the MSVC Build Tools are not installed. One-click wrapper: `makensis /DSETUP=<setup.exe> /DOUT=<out.exe> tools/oneclick/oneclick.nsi`.
- Linux x64: `src-tauri/target/release/bundle/appimage/*.AppImage` and `bundle/deb/*.deb`. Without the Tauri system packages on the build
  machine, build in a container: `tools/linux/build-in-docker.sh [cache dir]` (Ubuntu 24.04 image from `tools/linux/Dockerfile`; output
  also copied to `dist/` with `install-linux.sh`).

## Tests

```sh
cd app/host && npm test                                    # unit tests
node tools/ui-smoke.mjs http://127.0.0.1:47811/ shots chat  # drive the UI in headless Edge (chat | agent-manual | agent-plan | attach | settings | usage | engine)
```
