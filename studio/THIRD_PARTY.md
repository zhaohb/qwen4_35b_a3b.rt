# Third-party code

## Strata (MIT)

Source: https://github.com/Niko1221/Strata (branch `main`, version 0.2.28, read 2026-12-06).

```
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Files ported (copied and edited) from Strata. Each keeps a header line naming its origin.
Files inspired by Strata but written new (no code copied): the host server, server/skills.mjs and src/components/SkillsPage.tsx (after Strata's skills routes and src/screens/Skills.tsx), server/monitor.mjs and src/components/MonitorPanel.tsx (after Strata's NativeMonitor.tsx / TelemetryPopover.tsx / charts.tsx `ReferenceSpark`), model-providers.mjs, chat-store.mjs, inference.mjs, agent-bridge.mjs, the React UI, the Tauri shell, stage-harness.mjs, fetch-node.mjs, app/desktop/scripts/repack-appimage.sh (after Strata's script of the same name), tools/linux/*.

| Our file | Strata file | Changes |
| --- | --- | --- |
| app/host/server/agent/gateway-client.mjs | app/host/server/agent/gateway-client.mjs | none (header only) |
| app/host/server/agent/harness-runtime.mjs | app/host/server/agent/harness-runtime.mjs | npm-layout lookup (`Q4RT_HARNESS_DIR`, `vendor/harness`), inline PowerShell UTF-8 helper |
| app/host/server/external-env.mjs | app/host/server/external-env.mjs | `Q4RT_ORIGINAL_ENV` record name, `FONTCONFIG_FILE` also dropped (Linux AppImage environment for the agent's tools) |
| app/desktop/src-tauri/src/renderer_choice.rs | app/desktop/src-tauri/src/renderer_choice.rs | names only (Linux: WebKitGTK DMA-BUF renderer choice) |
| app/desktop/src-tauri/src/fontguard.rs | app/desktop/src-tauri/src/fontguard.rs | `Q4RT_FONT_CONFIG`, used by the one app process (no separate window process) |
| app/host/server/agent/preset.mjs | app/host/server/agent/preset.mjs | no strata-compaction plugin, `tool-ask-user` left out |
| app/host/server/agent/tools-catalog.mjs | app/host/server/agent/tools-catalog.mjs | the "questions" group left out |
| app/host/server/agent/events.mjs | app/host/server/agent/events.mjs | admin-tool constant inlined, gate import renamed, `mcp__strata-*` -> `mcp__q4rt-*` |
| app/host/server/agent/status.mjs | app/host/server/agent/status.mjs | `mcp__strata-*` -> `mcp__q4rt-*` |
| app/host/server/agent/ask.mjs | app/host/server/agent/ask.mjs | none |
| app/host/server/agent/reply-cut.mjs | app/host/server/agent/reply-cut.mjs | none |
| app/host/server/agent/context-fit.mjs | app/host/server/agent/context-fit.mjs | none |
| app/host/server/agent/context-budget.mjs | app/host/server/agent/context-budget.mjs | none |
| app/host/server/agent/plugins/q4rt-gate.mjs | app/host/server/agent/plugins/strata-gate.mjs | preset keys `q4rt-manual` / `q4rt-plan`, command `/q4rt-gate`, `mcp__q4rt-*` names |
| app/host/server/agent/profile.mjs (partial) | app/host/server/agent/profile.mjs | rewritten around Strata's patch shape, MODE_PRESETS, THINKING_COMPAT, Qwen4 efforts, output budget / compaction headroom, MCP rows |
| app/host/server/skill-files.mjs | app/host/server/skill-files.mjs | note files renamed (`.q4rt-*`), `materializeSkills` takes an explicit slug, writes the skill's own description (no trigger phrases) and returns skill id -> agent name |
| app/host/skills/commit-messages/SKILL.md, app/host/skills/code-review/SKILL.md | bundled skill texts in app/host/server/index.mjs `skills()` | the instruction text copied into SKILL.md files with frontmatter |

## DeepSeek Harness (MIT)

`@deepseek-ai/dsh` 0.2.1-alpha.3 and its dependencies are installed into `vendor/harness/` by
`app/desktop/scripts/stage-harness.mjs` (not committed). Licences ship inside each package.

## npm dependencies of the UI and the shell

Listed in `app/host/package.json`, `app/desktop/package.json` and `app/desktop/src-tauri/Cargo.toml`; licences ship
with the packages.
