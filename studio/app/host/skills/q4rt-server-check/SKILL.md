---
name: q4rt-server-check
title: "Q4RT server check"
description: "Checks whether a q4rt serve endpoint is up, which model it serves, and how busy it is, without changing anything on the server."
---

Check a `q4rt serve` endpoint (default `http://127.0.0.1:8011`) and report in a few lines.

Only read; never start, stop or restart the server, and never send load to it.

1. `GET {root}/health`: 200 means ready, 503 means the model is still loading.
2. `GET {root}/v1/models`: the model id and `max_model_len` (the context window).
3. `GET {root}/v1/metrics` (may not exist on older builds; a 404 is not an error):
   slots, busy, waiting, the running sequences, `tok_s`, `requests_total`, `tokens_total`, `uptime_s`.

Use `curl --noproxy '*' -s -m 5` (the server is on the private network, the corporate proxy cannot reach it).
On Windows PowerShell use `curl.exe`, not the `curl` alias.

Report: up or down, the model and its context window, slot use (busy/slots, queue), current tok/s, uptime.
If a request times out, say which one and stop; do not retry in a loop.
