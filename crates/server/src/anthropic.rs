//! Anthropic Messages API (`POST /v1/messages`, plan P7): the request is translated into the OpenAI chat request
//! this server already serves (system, text / tool_use / tool_result / thinking blocks, tools, tool_choice,
//! thinking on / off, stop_sequences) and the answer back into content blocks (thinking, text, tool_use), or for
//! streams into the Messages event sequence (message_start, content_block_start / _delta / _stop, message_delta,
//! message_stop).
use super::*;

fn text_of(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(a) => a.iter().filter_map(|b| (b.get("type").and_then(|t| t.as_str()) == Some("text")).then(|| b["text"].as_str().unwrap_or("").to_string())).collect::<Vec<_>>().join("\n"),
        _ => String::new(),
    }
}

/// Messages request -> OpenAI chat request.
fn to_openai(b: &Value) -> std::result::Result<Value, String> {
    let mut msgs = vec![];
    if let Some(sys) = b.get("system").filter(|v| !v.is_null()) {
        msgs.push(json!({"role": "system", "content": text_of(sys)}));
    }
    for m in b.get("messages").and_then(|v| v.as_array()).ok_or("messages must be an array")? {
        let role = m.get("role").and_then(|r| r.as_str()).ok_or("message without role")?;
        let content = m.get("content").cloned().unwrap_or(Value::Null);
        let blocks: Vec<Value> = match &content {
            Value::String(s) => vec![json!({"type": "text", "text": s})],
            Value::Array(a) => a.clone(),
            _ => return Err("content must be a string or an array of blocks".into()),
        };
        match role {
            "user" => {
                // tool results answer the previous assistant turn: they come first, then the user's text
                for bl in blocks.iter().filter(|bl| bl.get("type").and_then(|t| t.as_str()) == Some("tool_result")) {
                    let id = bl.get("tool_use_id").and_then(|v| v.as_str()).ok_or("tool_result without tool_use_id")?;
                    let mut text = text_of(bl.get("content").unwrap_or(&Value::Null));
                    if bl.get("is_error").and_then(|v| v.as_bool()) == Some(true) {
                        text = format!("Error: {text}");
                    }
                    msgs.push(json!({"role": "tool", "tool_call_id": id, "content": text}));
                }
                let text = text_of(&Value::Array(blocks.clone()));
                let images: Vec<&Value> = blocks.iter().filter(|bl| bl.get("type").and_then(|t| t.as_str()) == Some("image")).collect();
                if !images.is_empty() {
                    // text and image blocks in their order, images as data: URLs
                    let mut parts = vec![];
                    for bl in &blocks {
                        match bl.get("type").and_then(|t| t.as_str()) {
                            Some("text") => parts.push(json!({"type": "text", "text": bl["text"]})),
                            Some("image") => {
                                let src = &bl["source"];
                                let url = match src.get("type").and_then(|t| t.as_str()) {
                                    Some("base64") => format!("data:{};base64,{}", src["media_type"].as_str().unwrap_or("image/png"), src["data"].as_str().unwrap_or("")),
                                    Some("url") => src["url"].as_str().unwrap_or("").to_string(),
                                    _ => return Err("image source must be base64 or url".into()),
                                };
                                parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
                            }
                            _ => {}
                        }
                    }
                    msgs.push(json!({"role": "user", "content": parts}));
                } else if !text.is_empty() || !blocks.iter().any(|bl| bl.get("type").and_then(|t| t.as_str()) == Some("tool_result")) {
                    msgs.push(json!({"role": "user", "content": text}));
                }
            }
            "assistant" => {
                let mut am = json!({"role": "assistant", "content": text_of(&Value::Array(blocks.clone()))});
                let thinking: Vec<&str> = blocks.iter().filter(|bl| bl.get("type").and_then(|t| t.as_str()) == Some("thinking")).filter_map(|bl| bl.get("thinking").and_then(|v| v.as_str())).collect();
                if !thinking.is_empty() {
                    am["reasoning_content"] = json!(thinking.join("\n"));
                }
                let calls: Vec<Value> = blocks
                    .iter()
                    .filter(|bl| bl.get("type").and_then(|t| t.as_str()) == Some("tool_use"))
                    .map(|bl| json!({"id": bl["id"], "type": "function", "function": {"name": bl["name"], "arguments": bl.get("input").cloned().unwrap_or(json!({})).to_string()}}))
                    .collect();
                if !calls.is_empty() {
                    am["tool_calls"] = Value::Array(calls);
                }
                msgs.push(am);
            }
            r => return Err(format!("unsupported role {r}")),
        }
    }
    let mut o = json!({"messages": msgs, "max_tokens": b.get("max_tokens").cloned().ok_or("max_tokens is required")?});
    for k in ["temperature", "top_p", "top_k", "stream", "metadata"] {
        if let Some(v) = b.get(k) {
            o[k] = v.clone();
        }
    }
    if let Some(s) = b.get("stop_sequences") {
        o["stop"] = s.clone();
    }
    if let Some(t) = b.get("tools").and_then(|v| v.as_array()) {
        o["tools"] = Value::Array(t.iter().map(|t| json!({"type": "function", "function": {"name": t["name"], "description": t.get("description").cloned().unwrap_or(json!("")),
                                                             "parameters": t.get("input_schema").cloned().unwrap_or(json!({"type": "object"}))}})).collect());
    }
    if let Some(tc) = b.get("tool_choice") {
        o["tool_choice"] = match tc.get("type").and_then(|t| t.as_str()) {
            Some("auto") => json!("auto"),
            Some("any") => json!("required"),
            Some("none") => json!("none"),
            Some("tool") => json!({"type": "function", "function": {"name": tc["name"]}}),
            _ => return Err("tool_choice.type must be auto, any, tool or none".into()),
        };
        if tc.get("disable_parallel_tool_use").and_then(|v| v.as_bool()) == Some(true) {
            o["parallel_tool_calls"] = json!(false);
        }
    }
    if b.get("thinking").and_then(|t| t.get("type")).and_then(|t| t.as_str()) == Some("disabled") {
        o["reasoning_effort"] = json!("none");
    }
    if o.get("stream").and_then(|v| v.as_bool()) == Some(true) {
        o["stream_options"] = json!({"include_usage": true});
    }
    Ok(o)
}

fn stop_reason(finish: &str) -> &'static str {
    match finish {
        "tool_calls" => "tool_use",
        "length" => "max_tokens",
        _ => "end_turn",
    }
}

fn aerr(code: StatusCode, msg: &str) -> Response {
    (code, Json(json!({"type": "error", "error": {"type": if code == StatusCode::BAD_REQUEST { "invalid_request_error" } else { "api_error" }, "message": msg}}))).into_response()
}

pub(crate) async fn messages(State(app): State<Arc<App>>, Json(b): Json<Value>) -> Response {
    let o = match to_openai(&b) {
        Ok(o) => o,
        Err(e) => return aerr(StatusCode::BAD_REQUEST, &e),
    };
    let stream = o.get("stream").and_then(|v| v.as_bool()) == Some(true);
    let r = chat(State(app.clone()), Json(o)).await;
    let status = r.status();
    let id = format!("msg_{:x}", app.counter.fetch_add(1, Ordering::Relaxed));
    let model = b.get("model").cloned().unwrap_or(json!(app.name));
    if !stream || !status.is_success() {
        let bytes = axum::body::to_bytes(r.into_body(), 64 << 20).await.unwrap_or_default();
        let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        if !status.is_success() {
            return aerr(status, v["error"]["message"].as_str().unwrap_or("error"));
        }
        let ch = &v["choices"][0];
        let msg = &ch["message"];
        let mut content = vec![];
        if let Some(t) = msg.get("reasoning_content").and_then(|v| v.as_str()).filter(|t| !t.is_empty()) {
            content.push(json!({"type": "thinking", "thinking": t, "signature": ""}));
        }
        if let Some(t) = msg.get("content").and_then(|v| v.as_str()).filter(|t| !t.is_empty()) {
            content.push(json!({"type": "text", "text": t}));
        }
        for c in msg.get("tool_calls").and_then(|v| v.as_array()).into_iter().flatten() {
            let input: Value = serde_json::from_str(c["function"]["arguments"].as_str().unwrap_or("{}")).unwrap_or(json!({}));
            content.push(json!({"type": "tool_use", "id": c["id"], "name": c["function"]["name"], "input": input}));
        }
        let u = &v["usage"];
        let (pt, cached) = (u["prompt_tokens"].as_u64().unwrap_or(0), u["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0));
        return Json(json!({"id": id, "type": "message", "role": "assistant", "model": model, "content": content,
                           "stop_reason": stop_reason(ch["finish_reason"].as_str().unwrap_or("stop")), "stop_sequence": null,
                           "usage": {"input_tokens": pt - cached, "cache_read_input_tokens": cached, "cache_creation_input_tokens": 0,
                                     "output_tokens": u["completion_tokens"].as_u64().unwrap_or(0)}}))
        .into_response();
    }
    // stream: OpenAI chunks from chat() -> Messages events
    let mut body = r.into_body().into_data_stream();
    let s = raw_stream_of(move |yield_: Box<dyn Fn(String) -> bool + Send + Sync>| async move {
        let ev = |t: &str, d: Value| yield_(format!("{t}\n{d}"));
        if !ev("message_start", json!({"type": "message_start", "message": {"id": id, "type": "message", "role": "assistant", "model": model, "content": [],
                                                                            "stop_reason": null, "stop_sequence": null, "usage": {"input_tokens": 0, "output_tokens": 0}}})) {
            return;
        }
        let (mut buf, mut idx, mut open): (String, i64, Option<&'static str>) = (String::new(), -1, None);
        let (mut finish, mut out_tokens) = (String::from("stop"), 0u64);
        let close = |idx: i64, open: &mut Option<&'static str>| -> bool {
            if open.take().is_some() {
                return ev("content_block_stop", json!({"type": "content_block_stop", "index": idx}));
            }
            true
        };
        while let Some(Ok(bytes)) = futures::StreamExt::next(&mut body).await {
            buf.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(p) = buf.find("\n\n") {
                let frame: String = buf.drain(..p + 2).collect();
                let data: String = frame.lines().filter_map(|l| l.strip_prefix("data: ").or_else(|| l.strip_prefix("data:"))).collect();
                if data.is_empty() || data == "[DONE]" {
                    continue;
                }
                let Ok(c) = serde_json::from_str::<Value>(&data) else { continue };
                if let Some(u) = c.get("usage").filter(|u| !u.is_null()) {
                    out_tokens = u["completion_tokens"].as_u64().unwrap_or(0);
                }
                let Some(ch) = c["choices"].get(0) else { continue };
                if let Some(f) = ch.get("finish_reason").and_then(|f| f.as_str()) {
                    finish = f.to_string();
                }
                let d = &ch["delta"];
                let mut alive = true;
                for (kind, key, dtype) in [("thinking", "reasoning_content", "thinking_delta"), ("text", "content", "text_delta")] {
                    if let Some(t) = d.get(key).and_then(|v| v.as_str()).filter(|t| !t.is_empty()) {
                        if open != Some(kind) {
                            alive &= close(idx, &mut open);
                            idx += 1;
                            let block = if kind == "thinking" { json!({"type": "thinking", "thinking": "", "signature": ""}) } else { json!({"type": "text", "text": ""}) };
                            alive &= ev("content_block_start", json!({"type": "content_block_start", "index": idx, "content_block": block}));
                            open = Some(kind);
                        }
                        let mut delta = json!({"type": dtype});
                        delta[key_of(kind)] = json!(t);
                        alive &= ev("content_block_delta", json!({"type": "content_block_delta", "index": idx, "delta": delta}));
                    }
                }
                for tc in d.get("tool_calls").and_then(|v| v.as_array()).into_iter().flatten() {
                    alive &= close(idx, &mut open);
                    idx += 1;
                    alive &= ev("content_block_start", json!({"type": "content_block_start", "index": idx,
                                                              "content_block": {"type": "tool_use", "id": tc["id"], "name": tc["function"]["name"], "input": {}}}));
                    alive &= ev("content_block_delta", json!({"type": "content_block_delta", "index": idx,
                                                              "delta": {"type": "input_json_delta", "partial_json": tc["function"]["arguments"].as_str().unwrap_or("{}")}}));
                    alive &= ev("content_block_stop", json!({"type": "content_block_stop", "index": idx}));
                }
                if !alive {
                    return; // client gone: dropping `body` drops the chat stream and ends the generation
                }
            }
        }
        close(idx, &mut open);
        ev("message_delta", json!({"type": "message_delta", "delta": {"stop_reason": stop_reason(&finish), "stop_sequence": null}, "usage": {"output_tokens": out_tokens}}));
        ev("message_stop", json!({"type": "message_stop"}));
    });
    let s = futures::StreamExt::map(s, |m| {
        let (t, d) = m.split_once('\n').unwrap_or(("message", ""));
        Ok::<_, std::convert::Infallible>(Event::default().event(t).data(d))
    });
    Sse::new(s).keep_alive(KeepAlive::default()).into_response()
}

fn key_of(kind: &str) -> &'static str {
    if kind == "thinking" { "thinking" } else { "text" }
}
