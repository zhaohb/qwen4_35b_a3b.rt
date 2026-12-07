//! Exact port of `Qwen4ChatEncoder` (encoding_qwen4.py), the model's native chat template.
//! Messages and tools are JSON values, as in the Python code; every ValueError of the original is an
//! `Err` here (the server turns it into a 400). Protocol segments may contain control tokens, data
//! segments never do. Parity with the Python encoder is tested token for token
//! (tools/oracle/chat_parity.py).

use crate::Tokenizer;
use crate::pyjson::{dumps, py_lstrip, py_rstrip, py_str, py_strip};
use serde_json::{Map, Value, json};

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const TOOL_CALL_O: &str = "<tool_call>";
const TOOL_CALL_C: &str = "</tool_call>";
const THINK_O: &str = "<think>";
const THINK_C: &str = "</think>";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    pub allow_special: bool,
}

#[derive(Debug, Clone, Default)]
pub struct EncodeOpts {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    /// "xhigh" | "high" | "low" | "off" | None
    pub reasoning_effort: Option<String>,
    /// None means true.
    pub preserve_thinking: Option<bool>,
}

pub type Result<T> = std::result::Result<T, String>;

/// `normalize_thinking_controls`.
pub fn effective_effort(enable_thinking: Option<bool>, effort: Option<&str>) -> Result<&'static str> {
    if let Some(e) = effort
        && !["xhigh", "high", "low", "off"].contains(&e)
    {
        return Err(format!("unsupported reasoning_effort value: {e:?}"));
    }
    let r = match (enable_thinking, effort) {
        (None, None) => Some("high"),
        (None, Some("off")) => Some("off"),
        (None, Some("low")) => Some("low"),
        (None, Some("high")) => Some("high"),
        (None, Some("xhigh")) => Some("xhigh"),
        (Some(false), None) => Some("off"),
        (Some(false), Some("off")) => Some("off"),
        (Some(true), None) => Some("high"),
        (Some(true), Some("low")) => Some("low"),
        (Some(true), Some("high")) => Some("high"),
        (Some(true), Some("xhigh")) => Some("xhigh"),
        _ => None,
    };
    r.ok_or_else(|| format!("conflict thinking settings: enable_thinking={enable_thinking:?} reasoning_effort={effort:?}"))
}

fn sp(segs: &mut Vec<Segment>, text: &str) {
    if !text.is_empty() {
        segs.push(Segment { text: text.to_string(), allow_special: true });
    }
}

fn dt(segs: &mut Vec<Segment>, text: &str) {
    if !text.is_empty() {
        segs.push(Segment { text: text.to_string(), allow_special: false });
    }
}

/// Python `_as_text`: strings verbatim, everything else `json.dumps(ensure_ascii=False)`.
fn as_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => dumps(other),
    }
}

fn get<'a>(m: &'a Value, k: &str) -> Option<&'a Value> {
    m.as_object().and_then(|o| o.get(k))
}

fn role_of(m: &Value) -> Option<&str> {
    get(m, "role").and_then(|r| r.as_str())
}

/// `normalize_messages`.
pub fn normalize_messages(messages: &[Value], preserve_thinking: Option<bool>) -> Result<Vec<Value>> {
    let preserve = preserve_thinking.unwrap_or(true);
    let mut msgs: Vec<Value> = messages.to_vec();
    for m in msgs.iter_mut() {
        let obj = m.as_object_mut().ok_or("message must be an object")?;
        let role = obj.get("role").ok_or("message without role")?.clone();
        if role.as_str() == Some("developer") {
            obj.insert("role".into(), json!("system"));
        }
        let role = obj["role"].as_str().map(String::from);
        if !matches!(role.as_deref(), Some("system" | "user" | "assistant" | "tool")) {
            return Err(format!("unsupported message role: {}", dumps(&obj["role"])));
        }
        if !obj.contains_key("reasoning_content")
            && let Some(r) = obj.shift_remove("reasoning")
        {
            obj.insert("reasoning_content".into(), r);
        }
    }
    if !preserve {
        let last_user = msgs.iter().rposition(|m| role_of(m) == Some("user"));
        if let Some(last_user) = last_user {
            for m in msgs.iter_mut().take(last_user) {
                if role_of(m) == Some("assistant") {
                    m.as_object_mut().unwrap().insert("reasoning_content".into(), json!([]));
                }
            }
        }
    }
    Ok(reorder_tool_results(msgs))
}

/// `_tool_call_id_index`: call id -> (1-based position, function name).
fn tool_call_id_index(tool_calls: Option<&Value>) -> Vec<(String, usize)> {
    let mut index: Vec<(String, usize)> = vec![];
    let Some(Value::Array(calls)) = tool_calls else { return index };
    for (i, tc) in calls.iter().enumerate() {
        let Some(o) = tc.as_object() else { continue };
        let Some(id) = o.get("id") else { continue };
        if id.is_null() {
            continue;
        }
        let key = py_str(id);
        if index.iter().any(|(k, _)| *k == key) {
            continue;
        }
        index.push((key, i + 1));
    }
    index
}

/// `_reorder_tool_results`: a run of tool messages follows the preceding assistant's call order when every
/// message of the run matches a call id; otherwise the run keeps its order.
fn reorder_tool_results(messages: Vec<Value>) -> Vec<Value> {
    let mut out = vec![];
    let mut index: Vec<(String, usize)> = vec![];
    let n = messages.len();
    let mut i = 0;
    while i < n {
        let role = role_of(&messages[i]).map(String::from);
        if role.as_deref() == Some("assistant") {
            index = tool_call_id_index(get(&messages[i], "tool_calls"));
            out.push(messages[i].clone());
            i += 1;
            continue;
        }
        if role.as_deref() != Some("tool") {
            out.push(messages[i].clone());
            i += 1;
            continue;
        }
        let mut run: Vec<(Option<usize>, usize, Value)> = vec![];
        let mut unresolved = false;
        let mut off = 0;
        while i < n && role_of(&messages[i]) == Some("tool") {
            let tm = &messages[i];
            // tm.get("tool_call_id", tm.get("id")): a present null does not fall back.
            let cid = match tm.as_object().and_then(|o| o.get("tool_call_id")) {
                Some(v) => Some(v),
                None => get(tm, "id"),
            };
            let pos = match cid {
                Some(c) if !c.is_null() => {
                    let key = py_str(c);
                    index.iter().find(|(k, _)| *k == key).map(|(_, p)| *p)
                }
                _ => None,
            };
            if pos.is_none() {
                unresolved = true;
            }
            run.push((pos, off, tm.clone()));
            off += 1;
            i += 1;
        }
        if !unresolved {
            run.sort_by_key(|(p, o, _)| (p.unwrap(), *o));
        }
        out.extend(run.into_iter().map(|(_, _, m)| m));
    }
    out
}

fn render_content(segs: &mut Vec<Segment>, content: Option<&Value>) -> Result<()> {
    match content {
        None | Some(Value::Null) => Ok(()),
        Some(Value::String(s)) => {
            dt(segs, s);
            Ok(())
        }
        Some(Value::Array(parts)) => {
            for part in parts {
                match part {
                    Value::String(s) => dt(segs, s),
                    Value::Object(o) => match o.get("type").and_then(|t| t.as_str()) {
                        Some("text") => match o.get("text") {
                            None | Some(Value::Null) => {}
                            Some(Value::String(t)) => dt(segs, t),
                            Some(other) => return Err(format!("text part must be a string, got {}", dumps(other))),
                        },
                        Some("image" | "image_url") => sp(segs, "<|vision_start|><|image_pad|><|vision_end|>"),
                        Some("video" | "video_url") => sp(segs, "<|vision_start|><|video_pad|><|vision_end|>"),
                        Some("audio" | "audio_url") => sp(segs, "<|audio_start|><|audio_pad|><|audio_end|>"),
                        _ => return Err(format!("unsupported content part type: {}", o.get("type").map(dumps).unwrap_or("None".into()))),
                    },
                    other => return Err(format!("unsupported content part: {}", dumps(other))),
                }
            }
            Ok(())
        }
        Some(other) => {
            dt(segs, &as_text(other));
            Ok(())
        }
    }
}

fn reasoning_to_text(r: Option<&Value>) -> String {
    match r {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                match p {
                    Value::String(s) => out.push_str(s),
                    Value::Object(o) if matches!(o.get("type"), None | Some(Value::Null)) || o.get("type").and_then(|t| t.as_str()) == Some("text") => {
                        match o.get("text") {
                            None => {}
                            Some(Value::String(t)) => out.push_str(t),
                            Some(other) => out.push_str(&as_text(other)),
                        }
                    }
                    other => out.push_str(&as_text(other)),
                }
            }
            out
        }
        Some(other) => as_text(other),
    }
}

/// `_normalize_arguments`: ordered (key, value) pairs.
fn normalize_arguments(arguments: Option<&Value>) -> Result<Vec<(String, Value)>> {
    let parsed: Value;
    let args = match arguments {
        None | Some(Value::Null) => return Ok(vec![]),
        Some(Value::String(s)) => {
            let t = py_strip(s);
            if t.is_empty() {
                return Ok(vec![]);
            }
            parsed = serde_json::from_str(t).map_err(|_| format!("tool arguments not valid JSON: {}", dumps(&Value::String(s.clone()))))?;
            &parsed
        }
        Some(v) => v,
    };
    match args {
        Value::Object(o) => Ok(o.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
        Value::Array(items) => {
            let mut pairs = vec![];
            for it in items {
                match it {
                    Value::Object(o) => pairs.extend(o.iter().map(|(k, v)| (k.clone(), v.clone()))),
                    other => return Err(format!("list argument element must be dict, got {}", dumps(other))),
                }
            }
            Ok(pairs)
        }
        other => Err(format!("unsupported arguments type: {}", dumps(other))),
    }
}

fn tool_call_segments(segs: &mut Vec<Segment>, tc: &Value) -> Result<()> {
    let (name, arguments) = match get(tc, "function") {
        Some(Value::Object(f)) => (f.get("name"), f.get("arguments")),
        _ => (get(tc, "name"), get(tc, "arguments")),
    };
    let name = match name {
        None => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => return Err(format!("tool call name must be a string, got {}", dumps(other))),
    };
    let pairs = normalize_arguments(arguments)?;
    let mut body = format!("<function={name}>\n");
    for (k, v) in pairs {
        body.push_str("<parameter=");
        body.push_str(&k);
        body.push_str(">\n");
        body.push_str(&as_text(&v));
        body.push_str("\n</parameter>\n");
    }
    body.push_str("</function>\n");
    segs.push(Segment { text: format!("{TOOL_CALL_O}\n"), allow_special: true });
    segs.push(Segment { text: body, allow_special: false });
    segs.push(Segment { text: TOOL_CALL_C.into(), allow_special: true });
    Ok(())
}

fn render_tools_block(segs: &mut Vec<Segment>, tools: &[Value]) {
    sp(
        segs,
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in tools {
        dt(segs, &dumps(t));
        sp(segs, "\n");
    }
    sp(segs, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
    sp(segs, &format!("{TOOL_CALL_O}\n"));
    dt(segs, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
    sp(segs, TOOL_CALL_C);
}

/// `_normalize_tools`.
fn normalize_tools(tools: Option<&[Value]>) -> Result<Vec<Value>> {
    let Some(tools) = tools else { return Ok(vec![]) };
    let mut out = vec![];
    for t in tools {
        let Some(o) = t.as_object() else { return Err(format!("unsupported tool spec: {}", dumps(t))) };
        if o.get("type").and_then(|x| x.as_str()) == Some("function") && o.contains_key("function") {
            out.push(t.clone());
        } else if let Some(f) = o.get("function") {
            let mut m = Map::new();
            m.insert("type".into(), json!("function"));
            m.insert("function".into(), f.clone());
            out.push(Value::Object(m));
        } else {
            let mut m = Map::new();
            m.insert("type".into(), json!("function"));
            m.insert("function".into(), t.clone());
            out.push(Value::Object(m));
        }
    }
    Ok(out)
}

fn render_system(segs: &mut Vec<Segment>, m: &Value, tools: Option<&[Value]>) -> Result<()> {
    sp(segs, &format!("{IM_START}system\n"));
    let mut content = vec![];
    render_content(&mut content, get(m, "content"))?;
    let has_text = content.iter().any(|s| !s.text.is_empty());
    segs.extend(content);
    if let Some(tools) = tools.filter(|t| !t.is_empty()) {
        if has_text {
            sp(segs, "\n\n");
        }
        render_tools_block(segs, tools);
    }
    sp(segs, &format!("{IM_END}\n"));
    Ok(())
}

fn render_assistant(segs: &mut Vec<Segment>, m: &Value) -> Result<()> {
    sp(segs, &format!("{IM_START}assistant\n"));
    let mut block = vec![];
    render_content(&mut block, get(m, "content"))?;
    // Strip the outer whitespace of the content's data text, stopping at the first control segment.
    for s in block.iter_mut() {
        if s.text.is_empty() {
            continue;
        }
        if s.allow_special {
            break;
        }
        s.text = py_lstrip(&s.text).to_string();
        if !s.text.is_empty() {
            break;
        }
    }
    for s in block.iter_mut().rev() {
        if s.text.is_empty() {
            continue;
        }
        if s.allow_special {
            break;
        }
        s.text = py_rstrip(&s.text).to_string();
        if !s.text.is_empty() {
            break;
        }
    }
    let reasoning = reasoning_to_text(get(m, "reasoning_content"));
    sp(segs, THINK_O);
    dt(segs, py_strip(&reasoning));
    sp(segs, THINK_C);
    segs.extend(block);
    let calls = match get(m, "tool_calls") {
        None | Some(Value::Null) => vec![],
        Some(Value::Array(a)) => a.clone(),
        Some(other) => return Err(format!("tool_calls must be a list, got {}", dumps(other))),
    };
    for tc in &calls {
        tool_call_segments(segs, tc)?;
    }
    sp(segs, IM_END);
    sp(segs, "\n");
    Ok(())
}

/// `Qwen4ChatEncoder.encode`.
pub fn encode(messages: &[Value], tools: Option<&[Value]>, o: &EncodeOpts) -> Result<Vec<Segment>> {
    let effort = effective_effort(o.enable_thinking, o.reasoning_effort.as_deref())?;
    let mut msgs = normalize_messages(messages, o.preserve_thinking)?;
    let tools_norm = normalize_tools(tools)?;
    msgs.insert(0, json!({"role": "system", "content": format!("Reasoning effort is set to {effort}.")}));
    let mut segs = vec![];
    for (i, m) in msgs.iter().enumerate() {
        match role_of(m) {
            Some("system") => render_system(&mut segs, m, if i == 0 { Some(&tools_norm) } else { None })?,
            Some("user") => {
                sp(&mut segs, &format!("{IM_START}user\n"));
                render_content(&mut segs, get(m, "content"))?;
                sp(&mut segs, &format!("{IM_END}\n"));
            }
            Some("assistant") => render_assistant(&mut segs, m)?,
            Some("tool") => {
                sp(&mut segs, &format!("{IM_START}tool\n"));
                render_content(&mut segs, get(m, "content"))?;
                sp(&mut segs, &format!("\n{IM_END}\n"));
            }
            _ => return Err("unsupported message role".into()),
        }
    }
    if o.add_generation_prompt {
        sp(&mut segs, &format!("{IM_START}assistant\n"));
        sp(&mut segs, THINK_O);
        if effort == "off" {
            sp(&mut segs, THINK_C);
        }
    }
    Ok(segs)
}

pub fn render_string(segs: &[Segment]) -> String {
    segs.iter().map(|s| s.text.as_str()).collect()
}

pub fn to_ids(tok: &Tokenizer, segs: &[Segment]) -> Vec<u32> {
    segs.iter().flat_map(|s| tok.encode_segment(&s.text, s.allow_special)).collect()
}
