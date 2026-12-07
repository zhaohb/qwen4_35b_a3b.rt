//! Parsing a generated assistant turn into reasoning, content and tool calls.
//!
//! Block structure follows `parse_assistant_response_ids` (encoding_qwen4.py): boundaries are the control
//! token ids `<think>` `</think>` `<tool_call>` `</tool_call>` (never text), the turn ends at the first
//! `<|im_end|>`, text after or between calls is dropped, and an incomplete block or invalid markup is an
//! error. Each call's name and arguments follow `qwen4_detector._decode_call`: CRLF normalised, the name
//! trimmed (empty names dropped), every parameter typed by the request's tool JSON schema
//! (`_decode_value`), arguments serialised with Python's `json.dumps(ensure_ascii=False)`.

use crate::pyjson::dumps;
use crate::{IM_END, THINK, THINK_END, TOOL_CALL, TOOL_CALL_END, Tokenizer};
use regex::Regex;
use serde_json::{Map, Value};
use std::sync::LazyLock;

static CALL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)\A<tool_call>\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n</tool_call>\z").unwrap()
});
static ARG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)(?:\A|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>").unwrap());

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    /// The arguments object, typed by the schema.
    pub arguments: Value,
}

impl ToolCall {
    /// `json.dumps(arguments, ensure_ascii=False)`: the OpenAI `function.arguments` string.
    pub fn arguments_json(&self) -> String {
        dumps(&self.arguments)
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Parsed {
    pub reasoning: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

/// `_schema_type`.
pub fn schema_type(schema: Option<&Value>) -> Option<String> {
    let s = schema?.as_object()?;
    match s.get("type") {
        Some(Value::String(t)) => return Some(t.to_lowercase()),
        Some(Value::Array(a)) => {
            return Some(
                a.iter()
                    .find(|x| !matches!(x, Value::String(s) if s == "null"))
                    .map(|x| match x {
                        Value::String(s) => s.to_lowercase(),
                        other => dumps(other).to_lowercase(),
                    })
                    .unwrap_or_else(|| "null".into()),
            );
        }
        _ => {}
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(choices)) = s.get(key) {
            return choices.iter().map(|c| schema_type(Some(c))).find(|t| t.as_deref().is_some_and(|t| t != "null")).flatten();
        }
    }
    if s.contains_key("properties") {
        return Some("object".into());
    }
    if s.contains_key("items") {
        return Some("array".into());
    }
    if let Some(Value::Array(e)) = s.get("enum") {
        let vals: Vec<&Value> = e.iter().filter(|v| !v.is_null()).collect();
        if vals.is_empty() {
            return Some("null".into());
        }
        if vals.iter().all(|v| v.is_string()) {
            return Some("string".into());
        }
        if vals.iter().all(|v| v.is_boolean()) {
            return Some("boolean".into());
        }
        if vals.iter().all(|v| is_py_int(v)) {
            return Some("integer".into());
        }
        if vals.iter().all(|v| v.is_number()) {
            return Some("number".into());
        }
    }
    None
}

/// A JSON number that Python's json.loads turns into an int.
fn is_py_int(v: &Value) -> bool {
    matches!(v, Value::Number(n) if !n.to_string().contains(['.', 'e', 'E']))
}

/// `_decode_value`.
pub fn decode_value(raw: &str, schema: Option<&Value>) -> Value {
    let kind = schema_type(schema);
    let raw_v = || Value::String(raw.to_string());
    if kind.as_deref() == Some("string") {
        return raw_v();
    }
    let Ok(value) = serde_json::from_str::<Value>(raw) else { return raw_v() };
    match kind.as_deref() {
        Some("integer") => {
            if is_py_int(&value) {
                return value;
            }
            if let Value::Number(n) = &value {
                let f: f64 = n.to_string().parse().unwrap_or(f64::NAN);
                if f.is_finite() && f.fract() == 0.0 {
                    // int(float): exact decimal digits of the double.
                    let digits = format!("{f:.0}");
                    let digits = if digits == "-0" { "0".to_string() } else { digits };
                    return serde_json::from_str(&digits).unwrap_or_else(|_| raw_v());
                }
            }
            raw_v()
        }
        Some("number") => if value.is_number() { value } else { raw_v() },
        Some("boolean") => if value.is_boolean() { value } else { raw_v() },
        Some("object") => if value.is_object() { value } else { raw_v() },
        Some("array") => if value.is_array() { value } else { raw_v() },
        Some("null") => if value.is_null() { Value::Null } else { raw_v() },
        _ => value,
    }
}

/// `_properties`: the parameter schemas of `name` in the request's tools.
fn properties<'a>(name: &str, tools: &'a [Value]) -> Option<&'a Map<String, Value>> {
    for t in tools {
        if t.get("type").and_then(|x| x.as_str()) != Some("function") {
            continue;
        }
        let Some(f) = t.get("function") else { continue };
        if f.get("name").and_then(|x| x.as_str()) != Some(name) {
            continue;
        }
        return f.get("parameters").and_then(|p| p.get("properties")).and_then(|p| p.as_object());
    }
    None
}

/// `_decode_call`: None for an empty name.
pub fn decode_call(name: &str, body: &str, tools: &[Value]) -> Option<ToolCall> {
    let body = body.replace("\r\n", "\n");
    let name = crate::pyjson::py_strip(name);
    if name.is_empty() {
        return None;
    }
    let props = properties(name, tools);
    let mut args = Map::new();
    for m in ARG_RE.captures_iter(&body) {
        let key = m.name("key").unwrap().as_str();
        let schema = props.and_then(|p| p.get(key));
        args.insert(key.to_string(), decode_value(m.name("value").unwrap().as_str(), schema));
    }
    Some(ToolCall { name: name.to_string(), arguments: Value::Object(args) })
}

/// Parses an assistant body (ids after `<|im_start|>assistant\n`, including the `<think>` the prompt
/// prefilled). Errors are the ValueErrors of the original.
pub fn parse_ids(tok: &Tokenizer, ids: &[u32], tools: &[Value]) -> Result<Parsed, String> {
    let ids = match ids.iter().position(|&i| i == IM_END) {
        Some(p) => &ids[..p],
        None => ids,
    };
    let find = |tag: u32, from: usize| ids.iter().skip(from).position(|&i| i == tag).map(|p| p + from);
    let mut out = Parsed::default();
    let mut start = 0;
    if ids.first() == Some(&THINK) {
        let close = find(THINK_END, 1).ok_or("incomplete assistant block: missing </think> control ID")?;
        out.reasoning = Some(tok.decode(&ids[1..close]));
        start = close + 1;
    }
    let first = find(TOOL_CALL, start).unwrap_or(ids.len());
    let prefix = tok.decode(&ids[start..first]);
    out.content = if prefix.is_empty() { None } else { Some(prefix) };
    let mut pos = first;
    while pos < ids.len() {
        let close = find(TOOL_CALL_END, pos + 1).ok_or("incomplete assistant block: missing </tool_call> control ID")?;
        let text = format!("<tool_call>{}</tool_call>", tok.decode(&ids[pos + 1..close]));
        let m = CALL_RE.captures(&text).ok_or("invalid tool-call function/parameter markup")?;
        if let Some(call) = decode_call(m.name("name").unwrap().as_str(), m.name("body").unwrap().as_str(), tools) {
            out.tool_calls.push(call);
        }
        pos = find(TOOL_CALL, close + 1).unwrap_or(ids.len());
    }
    Ok(out)
}
