//! `json.dumps(v, ensure_ascii=False)` and Python string semantics, byte for byte.
//! Numbers keep serde_json's arbitrary-precision text and are reformatted the way Python prints the value
//! `json.loads` would produce: integers as written (big ints exact), floats with `repr` (shortest
//! round-trip digits, exponent form below 1e-4 and from 1e16, e.g. `1e-05`, `1e+16`, `100.0`).

use serde_json::{Number, Value};

pub fn dumps(v: &Value) -> String {
    let mut s = String::new();
    write(v, &mut s);
    s
}

fn write(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&number(n)),
        Value::String(s) => string(s, out),
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write(x, out);
            }
            out.push(']');
        }
        Value::Object(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                string(k, out);
                out.push_str(": ");
                write(x, out);
            }
            out.push('}');
        }
    }
}

fn string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Python's text for the value `json.loads` makes of this JSON number.
pub fn number(n: &Number) -> String {
    let t = n.to_string();
    let is_int = !t.contains(['.', 'e', 'E']);
    if is_int {
        // Python int: exact; "-0" is 0.
        let digits = t.trim_start_matches('-');
        if digits.bytes().all(|b| b == b'0') {
            return "0".into();
        }
        return t;
    }
    float_repr(t.parse::<f64>().unwrap_or(f64::NAN))
}

/// Python `repr(float)`.
pub fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    // Rust's {:e} prints the shortest round-trip digits: "d.ddde-5".
    let e = format!("{:e}", x.abs());
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let dp = exp + 1; // value = 0.DIGITS x 10^dp
    let sign = if x < 0.0 { "-" } else { "" };
    let body = if dp <= -4 || dp > 16 {
        let m = if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits.clone() };
        let e = dp - 1;
        format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
    } else if dp <= 0 {
        format!("0.{}{}", "0".repeat((-dp) as usize), digits)
    } else if dp as usize >= digits.len() {
        format!("{}{}.0", digits, "0".repeat(dp as usize - digits.len()))
    } else {
        format!("{}.{}", &digits[..dp as usize], &digits[dp as usize..])
    };
    format!("{sign}{body}")
}

/// Python `str.isspace` for one character (Unicode White_Space plus U+001C..U+001F).
pub fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

pub fn py_strip(s: &str) -> &str {
    s.trim_matches(py_isspace)
}
pub fn py_lstrip(s: &str) -> &str {
    s.trim_start_matches(py_isspace)
}
pub fn py_rstrip(s: &str) -> &str {
    s.trim_end_matches(py_isspace)
}

/// Python `str(x)` for JSON scalars (used for tool-call ids).
pub fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True".into() } else { "False".into() },
        Value::Number(n) => number(n),
        other => dumps(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn floats_like_python() {
        for (x, s) in [
            (1e-5, "1e-05"), (1e16, "1e+16"), (1e15, "1000000000000000.0"), (0.0001, "0.0001"), (100.0, "100.0"),
            (1.5, "1.5"), (0.1, "0.1"), (-2.5e-7, "-2.5e-07"), (123456789.123, "123456789.123"), (1.0, "1.0"),
            (3.14159e100, "3.14159e+100"), (5e-324, "5e-324"),
        ] {
            assert_eq!(float_repr(x), s, "{x}");
        }
    }
}
