//! A minimal reader for OpenVINO IR v11 `.xml` files: the layers (id, name, type), the `Const` layers' data
//! (element type, shape, offset and size in the `.bin`) and the edges. Only what the weight mapping needs; the graph
//! itself is not interpreted.

use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Et {
    U4,
    U8,
    I8,
    F16,
    BF16,
    F32,
    I32,
    I64,
    Other,
}

impl Et {
    fn parse(s: &str) -> Et {
        match s {
            "u4" => Et::U4,
            "u8" => Et::U8,
            "i8" => Et::I8,
            "f16" => Et::F16,
            "bf16" => Et::BF16,
            "f32" => Et::F32,
            "i32" => Et::I32,
            "i64" => Et::I64,
            _ => Et::Other,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Const {
    pub name: String,
    pub et: Et,
    pub shape: Vec<u64>,
    pub offset: u64,
    pub size: u64,
    /// Id of the Const layer.
    pub id: u32,
}

impl Const {
    pub fn elems(&self) -> u64 {
        self.shape.iter().product::<u64>().max(1)
    }
}

pub struct Ir {
    pub bin: PathBuf,
    pub consts: Vec<Const>,
    names: HashMap<String, usize>,
    /// layer id -> (name, type)
    layers: HashMap<u32, (String, String)>,
    /// from-layer -> [(to-layer, to-port)]
    out: HashMap<u32, Vec<(u32, u32)>>,
    /// to-layer -> [(from-layer, to-port)]
    inp: HashMap<u32, Vec<(u32, u32)>>,
}

/// Value of attribute `key` in the tag text `tag` (between `<` and `>`), XML entities decoded.
fn attr<'a>(tag: &'a str, key: &str) -> Option<std::borrow::Cow<'a, str>> {
    let pat = format!(" {key}=\"");
    let i = tag.find(&pat)? + pat.len();
    let v = &tag[i..i + tag[i..].find('"')?];
    Some(if v.contains('&') {
        std::borrow::Cow::Owned(v.replace("&quot;", "\"").replace("&apos;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&"))
    } else {
        std::borrow::Cow::Borrowed(v)
    })
}

/// The tags `<{name} ...>` in `s`, as the text between `<` and `>`.
fn tags<'a>(s: &'a str, name: &'a str) -> impl Iterator<Item = (usize, &'a str)> + 'a {
    let pat = format!("<{name} ");
    let mut pos = 0;
    std::iter::from_fn(move || {
        let i = pos + s[pos..].find(&pat)?;
        let j = i + s[i..].find('>')?;
        pos = j;
        Some((i, &s[i + 1..j]))
    })
}

/// `s` without the `<body>` ... `</body>` regions (nested ones included).
fn strip_bodies(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut depth = 0usize;
    let mut i = 0;
    while i < s.len() {
        let rest = &s[i..];
        let (open, close) = (rest.find("<body>"), rest.find("</body>"));
        let next = match (open, close) {
            (Some(o), Some(c)) => o.min(c),
            (Some(o), None) => o,
            (None, Some(c)) => c,
            (None, None) => {
                if depth == 0 {
                    out.push_str(rest);
                }
                break;
            }
        };
        if depth == 0 {
            out.push_str(&rest[..next]);
        }
        if Some(next) == open {
            depth += 1;
            i += next + 6;
        } else {
            depth = depth.saturating_sub(1);
            i += next + 7;
        }
    }
    out
}

impl Ir {
    pub fn parse(xml: &Path) -> Result<Ir> {
        let raw = std::fs::read_to_string(xml).with_context(|| format!("read {}", xml.display()))?;
        // sub-graphs (a Loop's <body>, with its own layer ids, edges and back edges) are not part of the weight map
        let text = strip_bodies(&raw);
        let (lb, le) = (text.find("<layers>").context("no <layers>")?, text.find("</layers>").context("no </layers>")?);
        let body = &text[lb..le];
        let mut layers = HashMap::new();
        let mut consts = vec![];
        let starts: Vec<(usize, &str)> = tags(body, "layer").collect();
        for (k, &(at, tag)) in starts.iter().enumerate() {
            let id: u32 = attr(tag, "id").context("layer without id")?.parse()?;
            let name = attr(tag, "name").unwrap_or_default().into_owned();
            let ty = attr(tag, "type").unwrap_or_default().into_owned();
            if ty == "Const" {
                let end = starts.get(k + 1).map_or(body.len(), |n| n.0);
                let (_, d) = tags(&body[at..end], "data").next().with_context(|| format!("Const {name} without data"))?;
                let shape = attr(d, "shape").unwrap_or_default();
                consts.push(Const {
                    name: name.clone(),
                    et: Et::parse(&attr(d, "element_type").unwrap_or_default()),
                    shape: shape.split(',').filter(|s| !s.trim().is_empty()).map(|s| s.trim().parse()).collect::<Result<_, _>>().with_context(|| format!("{name}: shape {shape}"))?,
                    offset: attr(d, "offset").context("Const offset")?.parse()?,
                    size: attr(d, "size").context("Const size")?.parse()?,
                    id,
                });
            }
            layers.insert(id, (name, ty));
        }
        let (mut out, mut inp): (HashMap<u32, Vec<(u32, u32)>>, HashMap<u32, Vec<(u32, u32)>>) = (HashMap::new(), HashMap::new());
        let eb = text.find("<edges>").context("no <edges>")?;
        for (_, e) in tags(&text[eb..], "edge") {
            let g = |k| -> Result<u32> { Ok(attr(e, k).with_context(|| format!("edge without {k}"))?.parse()?) };
            let (f, t, tp) = (g("from-layer")?, g("to-layer")?, g("to-port")?);
            out.entry(f).or_default().push((t, tp));
            inp.entry(t).or_default().push((f, tp));
        }
        let names = consts.iter().enumerate().map(|(i, c)| (c.name.clone(), i)).collect();
        let bin = xml.with_extension("bin");
        let len = std::fs::metadata(&bin).with_context(|| format!("{}", bin.display()))?.len();
        if let Some(c) = consts.iter().find(|c| c.offset + c.size > len) {
            bail!("{}: {} past the end of {}", xml.display(), c.name, bin.display());
        }
        Ok(Ir { bin, consts, names, layers, out, inp })
    }

    pub fn get(&self, name: &str) -> Option<&Const> {
        self.names.get(name).map(|&i| &self.consts[i])
    }

    pub fn name(&self, id: u32) -> &str {
        self.layers.get(&id).map_or("", |l| l.0.as_str())
    }

    pub fn ty(&self, id: u32) -> &str {
        self.layers.get(&id).map_or("", |l| l.1.as_str())
    }

    /// The first consumer of layer `id` that is not a Convert: (layer id, input port).
    pub fn consumer(&self, id: u32) -> Option<(u32, u32)> {
        let mut cur = id;
        loop {
            let &(t, p) = self.out.get(&cur)?.first()?;
            if self.ty(t) != "Convert" {
                return Some((t, p));
            }
            cur = t;
        }
    }

    /// Float Consts (not scales / zero points) consumed by the layer named `op` or `op_<n>`.
    pub fn consts_into(&self, op: &str) -> Vec<&Const> {
        self.consts_into_et(op, &[Et::F32, Et::F16, Et::BF16])
    }

    /// Consts of the element types `ets` (not scales / zero points) consumed by the layer named `op` or `op_<n>`.
    pub fn consts_into_et(&self, op: &str, ets: &[Et]) -> Vec<&Const> {
        self.consts
            .iter()
            .filter(|c| ets.contains(&c.et) && !c.name.ends_with("/scale") && !c.name.ends_with("/zero_point"))
            .filter(|c| {
                self.consumer(c.id).is_some_and(|(t, _)| {
                    let n = self.name(t);
                    n == op || n.strip_prefix(op).and_then(|r| r.strip_prefix('_')).is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
                })
            })
            .collect()
    }

    /// Consts at input `port` of the layers of type `ty`, each with the layer number found upstream of the layer's
    /// input 0 (the first node on that path whose name has `layers.<n>.` or `layers.<n>/`).
    pub fn port_consts(&self, ty: &str, port: u32) -> Vec<(Option<u32>, &Const)> {
        let mut r = vec![];
        for (&id, (_, t)) in &self.layers {
            if t != ty {
                continue;
            }
            let Some(c) = self.inp.get(&id).and_then(|v| v.iter().find(|e| e.1 == port)).and_then(|e| self.consts.iter().find(|c| c.id == e.0)) else { continue };
            r.push((self.layer_of(id), c));
        }
        r
    }

    fn layer_of(&self, id: u32) -> Option<u32> {
        // breadth first: the nearest named node (deeper paths reach shared nodes such as the RoPE tables)
        let mut queue: std::collections::VecDeque<u32> = self.inp.get(&id)?.iter().filter(|e| e.1 == 0).map(|e| e.0).collect();
        let mut seen = std::collections::HashSet::new();
        while let Some(x) = queue.pop_front() {
            if !seen.insert(x) || seen.len() > 2000 {
                continue;
            }
            let n = self.name(x);
            if let Some(i) = n.find("layers.") {
                let d: String = n[i + 7..].chars().take_while(|c| c.is_ascii_digit()).collect();
                if !d.is_empty() && n[i + 7 + d.len()..].starts_with(['.', '/']) {
                    return d.parse().ok();
                }
            }
            if let Some(v) = self.inp.get(&x) {
                queue.extend(v.iter().map(|e| e.0));
            }
        }
        None
    }
}
