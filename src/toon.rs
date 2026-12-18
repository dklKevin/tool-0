//! A small TOON (Token-Oriented Object Notation) writer for command output.
//!
//! Covers what tool-0 prints: `key: value` lines, nested objects by
//! indentation, tabular arrays (`rows[2]{a,b}:`) and AXI-style hint blocks
//! (`help[2]:` followed by one line per hint).

/// A scalar value in TOON output.
#[derive(Debug, Clone)]
pub enum V {
    Str(String),
    Int(i64),
    Num(f64),
}

impl From<&str> for V {
    fn from(s: &str) -> Self {
        V::Str(s.to_string())
    }
}
impl From<String> for V {
    fn from(s: String) -> Self {
        V::Str(s)
    }
}
impl From<&String> for V {
    fn from(s: &String) -> Self {
        V::Str(s.clone())
    }
}
impl From<i64> for V {
    fn from(n: i64) -> Self {
        V::Int(n)
    }
}
impl From<usize> for V {
    fn from(n: usize) -> Self {
        V::Int(n as i64)
    }
}
impl From<u32> for V {
    fn from(n: u32) -> Self {
        V::Int(n as i64)
    }
}
impl From<f64> for V {
    fn from(n: f64) -> Self {
        V::Num(n)
    }
}

impl V {
    fn render(&self) -> String {
        match self {
            V::Str(s) => quote(s),
            V::Int(n) => n.to_string(),
            V::Num(n) => num(*n),
        }
    }
}

/// Formats a float with at most 4 decimals and no trailing zeros.
pub fn num(n: f64) -> String {
    if !n.is_finite() {
        return quote(&n.to_string());
    }
    let s = format!("{n:.4}");
    let s = if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    };
    if s == "-0" { "0".to_string() } else { s }
}

/// Quotes a string when TOON would otherwise read it as something else.
pub fn quote(s: &str) -> String {
    let looks_literal = matches!(s, "true" | "false" | "null") || s.parse::<f64>().is_ok();
    let needs = s.is_empty()
        || s.trim() != s
        || looks_literal
        || s.starts_with('-')
        || s.chars().any(|c| {
            matches!(c, ',' | ':' | '"' | '\\' | '[' | ']' | '{' | '}') || c.is_control()
        });
    if !needs {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Builds TOON text line by line.
#[derive(Default)]
pub struct Toon {
    out: String,
}

impl Toon {
    pub fn new() -> Self {
        Self::default()
    }

    fn indent(&mut self, depth: usize) {
        for _ in 0..depth {
            self.out.push_str("  ");
        }
    }

    /// `key: value`
    pub fn kv(&mut self, depth: usize, key: &str, value: impl Into<V>) -> &mut Self {
        self.indent(depth);
        self.out.push_str(key);
        self.out.push_str(": ");
        self.out.push_str(&value.into().render());
        self.out.push('\n');
        self
    }

    /// `key:` opening a nested object; write its fields at `depth + 1`.
    pub fn obj(&mut self, depth: usize, key: &str) -> &mut Self {
        self.indent(depth);
        self.out.push_str(key);
        self.out.push_str(":\n");
        self
    }

    /// `key[N]{a,b}:` followed by one comma-separated row per item.
    pub fn table(&mut self, depth: usize, key: &str, cols: &[&str], rows: &[Vec<V>]) -> &mut Self {
        self.indent(depth);
        self.out
            .push_str(&format!("{key}[{}]{{{}}}:\n", rows.len(), cols.join(",")));
        for row in rows {
            self.indent(depth + 1);
            let cells: Vec<String> = row.iter().map(V::render).collect();
            self.out.push_str(&cells.join(","));
            self.out.push('\n');
        }
        self
    }

    /// AXI hint block: `key[N]:` followed by one plain line per entry.
    pub fn lines(&mut self, depth: usize, key: &str, lines: &[String]) -> &mut Self {
        self.indent(depth);
        self.out.push_str(&format!("{key}[{}]:\n", lines.len()));
        for line in lines {
            self.indent(depth + 1);
            self.out.push_str(line);
            self.out.push('\n');
        }
        self
    }

    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quoting() {
        assert_eq!(quote("slime_blob"), "slime_blob");
        assert_eq!(quote("#6FA36B"), "#6FA36B");
        assert_eq!(quote("parts[0].poly"), "\"parts[0].poly\"");
        assert_eq!(quote("a, b"), "\"a, b\"");
        assert_eq!(quote("12"), "\"12\"");
        assert_eq!(quote("true"), "\"true\"");
        assert_eq!(quote(""), "\"\"");
        assert_eq!(quote("say \"hi\""), "\"say \\\"hi\\\"\"");
    }

    #[test]
    fn numbers() {
        assert_eq!(num(0.5), "0.5");
        assert_eq!(num(1.0), "1");
        assert_eq!(num(0.123456), "0.1235");
        assert_eq!(num(-0.00001), "0");
    }

    #[test]
    fn table_layout() {
        let mut t = Toon::new();
        t.table(0, "rows", &["a", "b"], &[vec![V::from("x"), V::from(1usize)]]);
        assert_eq!(t.finish(), "rows[1]{a,b}:\n  x,1\n");
    }
}
