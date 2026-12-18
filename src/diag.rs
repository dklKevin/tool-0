//! Diagnostics: one problem in a character file, with the path to it and the fix.

/// A problem found while compiling a character file.
///
/// `path` names the exact place in the character file, such as
/// `parts[0].sections[1].poly`. `fix` says what to change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub code: &'static str,
    pub path: String,
    pub problem: String,
    pub fix: String,
}

impl Diagnostic {
    pub fn new(
        code: &'static str,
        path: impl Into<String>,
        problem: impl Into<String>,
        fix: impl Into<String>,
    ) -> Self {
        Self {
            code,
            path: path.into(),
            problem: problem.into(),
            fix: fix.into(),
        }
    }
}
