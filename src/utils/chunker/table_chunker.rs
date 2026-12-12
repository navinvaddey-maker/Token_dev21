//! Tabular row detection, normalization, separator matching, and sticky header selection.
//!
//! // ARCH: ARCHITECTURE.md §2.1, §3.1, §6 — Preserves structured table rows and column
//! // headers across chunk splits in both Cloud RAG (`src/rag/ingest.rs`) and Local RAG
//! // (`src/rag/local.rs`) so numeric data rows never become orphaned from column headers.

/// Stateless tabular chunking helper used by [`super::OryxTextChunker`].
#[derive(Debug, Clone, Copy, Default)]
pub struct OryxTableChunker;

impl OryxTableChunker {
    /// Returns `true` when `line` appears to be a Markdown pipe, TSV, or multi-space
    /// column-aligned table row.
    ///
    /// # Arguments
    /// * `line` - Raw line slice from a document page.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn is_tabular_line(line: &str) -> bool {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return false;
        }
        if trimmed.matches('|').count() >= 2 || trimmed.contains(" | ") {
            return true;
        }
        if trimmed.contains('\t')
            && trimmed.split('\t').filter(|s| !s.trim().is_empty()).count() >= 2
        {
            return true;
        }
        // Multi-space column-aligned row: >= 2 non-empty segments separated by 3+ consecutive spaces.
        if trimmed.len() >= 8 {
            let cols: Vec<&str> = trimmed
                .split("   ")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if cols.len() >= 2 {
                return true;
            }
        }
        false
    }

    /// Normalizes cell whitespace in a tabular line while preserving column delimiters.
    ///
    /// # Arguments
    /// * `line` - Tabular line (pipe-delimited, tab-delimited, or multi-space aligned).
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn normalize_table_row(line: &str) -> String {
        let trimmed_line = line.trim();
        if trimmed_line.contains('\t') {
            trimmed_line
                .split('\t')
                .map(|cell| cell.split_whitespace().collect::<Vec<_>>().join(" "))
                .collect::<Vec<_>>()
                .join("\t")
        } else if trimmed_line.contains('|') {
            trimmed_line
                .split('|')
                .map(|cell| cell.split_whitespace().collect::<Vec<_>>().join(" "))
                .collect::<Vec<_>>()
                .join(" | ")
                .trim()
                .to_string()
        } else {
            trimmed_line
                .split("   ")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|col| col.split_whitespace().collect::<Vec<_>>().join(" "))
                .collect::<Vec<_>>()
                .join(" | ")
        }
    }

    /// Returns `true` when `line` is a Markdown or ASCII horizontal table separator row
    /// such as `|---|---|`, `| :--- | ---: |`, or `---+---+---`.
    ///
    /// # Arguments
    /// * `line` - Raw or normalized line slice to inspect.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn is_table_separator_row(line: &str) -> bool {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return false;
        }
        let all_sep_chars = trimmed
            .chars()
            .all(|c| matches!(c, '|' | '-' | ':' | '+' | '=' | ' ' | '\t'));
        if !all_sep_chars {
            return false;
        }
        let dash_or_eq_count = trimmed.chars().filter(|c| *c == '-' || *c == '=').count();
        trimmed.contains("---")
            || trimmed.contains("===")
            || (trimmed.contains('|') && dash_or_eq_count >= 2)
    }

    /// Selects the index of the sticky column header row within a contiguous slice of table
    /// rows belonging to a single table block.
    ///
    /// Prefers the first non-separator row (typically row `0`, e.g. `| Tier | Cap | Fee |`),
    /// falling back to row `0` if every row is a separator.
    ///
    /// # Arguments
    /// * `rows` - Slice of normalized or raw table row strings for a single table block.
    ///
    /// # Panics
    /// Never.
    #[must_use]
    pub fn select_sticky_header_index(rows: &[&str]) -> Option<usize> {
        if rows.is_empty() {
            return None;
        }
        rows.iter()
            .position(|row| !Self::is_table_separator_row(row))
            .or(Some(0))
    }
}

/// Free-function alias for [`OryxTableChunker::is_tabular_line`].
///
/// # Panics
/// Never.
#[inline]
#[must_use]
pub fn is_tabular_line(line: &str) -> bool {
    OryxTableChunker::is_tabular_line(line)
}

/// Free-function alias for [`OryxTableChunker::normalize_table_row`].
///
/// # Panics
/// Never.
#[inline]
#[must_use]
pub fn normalize_table_row(line: &str) -> String {
    OryxTableChunker::normalize_table_row(line)
}

/// Free-function alias for [`OryxTableChunker::is_table_separator_row`].
///
/// # Panics
/// Never.
#[inline]
#[must_use]
pub fn is_table_separator_row(line: &str) -> bool {
    OryxTableChunker::is_table_separator_row(line)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_tabular_line_and_normalize_table_row() {
        assert!(is_tabular_line("| Tier | Cap | Fee |"));
        assert!(is_tabular_line("Gold\t$100k\t1.5%"));
        assert!(is_tabular_line("Silver   $50k   2.0%"));
        assert!(!is_tabular_line("Normal prose sentence with no columns."));

        assert_eq!(
            normalize_table_row("  |  Tier  |   Cap |  Fee | "),
            "| Tier | Cap | Fee |"
        );
        assert_eq!(
            normalize_table_row("Gold\t  $100k \t 1.5%"),
            "Gold\t$100k\t1.5%"
        );
        assert_eq!(
            normalize_table_row("Silver   $50k   2.0%"),
            "Silver | $50k | 2.0%"
        );
    }

    #[test]
    fn test_is_table_separator_row() {
        assert!(is_table_separator_row("|---|---|"));
        assert!(is_table_separator_row("| :--- | :---: | ---: |"));
        assert!(is_table_separator_row("---+---+---"));
        assert!(is_table_separator_row("|===|===|"));
        assert!(!is_table_separator_row("| Tier | Cap |"));
        assert!(!is_table_separator_row("| | |"));
        assert!(!is_table_separator_row(""));
    }

    #[test]
    fn test_select_sticky_header_index_skips_leading_border() {
        let rows = ["+---+---+", "| Tier | Fee |", "|---|---|", "| Gold | 1% |"];
        assert_eq!(OryxTableChunker::select_sticky_header_index(&rows), Some(1));

        let md_rows = ["| Tier | Fee |", "|---|---|", "| Gold | 1% |"];
        assert_eq!(
            OryxTableChunker::select_sticky_header_index(&md_rows),
            Some(0)
        );
        assert_eq!(OryxTableChunker::select_sticky_header_index(&[]), None);
    }
}
