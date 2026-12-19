//! Multi-format offline document extractors (`.csv`, `.tsv`, `.xlsx`, `.pptx`) and shared
//! hardened Office Open XML ZIP/XML guards.
//!
//! // ARCH: ARCHITECTURE.md §2.1, §3.1 — Provides deterministic, bounded, offline extraction for
//! // tabular and presentation files using existing `zip` (`8.6.0`) and `xml-rs` (`0.8.29`) crates
//! // with strict archive-entry caps, decompression-bomb, path-traversal, DTD/ENTITY/UTF-16,
//! // and running extracted-byte budget guards.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::{BufReader, Cursor, Read, Seek};
use std::path::Path;

use thiserror::Error;
use xml::reader::{EventReader, XmlEvent};
use zip::ZipArchive;

/// Maximum decompressed size allowed for any single Office Open XML entry (16 MiB).
pub const MAX_OFFICE_XML_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum cumulative decompressed bytes allowed across all XML parts inside one archive (64 MiB).
pub const MAX_TOTAL_ZIP_XML_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum number of archive entries allowed inside a single Office Open XML ZIP container.
pub const MAX_ARCHIVE_ENTRIES: usize = 2_000;
/// Maximum total extracted Markdown/text bytes emitted or buffered per document (20 MiB).
pub const MAX_TOTAL_EXTRACTED_BYTES: usize = 20 * 1024 * 1024;
/// Maximum number of worksheets extracted from a `.xlsx` workbook.
pub const MAX_XLSX_SHEETS: usize = 50;
/// Maximum number of slides extracted from a `.pptx` presentation.
pub const MAX_PPTX_SLIDES: usize = 200;
/// Maximum number of rows parsed per CSV/TSV file or `.xlsx` worksheet.
pub const MAX_TABLE_ROWS_PER_SHEET: usize = 5_000;
/// Maximum number of columns parsed per table row.
pub const MAX_TABLE_COLS: usize = 100;
/// Number of data rows grouped per logical page for CSV/TSV extraction.
const CSV_ROWS_PER_PAGE: usize = 200;

/// Errors returned during offline multi-format document extraction.
#[derive(Debug, Error)]
pub enum ExtractError {
    /// Document structure, extension, or content is invalid or empty.
    #[error("invalid format for '{path}': {reason}")]
    InvalidFormat { path: String, reason: String },
    /// Input, archive entry, sheet/slide count, row/col count, or extracted text exceeded bounds.
    #[error("extraction limit exceeded for '{path}': {reason}")]
    LimitExceeded { path: String, reason: String },
    /// ZIP archive container failure.
    #[error("zip container error for '{path}': {reason}")]
    Zip { path: String, reason: String },
    /// XML parsing or disallowed entity/DTD/UTF-16 error.
    #[error("xml parse error for '{path}': {reason}")]
    Xml { path: String, reason: String },
    /// UTF-8 decoding or binary NUL error.
    #[error("utf-8 decoding error for '{path}': {reason}")]
    Utf8 { path: String, reason: String },
}

/// Returns `true` when `bytes` begins with a non-empty local ZIP file header (`PK\x03\x04`).
#[must_use]
pub(crate) fn has_zip_magic(bytes: &[u8]) -> bool {
    bytes.starts_with(b"PK\x03\x04")
}

/// Validates and normalizes an archive-relative path, rejecting traversal (`..`), backslashes,
/// NUL bytes, and leading slashes.
///
/// # Arguments
/// * `raw` - Raw ZIP member name or relationship target.
/// * `display_path` - Human-readable source path used for error diagnostics.
///
/// # Errors
/// Returns [`ExtractError::InvalidFormat`] if the path is empty or contains unsafe segments.
///
/// # Panics
/// Never.
pub fn normalize_archive_path(raw: &str, display_path: &str) -> Result<String, ExtractError> {
    if raw.is_empty() || raw.contains('\0') || raw.contains('\\') || raw.starts_with('/') {
        return Err(ExtractError::InvalidFormat {
            path: display_path.to_string(),
            reason: format!("unsafe archive entry path '{raw}'"),
        });
    }

    let mut clean_parts: Vec<&str> = Vec::new();
    for part in raw.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                return Err(ExtractError::InvalidFormat {
                    path: display_path.to_string(),
                    reason: format!("path traversal '..' in archive entry '{raw}'"),
                });
            }
            seg => clean_parts.push(seg),
        }
    }

    if clean_parts.is_empty() {
        return Err(ExtractError::InvalidFormat {
            path: display_path.to_string(),
            reason: format!("empty normalized archive path for '{raw}'"),
        });
    }

    Ok(clean_parts.join("/"))
}

/// Validates ZIP container entry count (`<= MAX_ARCHIVE_ENTRIES`) and archive entry paths in a
/// single pass, returning a `HashSet<String>` for `O(1)` membership lookups.
///
/// # Errors
/// Returns [`ExtractError::LimitExceeded`] if entry count exceeds [`MAX_ARCHIVE_ENTRIES`], or
/// [`ExtractError::InvalidFormat`] if any entry contains unsafe path traversal/backslash segments.
///
/// # Panics
/// Never.
pub(crate) fn validate_zip_container<R: Read + Seek>(
    archive: &ZipArchive<R>,
    display_path: &str,
) -> Result<HashSet<String>, ExtractError> {
    if archive.len() > MAX_ARCHIVE_ENTRIES {
        return Err(ExtractError::LimitExceeded {
            path: display_path.to_string(),
            reason: format!(
                "archive contains {} entries, exceeding limit of {MAX_ARCHIVE_ENTRIES}",
                archive.len()
            ),
        });
    }
    let mut entry_set = HashSet::with_capacity(archive.len());
    for (idx, entry_name) in archive.file_names().enumerate() {
        if idx >= MAX_ARCHIVE_ENTRIES {
            return Err(ExtractError::LimitExceeded {
                path: display_path.to_string(),
                reason: format!("archive entry iteration exceeded limit of {MAX_ARCHIVE_ENTRIES}"),
            });
        }
        normalize_archive_path(entry_name, display_path)?;
        entry_set.insert(entry_name.to_string());
    }
    Ok(entry_set)
}

/// Resolves an OOXML relationship `Target` relative to `base_dir` (e.g. `"xl"` or `"ppt/slides"`),
/// allowing standard OOXML root-relative targets such as `"/xl/worksheets/sheet1.xml"` while
/// strictly blocking `..` traversal or backslashes.
fn resolve_ooxml_target(
    base_dir: &str,
    target: &str,
    display_path: &str,
) -> Result<String, ExtractError> {
    if target.contains('\0') || target.contains('\\') || target.contains("..") {
        return Err(ExtractError::InvalidFormat {
            path: display_path.to_string(),
            reason: format!("unsafe OOXML relationship target '{target}'"),
        });
    }
    let candidate = if let Some(stripped) = target.strip_prefix('/') {
        stripped.to_string()
    } else if base_dir.is_empty() {
        target.to_string()
    } else {
        format!("{base_dir}/{target}")
    };
    normalize_archive_path(&candidate, display_path)
}

fn validate_safe_xml_bytes(
    bytes: &[u8],
    entry_name: &str,
    display_path: &str,
) -> Result<(), ExtractError> {
    // Reject UTF-16LE/BE BOMs that could otherwise bypass ASCII `<!ENTITY`/`<!DOCTYPE` checks.
    if bytes.starts_with(&[0xFF, 0xFE]) || bytes.starts_with(&[0xFE, 0xFF]) {
        return Err(ExtractError::Xml {
            path: display_path.to_string(),
            reason: format!("UTF-16 encoded XML in '{entry_name}' is not supported"),
        });
    }
    // Note: xml-rs 0.8.29 expands internal <!ENTITY> definitions up to 1 MiB / depth 10 inside
    // <!DOCTYPE>, so reject both <!ENTITY and <!DOCTYPE declarations upfront.
    if contains_ascii_ci(bytes, b"<!entity") || contains_ascii_ci(bytes, b"<!doctype") {
        return Err(ExtractError::Xml {
            path: display_path.to_string(),
            reason: format!("disallowed <!DOCTYPE or <!ENTITY declaration in '{entry_name}'"),
        });
    }
    Ok(())
}

fn contains_ascii_ci(haystack: &[u8], needle_lower: &[u8]) -> bool {
    if haystack.len() < needle_lower.len() {
        return false;
    }
    haystack
        .windows(needle_lower.len())
        .any(|w| w.eq_ignore_ascii_case(needle_lower))
}

fn charge_extracted_bytes(
    budget: &mut usize,
    add_bytes: usize,
    display_path: &str,
) -> Result<(), ExtractError> {
    *budget = budget.saturating_add(add_bytes);
    if *budget > MAX_TOTAL_EXTRACTED_BYTES {
        return Err(ExtractError::LimitExceeded {
            path: display_path.to_string(),
            reason: format!(
                "extracted text size exceeds maximum limit of {MAX_TOTAL_EXTRACTED_BYTES} bytes"
            ),
        });
    }
    Ok(())
}

/// Reads a single ZIP XML entry using `.take(max_bytes + 1)` without trusting header `size()`.
///
/// Updates `total_read` cumulatively and rejects decompression bombs, oversized archives,
/// UTF-16 BOMs, and `<!DOCTYPE` / `<!ENTITY` declarations.
///
/// # Arguments
/// * `archive` - Opened ZIP archive.
/// * `name` - Entry path inside the ZIP archive.
/// * `max_bytes` - Per-entry uncompressed byte cap.
/// * `total_read` - Cumulative uncompressed byte counter across entries in this archive.
/// * `display_path` - Source path for error diagnostics.
///
/// # Errors
/// Returns [`ExtractError`] on unsafe path, missing entry, decompression limit, or DTD/UTF-16.
///
/// # Panics
/// Never.
pub fn read_zip_entry_bounded<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    name: &str,
    max_bytes: u64,
    total_read: &mut u64,
    display_path: &str,
) -> Result<Vec<u8>, ExtractError> {
    let clean_name = normalize_archive_path(name, display_path)?;
    let mut buf = Vec::new();
    {
        let entry = archive
            .by_name(&clean_name)
            .map_err(|e| ExtractError::Zip {
                path: display_path.to_string(),
                reason: format!("missing or unreadable entry '{clean_name}': {e}"),
            })?;
        entry
            .take(max_bytes.saturating_add(1))
            .read_to_end(&mut buf)
            .map_err(|e| ExtractError::Zip {
                path: display_path.to_string(),
                reason: format!("failed reading entry '{clean_name}': {e}"),
            })?;
    }

    let entry_len = u64::try_from(buf.len()).unwrap_or(u64::MAX);
    if entry_len > max_bytes {
        return Err(ExtractError::LimitExceeded {
            path: display_path.to_string(),
            reason: format!(
                "decompressed '{clean_name}' exceeds maximum allowed size of {max_bytes} bytes (potential zip bomb)"
            ),
        });
    }

    *total_read = total_read.saturating_add(entry_len);
    if *total_read > MAX_TOTAL_ZIP_XML_BYTES {
        return Err(ExtractError::LimitExceeded {
            path: display_path.to_string(),
            reason: format!(
                "cumulative decompressed XML size exceeds maximum allowed limit of {MAX_TOTAL_ZIP_XML_BYTES} bytes"
            ),
        });
    }

    validate_safe_xml_bytes(&buf, &clean_name, display_path)?;
    Ok(buf)
}

/// Extracts Markdown pipe table pages from RFC-4180 `.csv` or `.tsv` UTF-8 bytes.
///
/// Escapes literal `|` inside cells as `\|`, collapses internal line breaks, repeats the header
/// row + Markdown separator across ~200-row pages so [`crate::utils::chunker::OryxTableChunker`]
/// keeps column headers sticky across chunk splits, and prefixes `# Table: <basename>`.
///
/// # Arguments
/// * `bytes` - Raw CSV/TSV file bytes.
/// * `delimiter` - Column separator (`','` for CSV, `'\t'` for TSV).
/// * `display_path` - Display filename or path used for headings and diagnostics.
///
/// # Errors
/// Returns [`ExtractError`] on invalid UTF-8, NUL bytes, empty tables, or row/col/byte limit overflow.
///
/// # Panics
/// Never.
pub fn extract_csv_or_tsv_pages(
    bytes: &[u8],
    delimiter: char,
    display_path: &str,
) -> Result<Vec<String>, ExtractError> {
    if bytes.is_empty() {
        return Err(ExtractError::InvalidFormat {
            path: display_path.to_string(),
            reason: "delimited table is empty".to_string(),
        });
    }
    if bytes.contains(&0) {
        return Err(ExtractError::Utf8 {
            path: display_path.to_string(),
            reason: "binary NUL byte detected in delimited table".to_string(),
        });
    }

    let text = std::str::from_utf8(bytes).map_err(|e| ExtractError::Utf8 {
        path: display_path.to_string(),
        reason: format!("invalid UTF-8: {e}"),
    })?;
    let trimmed_bom = text.trim_start_matches('\u{FEFF}');
    let mut raw_cell_bytes = 0usize;
    let rows = parse_rfc4180_rows(trimmed_bom, delimiter, display_path, &mut raw_cell_bytes)?;
    if rows.is_empty() {
        return Err(ExtractError::InvalidFormat {
            path: display_path.to_string(),
            reason: "delimited table contains no non-empty rows".to_string(),
        });
    }

    let basename = Path::new(display_path)
        .file_name()
        .and_then(|s| s.to_str())
        .map(collapse_whitespace)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| collapse_whitespace(display_path));
    let heading = format!("# Table: {basename}");
    let mut emitted_bytes = 0usize;
    format_table_pages(
        &heading,
        &rows,
        CSV_ROWS_PER_PAGE,
        display_path,
        &mut emitted_bytes,
    )
}

fn parse_rfc4180_rows(
    input: &str,
    delimiter: char,
    display_path: &str,
    extracted_bytes: &mut usize,
) -> Result<Vec<Vec<String>>, ExtractError> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut current_row: Vec<String> = Vec::new();
    let mut current_cell = String::new();
    let mut in_quotes = false;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    current_cell.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                current_cell.push(ch);
            }
            continue;
        }

        if ch == '"' && current_cell.trim().is_empty() {
            current_cell.clear();
            in_quotes = true;
        } else if ch == delimiter {
            push_cleaned_cell(
                &mut current_row,
                &current_cell,
                display_path,
                extracted_bytes,
            )?;
            current_cell.clear();
        } else if ch == '\r' || ch == '\n' {
            if ch == '\r' && chars.peek() == Some(&'\n') {
                chars.next();
            }
            push_cleaned_cell(
                &mut current_row,
                &current_cell,
                display_path,
                extracted_bytes,
            )?;
            current_cell.clear();
            push_non_empty_row(&mut rows, &mut current_row, display_path)?;
        } else {
            current_cell.push(ch);
        }
    }

    if !current_cell.is_empty() || !current_row.is_empty() {
        push_cleaned_cell(
            &mut current_row,
            &current_cell,
            display_path,
            extracted_bytes,
        )?;
        push_non_empty_row(&mut rows, &mut current_row, display_path)?;
    }

    Ok(rows)
}

fn push_cleaned_cell(
    current_row: &mut Vec<String>,
    raw_cell: &str,
    display_path: &str,
    extracted_bytes: &mut usize,
) -> Result<(), ExtractError> {
    if current_row.len() >= MAX_TABLE_COLS {
        return Err(ExtractError::LimitExceeded {
            path: display_path.to_string(),
            reason: format!("table row exceeds maximum of {MAX_TABLE_COLS} columns"),
        });
    }
    let cleaned = clean_table_cell(raw_cell);
    charge_extracted_bytes(extracted_bytes, cleaned.len(), display_path)?;
    current_row.push(cleaned);
    Ok(())
}

fn push_non_empty_row(
    rows: &mut Vec<Vec<String>>,
    current_row: &mut Vec<String>,
    display_path: &str,
) -> Result<(), ExtractError> {
    if current_row.len() > MAX_TABLE_COLS {
        return Err(ExtractError::LimitExceeded {
            path: display_path.to_string(),
            reason: format!("table row exceeds maximum of {MAX_TABLE_COLS} columns"),
        });
    }
    let has_content = current_row.iter().any(|c| !c.is_empty());
    let row = std::mem::take(current_row);
    if has_content {
        if rows.len() >= MAX_TABLE_ROWS_PER_SHEET {
            return Err(ExtractError::LimitExceeded {
                path: display_path.to_string(),
                reason: format!("table exceeds maximum of {MAX_TABLE_ROWS_PER_SHEET} rows"),
            });
        }
        rows.push(row);
    }
    Ok(())
}

fn collapse_whitespace(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn clean_table_cell(raw: &str) -> String {
    collapse_whitespace(raw).replace('|', r"\|")
}

fn format_table_pages(
    heading: &str,
    rows: &[Vec<String>],
    rows_per_page: usize,
    display_path: &str,
    emitted_bytes: &mut usize,
) -> Result<Vec<String>, ExtractError> {
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let col_count = rows
        .iter()
        .map(Vec::len)
        .max()
        .unwrap_or(1)
        .clamp(1, MAX_TABLE_COLS);
    let header_line = format_pipe_row(&rows[0], col_count);
    let sep_line = format_pipe_separator(col_count);

    if rows.len() == 1 {
        let single = format!("{heading}\n{header_line}");
        charge_extracted_bytes(emitted_bytes, single.len(), display_path)?;
        return Ok(vec![single]);
    }

    let data_rows = &rows[1..];
    let step = rows_per_page.max(1);
    let mut pages = Vec::new();

    for chunk in data_rows.chunks(step) {
        let mut lines = Vec::with_capacity(chunk.len() + 3);
        lines.push(heading.to_string());
        lines.push(header_line.clone());
        lines.push(sep_line.clone());
        for row in chunk {
            lines.push(format_pipe_row(row, col_count));
        }
        let page = lines.join("\n");
        charge_extracted_bytes(emitted_bytes, page.len(), display_path)?;
        pages.push(page);
    }
    Ok(pages)
}

fn format_pipe_row(cells: &[String], col_count: usize) -> String {
    let padded: Vec<&str> = (0..col_count)
        .map(|i| cells.get(i).map_or("", String::as_str))
        .collect();
    format!("| {} |", padded.join(" | "))
}

fn format_pipe_separator(col_count: usize) -> String {
    let dashes = vec!["---"; col_count.max(1)];
    format!("| {} |", dashes.join(" | "))
}

/// Extracts non-empty worksheets as Markdown pipe-table pages from `.xlsx` bytes.
///
/// Resolves `xl/sharedStrings.xml`, maps workbook tabs cleanly in sheet order via
/// `xl/workbook.xml` + `xl/_rels/workbook.xml.rels` (with safe fallback to `xl/worksheets/sheet*.xml`),
/// deduplicates duplicate sheet targets, reconstructs sparse column coordinates (`A1`, `C1`, `AA1`),
/// enforces running cross-sheet memory/output budgets, and prefixes each sheet with
/// `# Sheet: <sheet_name>`.
///
/// # Arguments
/// * `bytes` - Raw `.xlsx` ZIP archive bytes.
/// * `display_path` - Display filename or path for error diagnostics.
///
/// # Errors
/// Returns [`ExtractError`] on invalid ZIP/XML, zip bomb, path traversal, or empty workbook.
///
/// # Panics
/// Never.
pub fn extract_xlsx_pages(bytes: &[u8], display_path: &str) -> Result<Vec<String>, ExtractError> {
    if !has_zip_magic(bytes) {
        return Err(ExtractError::Zip {
            path: display_path.to_string(),
            reason: "invalid xlsx magic bytes (expected PK ZIP header)".to_string(),
        });
    }
    let mut archive = ZipArchive::new(Cursor::new(bytes)).map_err(|e| ExtractError::Zip {
        path: display_path.to_string(),
        reason: format!("invalid xlsx zip archive: {e}"),
    })?;
    let entry_set = validate_zip_container(&archive, display_path)?;

    let mut total_xml_bytes = 0u64;
    let shared_strings = if entry_set.contains("xl/sharedStrings.xml") {
        let ss_bytes = read_zip_entry_bounded(
            &mut archive,
            "xl/sharedStrings.xml",
            MAX_OFFICE_XML_BYTES,
            &mut total_xml_bytes,
            display_path,
        )?;
        parse_xlsx_shared_strings(&ss_bytes, display_path)?
    } else {
        Vec::new()
    };

    let sheet_targets =
        resolve_xlsx_sheet_targets(&mut archive, &entry_set, &mut total_xml_bytes, display_path)?;
    if sheet_targets.is_empty() {
        return Err(ExtractError::InvalidFormat {
            path: display_path.to_string(),
            reason: "xlsx workbook contains no worksheets".to_string(),
        });
    }
    if sheet_targets.len() > MAX_XLSX_SHEETS {
        return Err(ExtractError::LimitExceeded {
            path: display_path.to_string(),
            reason: format!(
                "xlsx workbook has {} sheets, exceeding limit of {MAX_XLSX_SHEETS}",
                sheet_targets.len()
            ),
        });
    }

    let mut pages = Vec::new();
    let mut seen_sheet_paths = HashSet::new();
    let mut parsed_cell_bytes = 0usize;
    let mut emitted_bytes = 0usize;

    for (sheet_name, entry_path) in sheet_targets {
        // FIX: G7 (M3) — Skip duplicate `<sheet>` entries pointing to the same worksheet XML.
        if !seen_sheet_paths.insert(entry_path.clone()) {
            continue;
        }
        let sheet_bytes = read_zip_entry_bounded(
            &mut archive,
            &entry_path,
            MAX_OFFICE_XML_BYTES,
            &mut total_xml_bytes,
            display_path,
        )?;
        let rows = parse_xlsx_worksheet(
            &sheet_bytes,
            &shared_strings,
            display_path,
            &mut parsed_cell_bytes,
        )?;
        if rows.is_empty() {
            continue;
        }
        let clean_sheet_name = collapse_whitespace(&sheet_name);
        let heading = format!("# Sheet: {clean_sheet_name}");
        let mut sheet_pages = format_table_pages(
            &heading,
            &rows,
            MAX_TABLE_ROWS_PER_SHEET,
            display_path,
            &mut emitted_bytes,
        )?;
        pages.append(&mut sheet_pages);
    }

    if pages.is_empty() {
        return Err(ExtractError::InvalidFormat {
            path: display_path.to_string(),
            reason: "xlsx workbook contains no non-empty cells".to_string(),
        });
    }
    Ok(pages)
}

#[derive(Debug, Clone)]
struct OoxmlRelationship {
    target: String,
    rel_type: String,
}

fn parse_xlsx_shared_strings(
    xml_bytes: &[u8],
    display_path: &str,
) -> Result<Vec<String>, ExtractError> {
    let reader = EventReader::new(BufReader::new(Cursor::new(xml_bytes)));
    let mut strings = Vec::new();
    let mut current_si = String::new();
    let mut in_si = false;
    let mut in_t = false;
    let mut rph_depth = 0usize;

    for event in reader {
        match event {
            Ok(XmlEvent::StartElement { name, .. }) => match name.local_name.as_str() {
                "si" => {
                    in_si = true;
                    current_si.clear();
                }
                "rPh" if in_si => rph_depth += 1,
                "t" if in_si && rph_depth == 0 => in_t = true,
                _ => {}
            },
            Ok(XmlEvent::EndElement { name }) => match name.local_name.as_str() {
                "si" => {
                    in_si = false;
                    in_t = false;
                    rph_depth = 0;
                    strings.push(std::mem::take(&mut current_si));
                }
                "rPh" if rph_depth > 0 => rph_depth -= 1,
                "t" => in_t = false,
                _ => {}
            },
            Ok(XmlEvent::Characters(text) | XmlEvent::Whitespace(text))
                if in_si && in_t && rph_depth == 0 =>
            {
                current_si.push_str(&text);
            }
            Err(e) => {
                return Err(ExtractError::Xml {
                    path: display_path.to_string(),
                    reason: format!("sharedStrings.xml parse error: {e}"),
                });
            }
            _ => {}
        }
    }

    Ok(strings)
}

fn resolve_xlsx_sheet_targets<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    entry_set: &HashSet<String>,
    total_xml_bytes: &mut u64,
    display_path: &str,
) -> Result<Vec<(String, String)>, ExtractError> {
    if entry_set.contains("xl/workbook.xml") && entry_set.contains("xl/_rels/workbook.xml.rels") {
        let rels_bytes = read_zip_entry_bounded(
            archive,
            "xl/_rels/workbook.xml.rels",
            MAX_OFFICE_XML_BYTES,
            total_xml_bytes,
            display_path,
        )?;
        let wb_bytes = read_zip_entry_bounded(
            archive,
            "xl/workbook.xml",
            MAX_OFFICE_XML_BYTES,
            total_xml_bytes,
            display_path,
        )?;
        let rel_map = parse_ooxml_relationships(&rels_bytes, display_path)?;
        let sheets = parse_workbook_sheets(&wb_bytes, display_path)?;
        let mut resolved = Vec::with_capacity(sheets.len());
        for (name, rid) in sheets {
            if let Some(rel) = rel_map.get(&rid) {
                let path = resolve_ooxml_target("xl", &rel.target, display_path)?;
                if entry_set.contains(&path) {
                    resolved.push((name, path));
                }
            }
        }
        if !resolved.is_empty() {
            return Ok(resolved);
        }
    }

    let mut fallback: Vec<(u32, String)> = entry_set
        .iter()
        .filter_map(|name| {
            let num = parse_numbered_xml_suffix(name, "xl/worksheets/sheet", ".xml")?;
            Some((num, name.clone()))
        })
        .collect();
    fallback.sort_by_key(|(num, _)| *num);
    Ok(fallback
        .into_iter()
        .map(|(num, path)| (format!("Sheet{num}"), path))
        .collect())
}

fn parse_ooxml_relationships(
    xml_bytes: &[u8],
    display_path: &str,
) -> Result<HashMap<String, OoxmlRelationship>, ExtractError> {
    let reader = EventReader::new(BufReader::new(Cursor::new(xml_bytes)));
    let mut map = HashMap::new();
    for event in reader {
        match event {
            Ok(XmlEvent::StartElement {
                name, attributes, ..
            }) if name.local_name == "Relationship" => {
                let is_external = attributes.iter().any(|a| {
                    a.name.local_name == "TargetMode" && a.value.eq_ignore_ascii_case("external")
                });
                if is_external {
                    continue;
                }
                let id = attributes
                    .iter()
                    .find(|a| a.name.local_name == "Id")
                    .map(|a| a.value.clone());
                let target = attributes
                    .iter()
                    .find(|a| a.name.local_name == "Target")
                    .map(|a| a.value.clone());
                let rel_type = attributes
                    .iter()
                    .find(|a| a.name.local_name == "Type")
                    .map(|a| a.value.clone())
                    .unwrap_or_default();
                if let (Some(k), Some(v)) = (id, target) {
                    map.insert(
                        k,
                        OoxmlRelationship {
                            target: v,
                            rel_type,
                        },
                    );
                }
            }
            Err(e) => {
                return Err(ExtractError::Xml {
                    path: display_path.to_string(),
                    reason: format!("relationships XML parse error: {e}"),
                });
            }
            _ => {}
        }
    }
    Ok(map)
}

fn parse_workbook_sheets(
    xml_bytes: &[u8],
    display_path: &str,
) -> Result<Vec<(String, String)>, ExtractError> {
    let reader = EventReader::new(BufReader::new(Cursor::new(xml_bytes)));
    let mut sheets = Vec::new();
    for event in reader {
        match event {
            Ok(XmlEvent::StartElement {
                name, attributes, ..
            }) if name.local_name == "sheet" => {
                let sheet_name = attributes
                    .iter()
                    .find(|a| a.name.local_name == "name")
                    .map_or_else(|| format!("Sheet{}", sheets.len() + 1), |a| a.value.clone());
                let rid = attributes
                    .iter()
                    .find(|a| a.name.local_name == "id")
                    .map(|a| a.value.clone());
                if let Some(rel_id) = rid {
                    sheets.push((sheet_name, rel_id));
                }
            }
            Err(e) => {
                return Err(ExtractError::Xml {
                    path: display_path.to_string(),
                    reason: format!("workbook.xml parse error: {e}"),
                });
            }
            _ => {}
        }
    }
    Ok(sheets)
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum XlsxCellReadState {
    #[default]
    Outside,
    InValue,
    InInlineStr,
    InInlineText,
}

#[derive(Default)]
struct XlsxSheetParserState<'a> {
    shared_strings: &'a [String],
    display_path: &'a str,
    rows: Vec<Vec<String>>,
    current_row: Vec<String>,
    in_row: bool,
    in_cell: bool,
    cell_type: String,
    cell_col: Option<usize>,
    next_col: usize,
    read_state: XlsxCellReadState,
    inline_rph_depth: usize,
    cell_buf: String,
}

impl<'a> XlsxSheetParserState<'a> {
    fn new(shared_strings: &'a [String], display_path: &'a str) -> Self {
        Self {
            shared_strings,
            display_path,
            ..Default::default()
        }
    }

    fn handle_start(
        &mut self,
        local: &str,
        attributes: &[xml::attribute::OwnedAttribute],
    ) -> Result<(), ExtractError> {
        match local {
            "row" => {
                self.in_row = true;
                self.current_row.clear();
                self.next_col = 0;
            }
            "c" if self.in_row => {
                self.in_cell = true;
                self.cell_buf.clear();
                self.inline_rph_depth = 0;
                self.read_state = XlsxCellReadState::Outside;
                self.cell_type = attributes
                    .iter()
                    .find(|a| a.name.local_name == "t")
                    .map(|a| a.value.clone())
                    .unwrap_or_default();
                let r_attr = attributes.iter().find(|a| a.name.local_name == "r");
                self.cell_col = match r_attr {
                    Some(attr) => {
                        let parsed = parse_excel_col_index(&attr.value).ok_or_else(|| {
                            ExtractError::InvalidFormat {
                                path: self.display_path.to_string(),
                                reason: format!(
                                    "invalid worksheet cell coordinate '{}'",
                                    attr.value
                                ),
                            }
                        })?;
                        Some(parsed)
                    }
                    None => Some(self.next_col),
                };
            }
            "v" if self.in_cell && self.cell_type != "inlineStr" => {
                self.read_state = XlsxCellReadState::InValue;
            }
            "is" if self.in_cell && self.cell_type == "inlineStr" => {
                self.read_state = XlsxCellReadState::InInlineStr;
                self.inline_rph_depth = 0;
            }
            "rPh"
                if self.in_cell
                    && matches!(
                        self.read_state,
                        XlsxCellReadState::InInlineStr | XlsxCellReadState::InInlineText
                    ) =>
            {
                self.inline_rph_depth += 1;
            }
            "t" if self.in_cell
                && self.read_state == XlsxCellReadState::InInlineStr
                && self.inline_rph_depth == 0 =>
            {
                self.read_state = XlsxCellReadState::InInlineText;
            }
            _ => {}
        }
        Ok(())
    }

    fn handle_end(&mut self, local: &str, parsed_bytes: &mut usize) -> Result<(), ExtractError> {
        match local {
            "row" if self.in_row => {
                self.in_row = false;
                push_non_empty_row(&mut self.rows, &mut self.current_row, self.display_path)?;
            }
            "c" if self.in_cell => {
                self.in_cell = false;
                self.read_state = XlsxCellReadState::Outside;
                self.inline_rph_depth = 0;
                if let Some(col_idx) = self.cell_col {
                    // FIX: G7 (M2) — Advance `next_col` even past `MAX_TABLE_COLS` so trailing
                    // coordinate-less cells never wrap around to overwrite column 0.
                    self.next_col = col_idx.saturating_add(1);
                    if col_idx < MAX_TABLE_COLS {
                        let resolved = resolve_xlsx_cell_ref(
                            &self.cell_type,
                            &self.cell_buf,
                            self.shared_strings,
                        );
                        // FIX: G7 (C1) — Charge against running budget BEFORE cloning/pushing.
                        charge_extracted_bytes(parsed_bytes, resolved.len(), self.display_path)?;
                        let cleaned = clean_table_cell(resolved.as_ref());
                        if self.current_row.len() <= col_idx {
                            self.current_row.resize(col_idx + 1, String::new());
                        }
                        self.current_row[col_idx] = cleaned;
                    }
                }
                self.cell_buf.clear();
                self.cell_type.clear();
            }
            "v" if self.read_state == XlsxCellReadState::InValue => {
                self.read_state = XlsxCellReadState::Outside;
            }
            "rPh" if self.inline_rph_depth > 0 => self.inline_rph_depth -= 1,
            "t" if self.read_state == XlsxCellReadState::InInlineText => {
                self.read_state = XlsxCellReadState::InInlineStr;
            }
            "is" if matches!(
                self.read_state,
                XlsxCellReadState::InInlineStr | XlsxCellReadState::InInlineText
            ) =>
            {
                self.read_state = XlsxCellReadState::Outside;
                self.inline_rph_depth = 0;
            }
            _ => {}
        }
        Ok(())
    }
}

fn parse_xlsx_worksheet(
    xml_bytes: &[u8],
    shared_strings: &[String],
    display_path: &str,
    parsed_bytes: &mut usize,
) -> Result<Vec<Vec<String>>, ExtractError> {
    let reader = EventReader::new(BufReader::new(Cursor::new(xml_bytes)));
    let mut state = XlsxSheetParserState::new(shared_strings, display_path);

    for event in reader {
        match event {
            Ok(XmlEvent::StartElement {
                name, attributes, ..
            }) => state.handle_start(name.local_name.as_str(), &attributes)?,
            Ok(XmlEvent::EndElement { name }) => {
                state.handle_end(name.local_name.as_str(), parsed_bytes)?;
            }
            Ok(XmlEvent::Characters(text) | XmlEvent::Whitespace(text))
                if state.in_cell
                    && matches!(
                        state.read_state,
                        XlsxCellReadState::InValue | XlsxCellReadState::InInlineText
                    )
                    && state.inline_rph_depth == 0 =>
            {
                if state.cell_buf.len().saturating_add(text.len()) > MAX_TOTAL_EXTRACTED_BYTES {
                    return Err(ExtractError::LimitExceeded {
                        path: display_path.to_string(),
                        reason: format!(
                            "cell buffer exceeded maximum extracted limit of {MAX_TOTAL_EXTRACTED_BYTES} bytes"
                        ),
                    });
                }
                state.cell_buf.push_str(&text);
            }
            Err(e) => {
                return Err(ExtractError::Xml {
                    path: display_path.to_string(),
                    reason: format!("worksheet XML parse error: {e}"),
                });
            }
            _ => {}
        }
    }

    Ok(state.rows)
}

fn parse_excel_col_index(coord: &str) -> Option<usize> {
    let mut col = 0usize;
    let mut saw_letter = false;
    for ch in coord.chars() {
        if ch.is_ascii_alphabetic() {
            saw_letter = true;
            let digit = (ch.to_ascii_uppercase() as usize).checked_sub('A' as usize)? + 1;
            col = col.checked_mul(26)?.checked_add(digit)?;
        } else {
            break;
        }
    }
    if saw_letter {
        col.checked_sub(1)
    } else {
        None
    }
}

fn resolve_xlsx_cell_ref<'a>(
    cell_type: &str,
    raw_val: &'a str,
    shared_strings: &'a [String],
) -> Cow<'a, str> {
    match cell_type {
        "s" => raw_val
            .trim()
            .parse::<usize>()
            .ok()
            .and_then(|idx| shared_strings.get(idx))
            .map_or(Cow::Borrowed(""), |s| Cow::Borrowed(s.as_str())),
        "b" => {
            let trimmed = raw_val.trim();
            if trimmed.is_empty() {
                Cow::Borrowed("")
            } else if trimmed == "1" {
                Cow::Borrowed("TRUE")
            } else {
                Cow::Borrowed("FALSE")
            }
        }
        _ => Cow::Borrowed(raw_val),
    }
}

/// Extracts slides and speaker notes as per-slide pages from `.pptx` bytes.
///
/// Sorts `ppt/slides/slide<N>.xml` numerically (`slide1`, `slide2`, ..., `slide10`), captures
/// slide title placeholders for `# Slide <N>: <title>`, preserves `<a:tbl>` tables as Markdown
/// pipe rows, appends matching speaker notes under `Notes:`, and enforces running memory/output
/// bounds.
///
/// # Arguments
/// * `bytes` - Raw `.pptx` ZIP archive bytes.
/// * `display_path` - Display filename or path for error diagnostics.
///
/// # Errors
/// Returns [`ExtractError`] on invalid ZIP/XML, zip bomb, path traversal, or empty presentation.
///
/// # Panics
/// Never.
pub fn extract_pptx_pages(bytes: &[u8], display_path: &str) -> Result<Vec<String>, ExtractError> {
    if !has_zip_magic(bytes) {
        return Err(ExtractError::Zip {
            path: display_path.to_string(),
            reason: "invalid pptx magic bytes (expected PK ZIP header)".to_string(),
        });
    }
    let mut archive = ZipArchive::new(Cursor::new(bytes)).map_err(|e| ExtractError::Zip {
        path: display_path.to_string(),
        reason: format!("invalid pptx zip archive: {e}"),
    })?;
    let entry_set = validate_zip_container(&archive, display_path)?;

    let mut slide_entries: Vec<(u32, String)> = entry_set
        .iter()
        .filter_map(|name| {
            let num = parse_numbered_xml_suffix(name, "ppt/slides/slide", ".xml")?;
            Some((num, name.clone()))
        })
        .collect();
    slide_entries.sort_by_key(|(num, _)| *num);

    if slide_entries.is_empty() {
        return Err(ExtractError::InvalidFormat {
            path: display_path.to_string(),
            reason: "pptx archive contains no slides".to_string(),
        });
    }
    if slide_entries.len() > MAX_PPTX_SLIDES {
        return Err(ExtractError::LimitExceeded {
            path: display_path.to_string(),
            reason: format!(
                "pptx presentation has {} slides, exceeding limit of {MAX_PPTX_SLIDES}",
                slide_entries.len()
            ),
        });
    }

    let mut total_xml_bytes = 0u64;
    let mut parsed_bytes = 0usize;
    let mut emitted_bytes = 0usize;
    let mut pages = Vec::new();

    for (slide_num, slide_path) in slide_entries {
        let slide_bytes = read_zip_entry_bounded(
            &mut archive,
            &slide_path,
            MAX_OFFICE_XML_BYTES,
            &mut total_xml_bytes,
            display_path,
        )?;
        let parsed = parse_pptx_slide_xml(&slide_bytes, display_path, &mut parsed_bytes)?;
        let notes = resolve_slide_notes(
            &mut archive,
            &entry_set,
            slide_num,
            &mut total_xml_bytes,
            &mut parsed_bytes,
            display_path,
        )?;
        if parsed.title.is_none()
            && parsed.body_lines.is_empty()
            && parsed.tables.is_empty()
            && notes.is_empty()
        {
            continue;
        }

        let page = format_pptx_slide_page(slide_num, parsed, &notes);
        charge_extracted_bytes(&mut emitted_bytes, page.len(), display_path)?;
        pages.push(page);
    }

    if pages.is_empty() {
        return Err(ExtractError::InvalidFormat {
            path: display_path.to_string(),
            reason: "pptx presentation contains no extractable slide text".to_string(),
        });
    }
    Ok(pages)
}

fn format_pptx_slide_page(slide_num: u32, parsed: PptxSlideContent, notes: &[String]) -> String {
    let heading = match parsed.title.as_deref() {
        Some(t) => format!("# Slide {slide_num}: {}", collapse_whitespace(t)),
        None => format!("# Slide {slide_num}"),
    };
    let mut sections = vec![heading];
    if !parsed.body_lines.is_empty() {
        sections.push(parsed.body_lines.join("\n"));
    }
    for tbl in parsed.tables {
        if let Some(first) = tbl.first() {
            let cols = tbl
                .iter()
                .map(Vec::len)
                .max()
                .unwrap_or(1)
                .clamp(1, MAX_TABLE_COLS);
            let mut tbl_lines = vec![format_pipe_row(first, cols)];
            if tbl.len() > 1 {
                tbl_lines.push(format_pipe_separator(cols));
                for r in &tbl[1..] {
                    tbl_lines.push(format_pipe_row(r, cols));
                }
            }
            sections.push(tbl_lines.join("\n"));
        }
    }
    if !notes.is_empty() {
        sections.push(format!("Notes:\n{}", notes.join("\n")));
    }
    sections.join("\n")
}

#[derive(Default)]
struct PptxSlideContent {
    title: Option<String>,
    body_lines: Vec<String>,
    tables: Vec<Vec<Vec<String>>>,
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum PptxTextRunState {
    #[default]
    Outside,
    InParagraph,
    InText,
}

#[derive(Default)]
struct PptxXmlParserState {
    out: PptxSlideContent,
    sp_depth: usize,
    sp_is_title: bool,
    sp_paras: Vec<String>,
    tbl_depth: usize,
    current_table: Vec<Vec<String>>,
    current_row: Vec<String>,
    in_tc: bool,
    current_cell_paras: Vec<String>,
    text_state: PptxTextRunState,
    current_para: String,
}

impl PptxXmlParserState {
    fn handle_start(&mut self, local: &str, attributes: &[xml::attribute::OwnedAttribute]) {
        match local {
            "sp" => {
                self.sp_depth += 1;
                if self.sp_depth == 1 {
                    self.sp_is_title = false;
                    self.sp_paras.clear();
                }
            }
            "ph" if self.sp_depth > 0 => {
                if attributes.iter().any(|a| {
                    a.name.local_name == "type" && (a.value == "title" || a.value == "ctrTitle")
                }) {
                    self.sp_is_title = true;
                }
            }
            "tbl" => {
                self.tbl_depth += 1;
                if self.tbl_depth == 1 {
                    self.current_table.clear();
                }
            }
            "tr" if self.tbl_depth == 1 => self.current_row.clear(),
            "tc" if self.tbl_depth == 1 => {
                self.in_tc = true;
                self.current_cell_paras.clear();
            }
            "p" => {
                self.text_state = PptxTextRunState::InParagraph;
                self.current_para.clear();
            }
            "t" if self.text_state != PptxTextRunState::Outside => {
                self.text_state = PptxTextRunState::InText;
            }
            "br" if self.text_state != PptxTextRunState::Outside => self.current_para.push(' '),
            _ => {}
        }
    }

    fn handle_end(
        &mut self,
        local: &str,
        parsed_bytes: &mut usize,
        display_path: &str,
    ) -> Result<(), ExtractError> {
        match local {
            "t" if self.text_state == PptxTextRunState::InText => {
                self.text_state = PptxTextRunState::InParagraph;
            }
            "p" if self.text_state != PptxTextRunState::Outside => {
                self.text_state = PptxTextRunState::Outside;
                let line = collapse_whitespace(&self.current_para);
                if !line.is_empty() {
                    charge_extracted_bytes(parsed_bytes, line.len(), display_path)?;
                    if self.in_tc {
                        self.current_cell_paras.push(line);
                    } else if self.sp_depth > 0 {
                        self.sp_paras.push(line);
                    } else if self.tbl_depth == 0 {
                        self.out.body_lines.push(line);
                    }
                }
                self.current_para.clear();
            }
            "tc" if self.in_tc => {
                self.in_tc = false;
                if self.current_row.len() < MAX_TABLE_COLS {
                    self.current_row
                        .push(clean_table_cell(&self.current_cell_paras.join(" ")));
                }
                self.current_cell_paras.clear();
            }
            "tr" if self.tbl_depth == 1 => {
                if self.current_row.iter().any(|c| !c.is_empty())
                    && self.current_table.len() < MAX_TABLE_ROWS_PER_SHEET
                {
                    self.current_table
                        .push(std::mem::take(&mut self.current_row));
                } else {
                    self.current_row.clear();
                }
            }
            "tbl" if self.tbl_depth > 0 => {
                self.tbl_depth -= 1;
                if self.tbl_depth == 0 && !self.current_table.is_empty() {
                    self.out
                        .tables
                        .push(std::mem::take(&mut self.current_table));
                }
            }
            "sp" if self.sp_depth > 0 => {
                self.sp_depth -= 1;
                if self.sp_depth == 0 && !self.sp_paras.is_empty() {
                    if self.sp_is_title && self.out.title.is_none() {
                        self.out.title = Some(self.sp_paras.join(" "));
                    } else {
                        self.out.body_lines.append(&mut self.sp_paras);
                    }
                    self.sp_paras.clear();
                }
            }
            _ => {}
        }
        Ok(())
    }
}

fn parse_pptx_slide_xml(
    xml_bytes: &[u8],
    display_path: &str,
    parsed_bytes: &mut usize,
) -> Result<PptxSlideContent, ExtractError> {
    let reader = EventReader::new(BufReader::new(Cursor::new(xml_bytes)));
    let mut state = PptxXmlParserState::default();

    for event in reader {
        match event {
            Ok(XmlEvent::StartElement {
                name, attributes, ..
            }) => state.handle_start(name.local_name.as_str(), &attributes),
            Ok(XmlEvent::EndElement { name }) => {
                state.handle_end(name.local_name.as_str(), parsed_bytes, display_path)?;
            }
            Ok(XmlEvent::Characters(text) | XmlEvent::Whitespace(text))
                if state.text_state == PptxTextRunState::InText =>
            {
                if state.current_para.len().saturating_add(text.len()) > MAX_TOTAL_EXTRACTED_BYTES {
                    return Err(ExtractError::LimitExceeded {
                        path: display_path.to_string(),
                        reason: format!(
                            "slide paragraph exceeded maximum extracted limit of {MAX_TOTAL_EXTRACTED_BYTES} bytes"
                        ),
                    });
                }
                state.current_para.push_str(&text);
            }
            Err(e) => {
                return Err(ExtractError::Xml {
                    path: display_path.to_string(),
                    reason: format!("slide XML parse error: {e}"),
                });
            }
            _ => {}
        }
    }
    Ok(state.out)
}

fn resolve_slide_notes<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    entry_set: &HashSet<String>,
    slide_num: u32,
    total_xml_bytes: &mut u64,
    parsed_bytes: &mut usize,
    display_path: &str,
) -> Result<Vec<String>, ExtractError> {
    let rels_path = format!("ppt/slides/_rels/slide{slide_num}.xml.rels");
    let notes_path = if entry_set.contains(&rels_path) {
        let rels_bytes = read_zip_entry_bounded(
            archive,
            &rels_path,
            MAX_OFFICE_XML_BYTES,
            total_xml_bytes,
            display_path,
        )?;
        let rels = parse_ooxml_relationships(&rels_bytes, display_path)?;
        let from_rel = rels
            .values()
            .find(|rel| {
                rel.rel_type.to_ascii_lowercase().ends_with("notesslide")
                    || (rel.rel_type.is_empty() && rel.target.contains("notesSlides/"))
            })
            .and_then(|rel| resolve_notes_target(&rel.target, display_path).transpose())
            .transpose()?;
        from_rel.unwrap_or_else(|| format!("ppt/notesSlides/notesSlide{slide_num}.xml"))
    } else {
        format!("ppt/notesSlides/notesSlide{slide_num}.xml")
    };

    if !entry_set.contains(&notes_path) {
        return Ok(Vec::new());
    }
    let notes_bytes = read_zip_entry_bounded(
        archive,
        &notes_path,
        MAX_OFFICE_XML_BYTES,
        total_xml_bytes,
        display_path,
    )?;
    let parsed = parse_pptx_slide_xml(&notes_bytes, display_path, parsed_bytes)?;
    let mut out = Vec::new();
    if let Some(t) = parsed.title {
        if !t.is_empty() && !t.chars().all(|c| c.is_ascii_digit()) {
            out.push(t);
        }
    }
    for line in parsed.body_lines {
        if !line.chars().all(|c| c.is_ascii_digit()) {
            out.push(line);
        }
    }
    Ok(out)
}

fn resolve_notes_target(target: &str, display_path: &str) -> Result<Option<String>, ExtractError> {
    if target.contains('\0') || target.contains('\\') || target.contains("..") {
        if let Some(rest) = target.strip_prefix("../notesSlides/") {
            if !rest.contains("..") && !rest.contains('\\') && !rest.contains('\0') {
                let normalized =
                    normalize_archive_path(&format!("ppt/notesSlides/{rest}"), display_path)?;
                if normalized.starts_with("ppt/notesSlides/") {
                    return Ok(Some(normalized));
                }
            }
        }
        return Err(ExtractError::InvalidFormat {
            path: display_path.to_string(),
            reason: format!("unsafe notes relationship target '{target}'"),
        });
    }
    let candidate = if let Some(root_rel) = target.strip_prefix('/') {
        normalize_archive_path(root_rel, display_path)?
    } else {
        normalize_archive_path(&format!("ppt/slides/{target}"), display_path)?
    };
    if !candidate.starts_with("ppt/notesSlides/") {
        return Err(ExtractError::InvalidFormat {
            path: display_path.to_string(),
            reason: format!("notes relationship target escapes ppt/notesSlides/: '{target}'"),
        });
    }
    Ok(Some(candidate))
}

fn parse_numbered_xml_suffix(name: &str, prefix: &str, suffix: &str) -> Option<u32> {
    let middle = name.strip_prefix(prefix)?.strip_suffix(suffix)?;
    if middle.is_empty() || !middle.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    middle.parse::<u32>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use zip::write::SimpleFileOptions;
    use zip::{CompressionMethod, ZipWriter};

    fn zip_entries(
        entries: &[(&str, &[u8], CompressionMethod)],
    ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let mut buf = Cursor::new(Vec::new());
        {
            let mut writer = ZipWriter::new(&mut buf);
            for (name, data, method) in entries {
                let opts = SimpleFileOptions::default().compression_method(*method);
                writer.start_file(*name, opts)?;
                writer.write_all(data)?;
            }
            writer.finish()?;
        }
        Ok(buf.into_inner())
    }

    #[test]
    fn csv_and_tsv_rfc4180_pipe_table_extraction() -> Result<(), Box<dyn std::error::Error>> {
        let csv_bytes = "\u{FEFF}Metric,Notes,Amount\r\n\"ARR, Q3\",\"He said \"\"check\nline\"\" | verify\",\"$4,200,000\"\r\nBurn,Monthly,\"$180,000\"\r\n".as_bytes();
        let pages = extract_csv_or_tsv_pages(csv_bytes, ',', "kpis.csv")?;
        assert_eq!(pages.len(), 1);
        assert!(pages[0]
            .starts_with("# Table: kpis.csv\n| Metric | Notes | Amount |\n| --- | --- | --- |"));
        assert!(pages[0].contains("| ARR, Q3 | He said \"check line\" \\| verify | $4,200,000 |"));
        assert!(pages[0].contains("| Burn | Monthly | $180,000 |"));

        let tsv_bytes = b"Term\tCap\nSAFE\t$15M\n";
        let tsv_pages = extract_csv_or_tsv_pages(tsv_bytes, '\t', "terms.tsv")?;
        assert_eq!(tsv_pages.len(), 1);
        assert!(tsv_pages[0].contains("| Term | Cap |\n| --- | --- |\n| SAFE | $15M |"));
        Ok(())
    }

    #[test]
    fn xlsx_extracts_named_sheets_shared_strings_sparse_cols_and_guards_security(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let workbook = br#"<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="P&amp;L" sheetId="1" r:id="rId1"/>
    <sheet name="Cap Table" sheetId="2" r:id="rId2"/>
  </sheets>
</workbook>"#;
        let rels = br#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/>
</Relationships>"#;
        let shared = br#"<?xml version="1.0" encoding="UTF-8"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <si><t>Metric</t></si>
  <si><t>Q3 ARR</t><rPh sb="0" eb="2"><t>phonetic_ignore</t></rPh></si>
  <si><t>Holder</t></si>
</sst>"#;
        let sheet1 = br#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1"><c r="A1" t="s"><v>0</v></c><c r="C1" t="inlineStr"><is><t>Audited</t><rPh sb="0" eb="2"><t>skip_inline_rph</t></rPh></is></c></row>
    <row r="2"><c r="A2" t="s"><v>1</v></c><c r="B2"><v>4200000</v></c><c r="C2" t="b"><v>1</v></c><c r="D2" t="b"/></row>
  </sheetData>
</worksheet>"#;
        let sheet2 = br#"<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1"><c r="A1" t="s"><v>2</v></c><c r="B1" t="inlineStr"><is><t>Cap</t></is></c></row>
    <row r="2"><c r="A2" t="inlineStr"><is><t>Seed SAFE</t></is></c><c r="B2" t="inlineStr"><is><t>$15M</t></is></c></row>
  </sheetData>
</worksheet>"#;

        let xlsx = zip_entries(&[
            ("xl/workbook.xml", workbook, CompressionMethod::Stored),
            (
                "xl/_rels/workbook.xml.rels",
                rels,
                CompressionMethod::Stored,
            ),
            ("xl/sharedStrings.xml", shared, CompressionMethod::Stored),
            (
                "xl/worksheets/sheet1.xml",
                sheet1,
                CompressionMethod::Stored,
            ),
            (
                "xl/worksheets/sheet2.xml",
                sheet2,
                CompressionMethod::Stored,
            ),
        ])?;
        let pages = extract_xlsx_pages(&xlsx, "model.xlsx")?;
        assert_eq!(pages.len(), 2);
        assert!(pages[0].starts_with("# Sheet: P&L\n"));
        assert!(pages[0].contains("| Metric |  | Audited |"));
        assert!(pages[0].contains("| Q3 ARR | 4200000 | TRUE |  |"));
        assert!(!pages[0].contains("phonetic_ignore"));
        assert!(!pages[0].contains("skip_inline_rph"));
        assert!(pages[1].starts_with("# Sheet: Cap Table\n"));
        assert!(pages[1].contains("| Seed SAFE | $15M |"));

        let traversal = zip_entries(&[
            ("xl/workbook.xml", workbook, CompressionMethod::Stored),
            ("../evil.xml", b"<x/>", CompressionMethod::Stored),
        ])?;
        assert!(matches!(
            extract_xlsx_pages(&traversal, "evil.xlsx"),
            Err(ExtractError::InvalidFormat { .. })
        ));

        let bomb_len = usize::try_from(MAX_OFFICE_XML_BYTES).unwrap_or(usize::MAX) + 4096;
        let bomb_payload = vec![b'a'; bomb_len];
        let bomb = zip_entries(&[(
            "xl/worksheets/sheet1.xml",
            &bomb_payload,
            CompressionMethod::Deflated,
        )])?;
        assert!(matches!(
            extract_xlsx_pages(&bomb, "bomb.xlsx"),
            Err(ExtractError::LimitExceeded { .. })
        ));
        Ok(())
    }

    #[test]
    fn xlsx_security_hardening_shared_strings_amp_entries_cols_dtd_and_duplicates(
    ) -> Result<(), Box<dyn std::error::Error>> {
        // 1. sharedStrings memory amplification bomb (1 x 64 KiB string referenced 400 times > 20 MiB)
        let big_str = "A".repeat(64 * 1024);
        let shared = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?><sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><si><t>{big_str}</t></si></sst>"#
        );
        let mut sheet_xml = String::from(
            r#"<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>"#,
        );
        {
            use std::fmt::Write as _;
            for row in 1..=400 {
                let _ = write!(
                    sheet_xml,
                    r#"<row r="{row}"><c r="A{row}" t="s"><v>0</v></c></row>"#
                );
            }
        }
        sheet_xml.push_str("</sheetData></worksheet>");
        let amp_xlsx = zip_entries(&[
            (
                "xl/sharedStrings.xml",
                shared.as_bytes(),
                CompressionMethod::Stored,
            ),
            (
                "xl/worksheets/sheet1.xml",
                sheet_xml.as_bytes(),
                CompressionMethod::Stored,
            ),
        ])?;
        assert!(matches!(
            extract_xlsx_pages(&amp_xlsx, "amp.xlsx"),
            Err(ExtractError::LimitExceeded { .. })
        ));

        // 2. XFD1 followed by coordinate-less <c> must NOT overwrite column 0 (A1)
        let col_sheet = br#"<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>
          <row r="1"><c r="A1" t="inlineStr"><is><t>Kept</t></is></c><c r="XFD1" t="inlineStr"><is><t>Far</t></is></c><c t="inlineStr"><is><t>Overflow</t></is></c></row>
        </sheetData></worksheet>"#;
        let col_xlsx = zip_entries(&[(
            "xl/worksheets/sheet1.xml",
            col_sheet,
            CompressionMethod::Stored,
        )])?;
        let col_pages = extract_xlsx_pages(&col_xlsx, "cols.xlsx")?;
        assert!(col_pages[0].contains("| Kept |"));
        assert!(!col_pages[0].contains("Overflow"));

        // 3. Duplicate <sheet> targets parsed once & TargetMode="External" ignored
        let dup_wb = br#"<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
          <sheets>
            <sheet name="S1" sheetId="1" r:id="rId1"/>
            <sheet name="S1Dup" sheetId="2" r:id="rId1"/>
            <sheet name="Ext" sheetId="3" r:id="rIdExt"/>
          </sheets>
        </workbook>"#;
        let dup_rels = br#"<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
          <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
          <Relationship Id="rIdExt" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" Target="https://evil.example.com" TargetMode="External"/>
        </Relationships>"#;
        let tiny_sheet = br#"<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>OnlyOnce</t></is></c></row></sheetData></worksheet>"#;
        let dup_xlsx = zip_entries(&[
            ("xl/workbook.xml", dup_wb, CompressionMethod::Stored),
            (
                "xl/_rels/workbook.xml.rels",
                dup_rels,
                CompressionMethod::Stored,
            ),
            (
                "xl/worksheets/sheet1.xml",
                tiny_sheet,
                CompressionMethod::Stored,
            ),
        ])?;
        let dup_pages = extract_xlsx_pages(&dup_xlsx, "dup.xlsx")?;
        assert_eq!(dup_pages.len(), 1);
        Ok(())
    }

    #[test]
    fn xlsx_rejects_utf16_dtd_and_excessive_archive_entries(
    ) -> Result<(), Box<dyn std::error::Error>> {
        // 4. UTF-16 BOM, <!DOCTYPE, and <!ENTITY rejected
        let utf16_xlsx = zip_entries(&[(
            "xl/worksheets/sheet1.xml",
            &[0xFF, 0xFE, b'<', 0x00],
            CompressionMethod::Stored,
        )])?;
        assert!(matches!(
            extract_xlsx_pages(&utf16_xlsx, "utf16.xlsx"),
            Err(ExtractError::Xml { .. })
        ));
        let dtd_xlsx = zip_entries(&[(
            "xl/worksheets/sheet1.xml",
            b"<?xml version=\"1.0\"?><!DOCTYPE foo [<!ENTITY x \"y\">]><worksheet/>",
            CompressionMethod::Stored,
        )])?;
        assert!(matches!(
            extract_xlsx_pages(&dtd_xlsx, "dtd.xlsx"),
            Err(ExtractError::Xml { .. })
        ));

        // 5. MAX_ARCHIVE_ENTRIES enforced
        let mut buf = Cursor::new(Vec::new());
        {
            let mut w = ZipWriter::new(&mut buf);
            let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
            for idx in 0..=MAX_ARCHIVE_ENTRIES {
                w.start_file(format!("extra/{idx}.txt"), opts)?;
                w.write_all(b"x")?;
            }
            w.finish()?;
        }
        assert!(matches!(
            extract_xlsx_pages(&buf.into_inner(), "many.xlsx"),
            Err(ExtractError::LimitExceeded { .. })
        ));
        Ok(())
    }

    #[test]
    fn pptx_sorts_slides_numerically_extracts_titles_tables_notes_and_guards_zip_bomb(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let slide1 = br#"<?xml version="1.0" encoding="UTF-8"?>
<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
  <p:cSld><p:spTree>
    <p:sp><p:nvSpPr><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr><p:txBody><a:p><a:r><a:t>Executive Summary</a:t></a:r></a:p></p:txBody></p:sp>
    <p:sp><p:nvSpPr><p:nvPr/></p:nvSpPr><p:txBody><a:p><a:r><a:t>Q3 ARR reached $4.2M</a:t></a:r></a:p></p:txBody></p:sp>
    <p:graphicFrame><a:tbl>
      <a:tr><a:tc><a:txBody><a:p><a:r><a:t>Metric</a:t></a:r></a:p></a:txBody></a:tc><a:tc><a:txBody><a:p><a:r><a:t>Value</a:t></a:r></a:p></a:txBody></a:tc></a:tr>
      <a:tr><a:tc><a:txBody><a:p><a:r><a:t>GRR</a:t></a:r></a:p></a:txBody></a:tc><a:tc><a:txBody><a:p><a:r><a:t>91%</a:t></a:r></a:p></a:txBody></a:tc></a:tr>
    </a:tbl></p:graphicFrame>
  </p:spTree></p:cSld>
</p:sld>"#;
        let slide2 = br#"<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Second Slide</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"#;
        let slide10 = br#"<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Tenth Slide</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"#;
        let notes1 = br#"<p:notes xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>Net burn is $180K/month.</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:notes>"#;

        let pptx = zip_entries(&[
            ("ppt/slides/slide10.xml", slide10, CompressionMethod::Stored),
            ("ppt/slides/slide2.xml", slide2, CompressionMethod::Stored),
            ("ppt/slides/slide1.xml", slide1, CompressionMethod::Stored),
            (
                "ppt/notesSlides/notesSlide1.xml",
                notes1,
                CompressionMethod::Stored,
            ),
        ])?;
        let pages = extract_pptx_pages(&pptx, "deck.pptx")?;
        assert_eq!(pages.len(), 3);
        assert!(pages[0].starts_with("# Slide 1: Executive Summary"));
        assert!(pages[0].contains("| Metric | Value |\n| --- | --- |\n| GRR | 91% |"));
        assert!(pages[0].contains("Notes:\nNet burn is $180K/month."));
        assert!(pages[1].starts_with("# Slide 2\nSecond Slide"));
        assert!(pages[2].starts_with("# Slide 10\nTenth Slide"));

        // M4: notes relationship target escaping ppt/notesSlides/ must be rejected
        assert!(matches!(
            resolve_notes_target("../../etc/passwd", "deck.pptx"),
            Err(ExtractError::InvalidFormat { .. })
        ));
        assert!(matches!(
            resolve_notes_target("/xl/worksheets/sheet1.xml", "deck.pptx"),
            Err(ExtractError::InvalidFormat { .. })
        ));
        assert_eq!(
            resolve_notes_target("../notesSlides/notesSlide2.xml", "deck.pptx").ok(),
            Some(Some("ppt/notesSlides/notesSlide2.xml".to_string()))
        );

        let bomb_len = usize::try_from(MAX_OFFICE_XML_BYTES).unwrap_or(usize::MAX) + 4096;
        let bomb_payload = vec![b'z'; bomb_len];
        let bomb = zip_entries(&[(
            "ppt/slides/slide1.xml",
            &bomb_payload,
            CompressionMethod::Deflated,
        )])?;
        assert!(matches!(
            extract_pptx_pages(&bomb, "bomb.pptx"),
            Err(ExtractError::LimitExceeded { .. })
        ));
        Ok(())
    }
}
