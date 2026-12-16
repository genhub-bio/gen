//! Parse codon usage and validate protein-to-DNA assignments.

use alloc::collections::BTreeMap;
use std::collections::HashSet;

use r#gen::graphs::translation::CodonTable;
use regex::Regex;
use thiserror::Error;

/// One synonymous DNA codon and its usage per thousand codons.
#[derive(Clone, Debug, PartialEq)]
pub struct CodonFrequency {
    /// Uppercase DNA triplet (RNA usage tables are normalized to DNA).
    pub codon: String,
    /// Nonnegative usage per thousand, as supplied by the table.
    pub frequency: f64,
}

/// Host usage grouped by amino acid under an explicitly selected genetic code.
pub struct CodonUsage {
    candidates: BTreeMap<u8, Vec<CodonFrequency>>,
    genetic_code: CodonTable,
}

/// Errors in usage data, protein input, or a strategy's proposed DNA.
#[derive(Debug, Error, PartialEq)]
pub enum ReverseTranslationError {
    /// The usage table contains malformed or duplicate entries.
    #[error("Invalid codon usage table: {0}")]
    Usage(String),
    /// A residue is ambiguous or has no positive-frequency codon in this table.
    #[error("No positive-frequency codon for residue '{residue}' at position {position}")]
    MissingCodon {
        /// Unsupported residue.
        residue: char,
        /// Zero-based residue position.
        position: usize,
    },
    /// The assigned DNA does not satisfy the translation or usage rules.
    #[error("Invalid reverse translation: {0}")]
    InvalidAssignment(String),
}

impl CodonUsage {
    /// Allow every synonymous codon in the selected genetic code.
    pub fn from_genetic_code(genetic_code: CodonTable) -> Self {
        let mut candidates: BTreeMap<u8, Vec<CodonFrequency>> = BTreeMap::new();
        for first in b"ACGT" {
            for second in b"ACGT" {
                for third in b"ACGT" {
                    let triplet = [*first, *second, *third];
                    let residue = genetic_code.translate_codon(&triplet);
                    candidates.entry(residue).or_default().push(CodonFrequency {
                        codon: String::from_utf8(triplet.to_vec()).expect("should be ASCII DNA"),
                        frequency: 1.0,
                    });
                }
            }
        }
        Self {
            candidates,
            genetic_code,
        }
    }

    /// Parse Kazusa/CUTG entries: `UUU 17.6(714298)`, possibly several per line.
    ///
    /// DNA triplets are also accepted. Header text before the first entry and blank
    /// or `#` comment lines are ignored. The standard `Coding GC` footer ends the
    /// table. Counts must be unsigned integers, but frequencies drive
    /// selection. Partial tables are allowed; requested residues must have positive
    /// usage. Duplicate triplets (including U/T aliases) are rejected.
    #[tracing::instrument(skip_all)]
    pub fn from_kazusa(
        input: &str,
        genetic_code: CodonTable,
    ) -> Result<Self, ReverseTranslationError> {
        let entry = Regex::new(r"^([ACGTUacgtu]{3})\s+([^\s(]+)\s*\(\s*([0-9]+)\s*\)")
            .expect("should compile codon usage pattern");
        let mut candidates: BTreeMap<u8, Vec<CodonFrequency>> = BTreeMap::new();
        let mut seen = HashSet::new();
        for (line_number, line) in input.lines().enumerate() {
            let mut remaining = line.trim();
            if remaining.is_empty() || remaining.starts_with('#') {
                continue;
            }
            if remaining == "* * *" {
                continue;
            }
            if !seen.is_empty() && remaining.starts_with("Coding GC ") {
                break;
            }
            // CUTG exports include species and column headings before their triplets.
            let first = remaining.split_whitespace().next().unwrap_or_default();
            let looks_like_codon = first.len() == 3
                && (first.bytes().all(|base| b"ACGTUacgtu".contains(&base))
                    || remaining.split_whitespace().nth(1).is_some_and(|value| {
                        value.starts_with(|character: char| {
                            character.is_ascii_digit() || character == '-' || character == '+'
                        })
                    }));
            if seen.is_empty() && !looks_like_codon {
                continue;
            }
            while !remaining.is_empty() {
                let captures = entry.captures(remaining).ok_or_else(|| {
                    ReverseTranslationError::Usage(format!(
                        "malformed entry on line {}",
                        line_number + 1
                    ))
                })?;
                let codon = captures[1].to_ascii_uppercase().replace('U', "T");
                let frequency = captures[2].parse::<f64>().map_err(|_| {
                    ReverseTranslationError::Usage(format!("invalid frequency for {codon}"))
                })?;
                if !frequency.is_finite() || frequency < 0.0 {
                    return Err(ReverseTranslationError::Usage(format!(
                        "frequency for {codon} must be finite and nonnegative"
                    )));
                }
                if !seen.insert(codon.clone()) {
                    return Err(ReverseTranslationError::Usage(format!(
                        "duplicate codon {codon}"
                    )));
                }
                let residue = genetic_code.translate_codon(codon.as_bytes());
                candidates
                    .entry(residue)
                    .or_default()
                    .push(CodonFrequency { codon, frequency });
                remaining = remaining
                    [captures.get(0).expect("should match complete entry").end()..]
                    .trim_start();
            }
        }
        if seen.is_empty() {
            return Err(ReverseTranslationError::Usage(
                "no codon entries found".to_string(),
            ));
        }
        for entries in candidates.values_mut() {
            entries.sort_by(|left, right| {
                right
                    .frequency
                    .total_cmp(&left.frequency)
                    .then_with(|| left.codon.cmp(&right.codon))
            });
        }
        Ok(Self {
            candidates,
            genetic_code,
        })
    }

    /// Return synonymous choices sorted by decreasing frequency, then DNA spelling.
    pub fn candidates(&self, amino_acid: u8) -> &[CodonFrequency] {
        self.candidates
            .get(&amino_acid.to_ascii_uppercase())
            .map(Vec::as_slice)
            .unwrap_or_default()
    }

    /// Check that every protein residue has at least one usable synonymous codon.
    pub fn validate_protein(&self, protein: &str) -> Result<(), ReverseTranslationError> {
        for (position, residue) in protein.chars().enumerate() {
            if !residue.is_ascii()
                || !self
                    .candidates(residue as u8)
                    .iter()
                    .any(|entry| entry.frequency > 0.0)
            {
                return Err(ReverseTranslationError::MissingCodon { residue, position });
            }
        }
        Ok(())
    }

    /// Check exact translation and require uppercase DNA with positive table usage.
    pub fn validate(&self, protein: &str, dna: &str) -> Result<(), ReverseTranslationError> {
        self.validate_protein(protein)?;
        if protein.len().checked_mul(3) != Some(dna.len())
            || !dna.bytes().all(|base| b"ACGT".contains(&base))
        {
            return Err(ReverseTranslationError::InvalidAssignment(
                "expected three uppercase DNA bases per residue".to_string(),
            ));
        }
        for (position, (residue, codon)) in protein
            .bytes()
            .zip(dna.as_bytes().as_chunks::<3>().0)
            .enumerate()
        {
            if self.genetic_code.translate_codon(codon) != residue.to_ascii_uppercase()
                || !self
                    .candidates(residue)
                    .iter()
                    .any(|entry| entry.frequency > 0.0 && entry.codon.as_bytes() == codon)
            {
                return Err(ReverseTranslationError::InvalidAssignment(format!(
                    "invalid synonymous codon at position {position}"
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use r#gen::graphs::translation::CodonTable;

    use super::CodonUsage;

    const TABLE: &str = "Example host\nCodon Usage\nAUG 22.0(12) UUU 10.0(5) UUC 20.0(10)\nUAA 1.0(1) UAG 1.0(1) UGA 0.0(0)";

    #[test]
    fn test_reverse_translation_validation_stop_and_case() {
        let usage = CodonUsage::from_kazusa(TABLE, CodonTable::standard()).unwrap();
        usage.validate("mff*", "ATGTTCTTTTAA").unwrap();
        usage.validate("", "").unwrap();
        usage.validate("M", "ATG").unwrap();
        for protein in ["X", "B", "Z", "J", "U", "O", "M F", "é", "A"] {
            assert!(
                usage.validate_protein(protein).is_err(),
                "should reject {protein}"
            );
        }
    }

    #[test]
    fn test_reverse_translation_invalid_tables() {
        for input in [
            "",
            "UUU -1(1)",
            "UUU NaN(1)",
            "UUU inf(1)",
            "UUU 1(1) TTT 2(2)",
            "UUU 1(1) trailing",
            "UUU nope(1)",
            "UUU 1(-1)",
            "NNN 1(1)\nAUG 1(1)",
            "UUU 1(1)\nAUG nope(2)",
        ] {
            assert!(
                CodonUsage::from_kazusa(input, CodonTable::standard()).is_err(),
                "should reject {input}"
            );
        }
        let usage = CodonUsage::from_kazusa("UUU 0(0)", CodonTable::standard()).unwrap();
        assert!(usage.validate_protein("F").is_err());
    }

    #[test]
    fn test_reverse_translation_genetic_code() {
        let usage =
            CodonUsage::from_kazusa("UGA 5(2) UGG 1(1)", CodonTable::ncbi(2).unwrap()).unwrap();
        usage.validate("W", "TGA").unwrap();
        assert!(usage.validate("*", "TGA").is_err());
    }

    #[test]
    fn test_reverse_translation_kazusa_page_text() {
        let input = "Example species [division]: 10 CDS's (100 codons)\n\n* * *\nfields: [triplet] [frequency: per thousand] ([number])\nAUG 22.0( 100) UUU 10.0(50)\n* * *\nCoding GC 50.0% 1st letter GC 50.0%\nFormat:\nOther page controls";
        let usage = CodonUsage::from_kazusa(input, CodonTable::standard()).unwrap();
        usage.validate("MF", "ATGTTT").unwrap();
    }

    #[test]
    fn test_reverse_translation_rejects_invalid_assignments() {
        let usage = CodonUsage::from_kazusa(TABLE, CodonTable::standard()).unwrap();
        for dna in ["ATG", "TT", "uuu", "UUU", "NNN", "TGA", "GCT"] {
            assert!(usage.validate("F", dna).is_err());
        }
        assert!(usage.validate("*", "TGA").is_err());
    }
}
