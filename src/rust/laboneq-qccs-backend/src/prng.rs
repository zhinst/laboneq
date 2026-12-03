// Copyright 2026 Zurich Instruments AG
// SPDX-License-Identifier: Apache-2.0

use std::error::Error;
use std::fmt;

const SEED_RANGE: std::ops::Range<u32> = 1..2_u32.pow(16);
const BOUND_RANGE: std::ops::Range<u32> = 0..2_u32.pow(16) - 1;

/// Software model of the PRNG on HDAWG and SHFSG.
pub struct PrngGeneratorQccs {
    lfsr: u32,
    lower: u32,
    upper: u32,
}

impl PrngGeneratorQccs {
    /// Creates a PRNG generator with the given seed and range.
    ///
    /// Returns a `PrngError` when the seed is outside [1, 65535], a bound is outside [0, 65534],
    /// or `lower` exceeds `upper`.
    pub fn new(seed: i64, lower: i64, upper: i64) -> Result<Self, PrngError> {
        let seed = validate_seed(seed)?;
        let (lower, upper) = validate_range(lower, upper)?;
        Ok(Self {
            lfsr: seed,
            lower,
            upper,
        })
    }

    /// Restarts the sequence from `seed`, as `setPRNGSeed` does on the instrument.
    pub fn set_seed(&mut self, seed: i64) -> Result<(), PrngError> {
        self.lfsr = validate_seed(seed)?;
        Ok(())
    }

    /// Sets the range of the generated numbers, as `setPRNGRange` does on the instrument.
    ///
    /// The sequence continues from its current state.
    pub fn set_range(&mut self, lower: i64, upper: i64) -> Result<(), PrngError> {
        (self.lower, self.upper) = validate_range(lower, upper)?;
        Ok(())
    }

    pub fn lower(&self) -> u32 {
        self.lower
    }

    pub fn upper(&self) -> u32 {
        self.upper
    }

    /// Generates the next random number in the sequence.
    pub fn generate(&mut self) -> u32 {
        let lsb = self.lfsr & 1;
        self.lfsr >>= 1;
        if lsb != 0 {
            self.lfsr ^= 0xB400;
        }
        let next = ((self.lfsr * (self.upper - self.lower + 1)) >> 16) + self.lower;
        next & 0xFFFF
    }
}

fn validate_seed(seed: i64) -> Result<u32, PrngError> {
    in_range(seed, SEED_RANGE).ok_or(PrngError::Seed(seed))
}

fn validate_range(lower: i64, upper: i64) -> Result<(u32, u32), PrngError> {
    if lower > upper {
        Err(PrngError::Range { lower, upper })
    } else {
        let lower = in_range(lower, BOUND_RANGE).ok_or(PrngError::LowerBound(lower))?;
        let upper = in_range(upper, BOUND_RANGE).ok_or(PrngError::UpperBound(upper))?;
        Ok((lower, upper))
    }
}

fn in_range(value: i64, range: std::ops::Range<u32>) -> Option<u32> {
    u32::try_from(value)
        .ok()
        .filter(|value| range.contains(value))
}

impl laboneq_compiler::compiler_backend::PrngSequence for PrngGeneratorQccs {
    fn generate(&mut self) -> u32 {
        PrngGeneratorQccs::generate(self)
    }
}

impl Iterator for PrngGeneratorQccs {
    type Item = u32;

    fn next(&mut self) -> Option<Self::Item> {
        Some(self.generate())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum PrngError {
    Seed(i64),
    LowerBound(i64),
    UpperBound(i64),
    Range { lower: i64, upper: i64 },
}

impl fmt::Display for PrngError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Seed(seed) => {
                write!(f, "Invalid PRNG seed: must be in [1, 65535], got {}", seed)
            }
            Self::LowerBound(bound) => {
                write!(
                    f,
                    "Invalid PRNG lower bound: must be in [0, 65534], got {}",
                    bound
                )
            }
            Self::UpperBound(bound) => {
                write!(
                    f,
                    "Invalid PRNG upper bound: must be in [0, 65534], got {}",
                    bound
                )
            }
            Self::Range { lower, upper } => {
                write!(
                    f,
                    "Invalid PRNG range: lower ({}) must be <= upper ({})",
                    lower, upper
                )
            }
        }
    }
}

impl Error for PrngError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prng() {
        let mut prng = PrngGeneratorQccs::new(0xACE1, 0, 0xFFFE).unwrap();
        let expected = [
            0xe26f_u32, 0x7137, 0x389b, 0x1c4d, 0x0e26, 0xb312, 0xed88, 0xc2c3, 0x6161, 0x30b0,
        ];
        for &exp in &expected {
            assert_eq!(prng.generate(), exp);
        }
    }

    #[test]
    fn test_prng_non_zero_lower() {
        let mut prng = PrngGeneratorQccs::new(0xACE1, 10, 20).unwrap();
        let expected = [19_u32, 14, 12, 11, 10, 17, 20, 18];
        for &exp in &expected {
            assert_eq!(prng.generate(), exp);
        }
    }

    #[test]
    fn test_prng_output_in_range() {
        let (lower, upper) = (5_u32, 100_u32);
        let mut prng = PrngGeneratorQccs::new(0x1234, lower.into(), upper.into()).unwrap();
        for _ in 0..1000 {
            let v = prng.generate();
            assert!(
                v >= lower && v <= upper,
                "output {v} outside [{lower}, {upper}]"
            );
        }
    }

    #[test]
    fn test_prng_iterator_matches_generate() {
        let mut prng_gen = PrngGeneratorQccs::new(0xACE1, 0, 0xFFFE).unwrap();
        let mut prng_iter = PrngGeneratorQccs::new(0xACE1, 0, 0xFFFE).unwrap();
        for _ in 0..100 {
            assert_eq!(prng_gen.generate(), prng_iter.next().unwrap());
        }
    }

    #[test]
    fn test_prng_full_period() {
        // A maximal-length 16-bit LFSR cycles through all 65535 non-zero states,
        // so output[65535] should equal output[0].
        let mut prng = PrngGeneratorQccs::new(0xACE1, 0, 0xFFFE).unwrap();
        let first = prng.generate();
        for _ in 0..65534 {
            prng.generate();
        }
        assert_eq!(prng.generate(), first);
    }

    #[test]
    fn test_prng_invalid_state() {
        assert!(PrngGeneratorQccs::new(0, 0, 0xFFFE).is_err());
        assert!(PrngGeneratorQccs::new(0xACE1, 0, 0x10000).is_err());
        assert!(PrngGeneratorQccs::new(0xACE1, 0x10000, 0xFFFE).is_err());
        assert!(PrngGeneratorQccs::new(0xACE1, 20, 10).is_err());
    }

    #[test]
    fn test_prng_values_outside_u32() {
        assert_eq!(
            PrngGeneratorQccs::new(-1, 0, 0xFFFE).err(),
            Some(PrngError::Seed(-1))
        );
        assert_eq!(
            PrngGeneratorQccs::new(0xACE1, 0, -1).err(),
            Some(PrngError::Range {
                lower: 0,
                upper: -1
            })
        );
        assert_eq!(
            PrngGeneratorQccs::new(0xACE1, 0, 1 << 32).err(),
            Some(PrngError::UpperBound(1 << 32))
        );
    }

    #[test]
    fn test_prng_set_seed_restarts_sequence() {
        let mut prng = PrngGeneratorQccs::new(0x1234, 0, 0xFFFE).unwrap();
        prng.generate();
        prng.set_seed(0xACE1).unwrap();
        assert_eq!(prng.generate(), 0xe26f);
    }

    #[test]
    fn test_prng_set_range_keeps_state() {
        let mut prng = PrngGeneratorQccs::new(0xACE1, 0, 0xFFFE).unwrap();
        prng.generate();
        prng.set_range(10, 20).unwrap();
        assert_eq!(prng.generate(), 14);
    }

    #[test]
    fn test_prng_invalid_update() {
        let mut prng = PrngGeneratorQccs::new(0xACE1, 0, 0xFFFE).unwrap();
        assert!(prng.set_seed(0).is_err());
        assert!(prng.set_range(20, 10).is_err());
        assert!(prng.set_range(0, 0xFFFF).is_err());
    }
}
