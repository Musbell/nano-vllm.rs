use serde::{Deserialize, Serialize};

const DEFAULT_TEMPERATURE: f64 = 1.0;
const DEFAULT_MAX_TOKENS: i64 = 64;

#[inline(always)]
fn default_temperature() -> f64 {
    DEFAULT_TEMPERATURE
}
#[inline(always)]
fn default_max_tokens() -> i64 {
    DEFAULT_MAX_TOKENS
}

// For serde: avoid emitting fields when at their defaults
#[inline]
fn is_default_temperature(t: &f64) -> bool {
    *t == DEFAULT_TEMPERATURE
}
#[inline]
fn is_default_max_tokens(n: &i64) -> bool {
    *n == DEFAULT_MAX_TOKENS
}
#[inline]
fn is_false(b: &bool) -> bool {
    !*b
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize, PartialEq)]
pub struct SamplingParams {
    #[serde(
        default = "default_temperature",
        skip_serializing_if = "is_default_temperature"
    )]
    pub temperature: f64,

    #[serde(
        default = "default_max_tokens",
        skip_serializing_if = "is_default_max_tokens"
    )]
    pub max_tokens: i64,

    // default = false for bool; skip if false to shrink payloads
    #[serde(default, skip_serializing_if = "is_false")]
    pub ignore_eos: bool,
}

impl SamplingParams {
    /// Panics in debug if invalid; zero overhead in release builds.
    #[inline]
    pub fn new(temperature: f64, max_tokens: i64, ignore_eos: bool) -> Self {
        debug_assert!(
            temperature > 1e-10,
            "temperature must be > 0 (greedy sampling not permitted)"
        );
        Self {
            temperature,
            max_tokens,
            ignore_eos,
        }
    }

    /// Fallible constructor that **never** panics.
    #[inline]
    pub fn try_new(
        temperature: f64,
        max_tokens: i64,
        ignore_eos: bool,
    ) -> Result<Self, &'static str> {
        if temperature <= 1e-10 {
            return Err("temperature must be > 0 (greedy sampling not permitted)");
        }
        Ok(Self {
            temperature,
            max_tokens,
            ignore_eos,
        })
    }
}

impl Default for SamplingParams {
    #[inline]
    fn default() -> Self {
        Self {
            temperature: DEFAULT_TEMPERATURE,
            max_tokens: DEFAULT_MAX_TOKENS,
            ignore_eos: false,
        }
    }
}
