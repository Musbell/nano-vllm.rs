pub const DEFAULT_TEMPERATURE: f64 = 1.0;
pub const DEFAULT_MAX_TOKENS: i64 = 64;

#[inline]
pub const fn default_temperature() -> f64 {
    DEFAULT_TEMPERATURE
}

#[inline]
pub const fn default_max_tokens() -> i64 {
    DEFAULT_MAX_TOKENS
}

#[inline]
pub const fn is_default_temperature(t: &f64) -> bool {
    *t == DEFAULT_TEMPERATURE
}

#[inline]
pub const fn is_default_max_tokens(n: &i64) -> bool {
    *n == DEFAULT_MAX_TOKENS
}

#[inline]
pub const fn is_false(b: &bool) -> bool {
    !*b
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingParams {
    pub temperature: f64,
    pub max_tokens: i64,
    pub ignore_eos: bool,
}

impl SamplingParams {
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

    #[inline]
    pub const fn defaults() -> Self {
        Self {
            temperature: DEFAULT_TEMPERATURE,
            max_tokens: DEFAULT_MAX_TOKENS,
            ignore_eos: false,
        }
    }
}

impl Default for SamplingParams {
    #[inline]
    fn default() -> Self {
        Self::defaults()
    }
}
