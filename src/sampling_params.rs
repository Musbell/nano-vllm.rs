use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
pub struct SamplingParams {
    #[serde(default = "default_temperature")]
    pub temperature: f64,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: i64,
    #[serde(default)]
    pub ignore_eos: bool,
}

fn default_temperature() -> f64 {
    1.0
}

fn default_max_tokens() -> i64 {
    64
}

trait SamplingParamsTrait {
    fn new(temperature: f64, max_tokens: i64, ignore_eos: bool) -> Self;
    fn post_init(&self);
}

impl SamplingParams {
    pub fn new(temperature: f64, max_tokens: i64, ignore_eos: bool) -> Self {
        let params = Self {
            temperature,
            max_tokens,
            ignore_eos,
        };
        params.post_init();
        params
    }

    fn post_init(&self) {
        assert!(self.temperature > 1e-10, "greedy sampling is not permitted");
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self::new(default_temperature(), default_max_tokens(), false)
    }
}
