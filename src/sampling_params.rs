#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f64,
    pub max_tokens: i64,
    pub ignore_eos: bool,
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
        Self::new(1.0, 64, false)
    }
}
