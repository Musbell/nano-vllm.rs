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

#[cfg(test)]
mod tests {
    //! Comprehensive unit tests for the sampling_params module.
    //!
    //! This test suite covers:
    //! - Constants and default values validation
    //! - Helper function behavior and edge cases
    //! - SamplingParams struct construction and validation
    //! - Debug, Clone, Copy, and PartialEq trait implementations
    //! - Boundary conditions and error cases
    //! - Floating point precision edge cases
    //! - Integer boundary values (min/max)
    //! - Field independence and interaction testing
    //! - Panic conditions for invalid temperature values
    //!
    //! The tests ensure robust behavior across all valid inputs and proper
    //! error handling for invalid inputs, particularly temperature values
    //! that violate the constraint of being > 1e-10.

    use super::*;

    #[test]
    fn test_constants() {
        assert_eq!(DEFAULT_TEMPERATURE, 1.0);
        assert_eq!(DEFAULT_MAX_TOKENS, 64);
    }

    #[test]
    fn test_default_functions() {
        assert_eq!(default_temperature(), 1.0);
        assert_eq!(default_max_tokens(), 64);
    }

    #[test]
    fn test_is_default_temperature() {
        assert!(is_default_temperature(&1.0));
        assert!(!is_default_temperature(&0.5));
        assert!(!is_default_temperature(&2.0));
        assert!(!is_default_temperature(&0.0));
    }

    #[test]
    fn test_is_default_max_tokens() {
        assert!(is_default_max_tokens(&64));
        assert!(!is_default_max_tokens(&32));
        assert!(!is_default_max_tokens(&128));
        assert!(!is_default_max_tokens(&0));
    }

    #[test]
    fn test_is_false() {
        assert!(is_false(&false));
        assert!(!is_false(&true));
    }

    #[test]
    fn test_sampling_params_new() {
        let params = SamplingParams::new(0.8, 100, true);
        assert_eq!(params.temperature, 0.8);
        assert_eq!(params.max_tokens, 100);
        assert_eq!(params.ignore_eos, true);
    }

    #[test]
    fn test_sampling_params_new_with_various_values() {
        // Test with different valid temperatures
        let params1 = SamplingParams::new(0.1, 50, false);
        assert_eq!(params1.temperature, 0.1);
        assert_eq!(params1.max_tokens, 50);
        assert_eq!(params1.ignore_eos, false);

        let params2 = SamplingParams::new(2.0, 200, true);
        assert_eq!(params2.temperature, 2.0);
        assert_eq!(params2.max_tokens, 200);
        assert_eq!(params2.ignore_eos, true);
    }

    #[test]
    fn test_sampling_params_defaults() {
        let params = SamplingParams::defaults();
        assert_eq!(params.temperature, DEFAULT_TEMPERATURE);
        assert_eq!(params.max_tokens, DEFAULT_MAX_TOKENS);
        assert_eq!(params.ignore_eos, false);
    }

    #[test]
    fn test_sampling_params_default_trait() {
        let params = SamplingParams::default();
        assert_eq!(params.temperature, DEFAULT_TEMPERATURE);
        assert_eq!(params.max_tokens, DEFAULT_MAX_TOKENS);
        assert_eq!(params.ignore_eos, false);
    }

    #[test]
    fn test_sampling_params_clone() {
        let original = SamplingParams::new(0.7, 150, true);
        let cloned = original.clone();

        assert_eq!(original.temperature, cloned.temperature);
        assert_eq!(original.max_tokens, cloned.max_tokens);
        assert_eq!(original.ignore_eos, cloned.ignore_eos);
    }

    #[test]
    fn test_sampling_params_copy() {
        let original = SamplingParams::new(0.9, 75, false);
        let copied = original; // This uses Copy trait

        assert_eq!(original.temperature, copied.temperature);
        assert_eq!(original.max_tokens, copied.max_tokens);
        assert_eq!(original.ignore_eos, copied.ignore_eos);
    }

    #[test]
    fn test_sampling_params_debug() {
        let params = SamplingParams::new(1.2, 80, true);
        let debug_string = format!("{:?}", params);

        assert!(debug_string.contains("temperature: 1.2"));
        assert!(debug_string.contains("max_tokens: 80"));
        assert!(debug_string.contains("ignore_eos: true"));
    }

    #[test]
    fn test_sampling_params_partial_eq() {
        let params1 = SamplingParams::new(1.0, 64, false);
        let params2 = SamplingParams::new(1.0, 64, false);
        let params3 = SamplingParams::new(1.1, 64, false);
        let params4 = SamplingParams::new(1.0, 65, false);
        let params5 = SamplingParams::new(1.0, 64, true);

        assert_eq!(params1, params2);
        assert_ne!(params1, params3);
        assert_ne!(params1, params4);
        assert_ne!(params1, params5);
    }

    #[test]
    fn test_sampling_params_with_minimum_temperature() {
        // Test with very small but valid temperature
        let params = SamplingParams::new(1e-9, 32, false);
        assert_eq!(params.temperature, 1e-9);
    }

    #[test]
    fn test_sampling_params_with_large_values() {
        let params = SamplingParams::new(10.0, 1000000, true);
        assert_eq!(params.temperature, 10.0);
        assert_eq!(params.max_tokens, 1000000);
        assert_eq!(params.ignore_eos, true);
    }

    #[test]
    fn test_sampling_params_equality_with_defaults() {
        let default_params = SamplingParams::default();
        let manual_params = SamplingParams::new(DEFAULT_TEMPERATURE, DEFAULT_MAX_TOKENS, false);

        assert_eq!(default_params, manual_params);
    }

    #[test]
    fn test_helper_functions_with_edge_values() {
        // Test with floating point edge cases
        assert!(!is_default_temperature(
            &(DEFAULT_TEMPERATURE + f64::EPSILON)
        ));
        assert!(!is_default_temperature(
            &(DEFAULT_TEMPERATURE - f64::EPSILON)
        ));

        // Test with integer edge cases
        assert!(!is_default_max_tokens(&(DEFAULT_MAX_TOKENS - 1)));
        assert!(!is_default_max_tokens(&(DEFAULT_MAX_TOKENS + 1)));
    }

    #[test]
    #[should_panic(expected = "temperature must be > 0")]
    fn test_sampling_params_new_with_zero_temperature() {
        // This should panic due to the debug_assert
        SamplingParams::new(0.0, 64, false);
    }

    #[test]
    #[should_panic(expected = "temperature must be > 0")]
    fn test_sampling_params_new_with_negative_temperature() {
        // This should panic due to the debug_assert
        SamplingParams::new(-1.0, 64, false);
    }

    #[test]
    #[should_panic(expected = "temperature must be > 0")]
    fn test_sampling_params_new_with_very_small_temperature() {
        // This should panic as it's below the threshold (1e-10)
        SamplingParams::new(1e-11, 64, false);
    }

    #[test]
    fn test_sampling_params_with_negative_max_tokens() {
        // Negative max_tokens should be allowed (implementation doesn't restrict it)
        let params = SamplingParams::new(1.0, -10, false);
        assert_eq!(params.max_tokens, -10);
    }

    #[test]
    fn test_sampling_params_with_zero_max_tokens() {
        let params = SamplingParams::new(0.5, 0, true);
        assert_eq!(params.max_tokens, 0);
        assert_eq!(params.temperature, 0.5);
        assert_eq!(params.ignore_eos, true);
    }

    #[test]
    fn test_floating_point_precision_edge_cases() {
        let temp1 = 1.0000000000000001;
        let temp2 = 0.9999999999999999;

        let params1 = SamplingParams::new(temp1, 50, false);
        let params2 = SamplingParams::new(temp2, 50, false);

        assert_eq!(params1.temperature, temp1);
        assert_eq!(params2.temperature, temp2);
        assert_ne!(params1, params2);
    }

    #[test]
    fn test_maximum_safe_integer_max_tokens() {
        let max_safe_int = i64::MAX;
        let params = SamplingParams::new(2.5, max_safe_int, true);
        assert_eq!(params.max_tokens, max_safe_int);
    }

    #[test]
    fn test_minimum_safe_integer_max_tokens() {
        let min_safe_int = i64::MIN;
        let params = SamplingParams::new(0.1, min_safe_int, false);
        assert_eq!(params.max_tokens, min_safe_int);
    }

    #[test]
    fn test_struct_field_independence() {
        // Test that each field can be set independently
        let params1 = SamplingParams::new(0.3, 100, true);
        let params2 = SamplingParams::new(0.3, 200, true);
        let params3 = SamplingParams::new(0.7, 100, true);
        let params4 = SamplingParams::new(0.3, 100, false);

        // Only max_tokens differs
        assert_ne!(params1, params2);
        assert_eq!(params1.temperature, params2.temperature);
        assert_eq!(params1.ignore_eos, params2.ignore_eos);

        // Only temperature differs
        assert_ne!(params1, params3);
        assert_eq!(params1.max_tokens, params3.max_tokens);
        assert_eq!(params1.ignore_eos, params3.ignore_eos);

        // Only ignore_eos differs
        assert_ne!(params1, params4);
        assert_eq!(params1.temperature, params4.temperature);
        assert_eq!(params1.max_tokens, params4.max_tokens);
    }

    #[test]
    fn test_very_high_temperature() {
        let high_temp = f64::MAX / 2.0; // Avoid infinity
        let params = SamplingParams::new(high_temp, 64, false);
        assert_eq!(params.temperature, high_temp);
        assert!(!params.temperature.is_infinite());
    }

    #[test]
    fn test_temperature_boundary_just_above_threshold() {
        // Test just above the boundary (slightly greater than 1e-10)
        let boundary_temp = 1.1e-10;
        let params = SamplingParams::new(boundary_temp, 32, true);
        assert_eq!(params.temperature, boundary_temp);
    }

    #[test]
    fn test_helper_function_consistency() {
        // Ensure helper functions work consistently
        let default_params = SamplingParams::defaults();

        assert!(is_default_temperature(&default_params.temperature));
        assert!(is_default_max_tokens(&default_params.max_tokens));
        assert!(is_false(&default_params.ignore_eos));
    }

    #[test]
    fn test_copy_vs_clone_behavior() {
        let original = SamplingParams::new(1.5, 128, true);

        // Test copy behavior
        let copied = original;
        assert_eq!(original, copied);

        // Test clone behavior
        let cloned = original.clone();
        assert_eq!(original, cloned);
        assert_eq!(copied, cloned);
    }
}
