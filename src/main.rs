mod config;
mod engine;
mod layers;
mod llm;
mod models;
mod sampling_params;
mod utils;

fn main() {
    println!("Hello, world!");

    // Test SamplingParams with defaults
    let default_params = sampling_params::SamplingParams::default();
    println!("Default params: {:?}", default_params);

    // Test SamplingParams with custom values
    let custom_params = sampling_params::SamplingParams::new(0.8, 128, true);
    println!("Custom params: {:?}", custom_params);
}
