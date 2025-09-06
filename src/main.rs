mod config;
mod engine;
mod layers;
mod llm;
mod models;
mod sampling_params;
mod utils;

use engine::sequence::{Sequence, SequenceStatus};
use sampling_params::SamplingParams;

fn main() {
    println!("🚀 nano-vllm-rs - A lightweight VLLM implementation in Rust");

    // Quick demonstration of the components
    println!("\n=== Quick Demo ===");

    // Create sampling parameters
    let params = SamplingParams::new(0.8, 128, false);
    println!("Created SamplingParams: {:?}", params);

    // Create a sequence
    let token_ids = vec![1, 2, 3, 4, 5];
    let sequence = Sequence::new(token_ids, Some(params));
    println!("Created Sequence with ID: {}", sequence.seq_id);
    println!("Sequence length: {}", sequence.len());
    println!("Status: {:?}", sequence.status);

    // Demonstrate some operations
    println!("First token: {}", sequence[0]);
    println!("Last token: {}", sequence.last_token);
    println!("Number of blocks: {}", sequence.num_blocks());

    println!("\n✅ All components initialized successfully!");
    println!("Run 'cargo test' to see comprehensive unit tests.");
}
