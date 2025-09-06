mod config;
mod engine;
mod layers;
mod llm;
mod models;
mod sampling_params;
mod utils;

use engine::sequence::{Sequence, SequenceLike, SequenceStatus}; // ⬅️ bring trait into scope
use sampling_params::SamplingParams;

fn main() {
    println!("🚀 nano-vllm-rs - A lightweight VLLM implementation in Rust");

    println!("\n=== Quick Demo ===");

    // Create sampling parameters
    let params = SamplingParams::new(0.8, 128, false);
    println!("Created SamplingParams: {:?}", params);

    // Create a sequence
    let token_ids = vec![1, 2, 3, 4, 5];
    let mut sequence = Sequence::new(token_ids, Some(params));
    println!("Created Sequence with ID: {}", sequence.seq_id);
    println!("Sequence length: {}", sequence.len()); // trait method
    println!("Status: {:?}", sequence.status);

    // Demonstrate some operations
    println!("First token: {}", sequence[0]);
    println!("Last token: {}", sequence.last_token);

    // num_blocks is not an exposed method right now; compute it with the block size
    let num_blocks = if sequence.len() == 0 {
        0
    } else {
        (sequence.len() + Sequence::BLOCK_SIZE - 1) / Sequence::BLOCK_SIZE
    };
    println!("Number of blocks: {}", num_blocks);

    // Optional: show mutation works via the trait
    sequence.append_token(42);
    println!(
        "After append: len={}, last={}",
        sequence.len(),
        sequence.last_token
    );

    println!("\n✅ All components initialized successfully!");
    println!("Run 'cargo test' to see comprehensive unit tests.");
}
