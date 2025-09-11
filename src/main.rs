mod config;
mod engine;
mod layers;
mod llm;
mod models;
mod sampling_params;
mod utils;

use engine::block_manager::{Block, BlockManager, BlockManagerTrait, BlockTrait};
use engine::sequence::{Sequence, SequenceTrait}; // ⬅️ bring trait into scope
use sampling_params::SamplingParams;

fn main() {
    println!("🚀 nano-vllm-rs - A lightweight VLLM implementation in Rust");
}
