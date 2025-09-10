mod config;
mod engine;
mod layers;
mod llm;
mod models;
mod sampling_params;
mod utils;

use engine::block_manager::{Block, BlockManager, BlockTrait};
use engine::sequence::{Sequence, SequenceLike}; // ⬅️ bring trait into scope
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
    println!("Created Sequence with ID: {}", sequence.id());
    println!("Sequence length: {}", sequence.len()); // trait method
    println!("Status: {:?}", sequence.status());

    // Demonstrate some operations
    println!("First token: {}", sequence[0]);
    println!("Last token: {}", sequence.last_token().unwrap_or(0));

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
        sequence.last_token().unwrap_or(0)
    );

    // Test Block Manager
    println!("\n=== Block Manager Demo ===");

    // Create a block manager
    let mut block_manager = BlockManager::defaults();
    println!(
        "Created BlockManager with block size: {}",
        block_manager.block_size
    );

    // Create and test individual blocks
    let mut block1 = Block::new(0);
    let mut block2 = Block::new(1);
    let mut block3 = Block::new(2);
    println!("Created blocks with IDs: 0, 1, and 2");

    // Test block operations with different token sequences
    let token_ids_1 = vec![100, 200, 300];
    let token_ids_2 = vec![400, 500, 600, 700, 800];
    let token_ids_3 = vec![900];

    block1.update(12345, token_ids_1.clone());
    block2.update(67890, token_ids_2.clone());
    block3.update(11111, token_ids_3.clone());
    println!("Updated blocks with different token sequences");

    // Add blocks to manager
    block_manager.blocks.push(block1);
    block_manager.blocks.push(block2);
    block_manager.blocks.push(block3);

    // Test comprehensive hash computation
    let token_ids_u64 = vec![100_u64, 200_u64, 300_u64];
    let hash = BlockManager::compute_hash(None, &token_ids_u64);
    println!("Computed hash for token sequence: {}", hash);

    let hash_with_prefix = BlockManager::compute_hash(Some(42), &token_ids_u64);
    println!("Computed hash with prefix: {}", hash_with_prefix);

    // Test different hash scenarios
    let empty_tokens: Vec<u64> = vec![];
    let empty_hash = BlockManager::compute_hash(None, &empty_tokens);
    println!("Hash for empty sequence: {}", empty_hash);

    let large_sequence: Vec<u64> = (1..=100).collect();
    let large_hash = BlockManager::compute_hash(Some(999), &large_sequence);
    println!("Hash for large sequence (100 tokens): {}", large_hash);

    // Test block allocation and deallocation simulation
    println!("\n--- Block Allocation Demo ---");

    // Simulate allocating blocks
    for i in 3..8 {
        block_manager.free_block_ids.push_back(i);
    }
    println!("Added free blocks: {:?}", block_manager.free_block_ids);

    // Simulate allocating some blocks
    if let Some(allocated_id) = block_manager.free_block_ids.pop_front() {
        block_manager.used_block_ids.insert(allocated_id);
        println!("Allocated block ID: {}", allocated_id);
    }

    if let Some(allocated_id) = block_manager.free_block_ids.pop_front() {
        block_manager.used_block_ids.insert(allocated_id);
        println!("Allocated block ID: {}", allocated_id);
    }

    // Test hash-to-block mapping
    println!("\n--- Hash-to-Block Mapping Demo ---");
    let test_hash = 99999_i64;
    block_manager.hash_to_block_id.insert(test_hash, 5);
    println!("Mapped hash {} to block ID 5", test_hash);

    if let Some(&mapped_block_id) = block_manager.hash_to_block_id.get(&test_hash) {
        println!(
            "Retrieved block ID {} for hash {}",
            mapped_block_id, test_hash
        );
    }

    println!("Current state:");
    println!("  Total blocks: {}", block_manager.blocks.len());
    println!("  Free blocks: {:?}", block_manager.free_block_ids);
    println!("  Used blocks: {:?}", block_manager.used_block_ids);
    println!("  Hash mappings: {}", block_manager.hash_to_block_id.len());

    // Test block reset functionality
    println!("\n--- Block Reset Demo ---");
    if !block_manager.blocks.is_empty() {
        println!("Before reset - Block 0: {:?}", block_manager.blocks[0]);
        block_manager.blocks[0].reset();
        println!("After reset - Block 0: {:?}", block_manager.blocks[0]);
    }

    // Test new block allocation methods
    println!("\n--- Advanced Block Manager Demo ---");

    // Initialize a fresh block manager with proper block pool
    let mut advanced_manager = BlockManager::defaults();
    advanced_manager.initialize_blocks(10);
    println!(
        "Initialized block manager with {} blocks",
        advanced_manager.num_total_blocks()
    );
    println!("Free blocks: {}", advanced_manager.num_free_blocks());
    println!("Used blocks: {}", advanced_manager.num_used_blocks());

    // Test block allocation from pool
    if let Some(allocated_block) = advanced_manager.allocate_block_from_pool() {
        println!("Allocated block ID: {}", allocated_block.block_id());
        println!("Block ref count: {}", allocated_block.ref_count());
        allocated_block.update(55555, vec![1000, 2000, 3000]);
        println!(
            "Updated allocated block with tokens: {:?}",
            allocated_block.token_ids()
        );
    }

    println!(
        "After allocation - Free: {}, Used: {}",
        advanced_manager.num_free_blocks(),
        advanced_manager.num_used_blocks()
    );

    // Test block retrieval and hash mapping
    if let Some(block) = advanced_manager.get_block(0) {
        let hash = block.hash();
        advanced_manager.add_hash_mapping(hash, 0);
        println!("Added hash mapping: {} -> {}", hash, 0);

        if let Some(found_block_id) = advanced_manager.find_block_by_hash(hash) {
            println!("Found block ID {} for hash {}", found_block_id, hash);
        }
    }

    // Test block deallocation
    advanced_manager.deallocate_block(0);
    println!("Deallocated block 0");
    println!(
        "After deallocation - Free: {}, Used: {}",
        advanced_manager.num_free_blocks(),
        advanced_manager.num_used_blocks()
    );

    // Test reference counting
    if let Some(block) = advanced_manager.get_block_mut(1) {
        println!("Block 1 initial ref count: {}", block.ref_count());
        block.increment_ref_count();
        println!("Block 1 after increment: {}", block.ref_count());
        block.decrement_ref_count();
        println!("Block 1 after decrement: {}", block.ref_count());
    }

    // Test sequence-block integration
    println!("\n--- Sequence-Block Integration Demo ---");
    let tokens_per_block = Sequence::BLOCK_SIZE;
    println!("Tokens per block: {}", tokens_per_block);

    let large_token_sequence: Vec<u32> = (1..=300).collect();
    let large_sequence = Sequence::new(large_token_sequence, None);
    let expected_blocks = (large_sequence.len() + tokens_per_block - 1) / tokens_per_block;

    println!("Large sequence length: {}", large_sequence.len());
    println!("Expected number of blocks: {}", expected_blocks);

    // Demonstrate block access
    for block_idx in 0..expected_blocks {
        let block_tokens = large_sequence.block(block_idx);
        println!(
            "Block {}: {} tokens (first: {}, last: {})",
            block_idx,
            block_tokens.len(),
            block_tokens.first().unwrap_or(&0),
            block_tokens.last().unwrap_or(&0)
        );
    }

    println!("\n✅ All components initialized successfully!");
    println!("Run 'cargo test' to see comprehensive unit tests.");
}
