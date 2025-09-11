use nano_vllm_rs::engine::block_manager::{Block, BlockManager, BlockManagerTrait};
use nano_vllm_rs::engine::sequence::Sequence;

mod common;
use common::{
    assertions, block_manager_helpers, constants, data_generators, scenarios, sequence_helpers,
};

#[test]
fn test_block_manager_creation() {
    let manager = BlockManager::defaults();
    assert_eq!(manager.block_size, constants::BLOCK_SIZE);
    assert_eq!(manager.blocks.len(), 0);
    assert_eq!(manager.free_block_ids.len(), 0);
    assert_eq!(manager.used_block_ids.len(), 0);
    assert_eq!(manager.hash_to_block_id.len(), 0);
}

#[test]
fn test_compute_hash() {
    let token_ids = vec![1u64, 2u64, 3u64, 4u64];
    let hash1 = BlockManager::compute_hash(None, &token_ids);
    let hash2 = BlockManager::compute_hash(None, &token_ids);

    // Same inputs should produce same hash
    assert_eq!(hash1, hash2);

    // Different inputs should produce different hash
    let different_tokens = vec![5u64, 6u64, 7u64, 8u64];
    let hash3 = BlockManager::compute_hash(None, &different_tokens);
    assert_ne!(hash1, hash3);

    // Test with prefix
    let hash_with_prefix = BlockManager::compute_hash(Some(42), &token_ids);
    assert_ne!(hash1, hash_with_prefix);
}

#[test]
fn test_allocate_block() {
    let mut manager = block_manager_helpers::create_test_block_manager();
    let block_id = 0;

    let block = manager.allocate_block(block_id);
    assert_eq!(block.block_id, block_id);
    assert_eq!(block.ref_count, 1);
    assert!(manager.used_block_ids.contains(&block_id));
    assert!(!manager.free_block_ids.contains(&block_id));
}

#[test]
fn test_deallocate_block() {
    let mut manager = block_manager_helpers::create_test_block_manager();
    let block_id = 0;

    // First allocate a block
    manager.allocate_block(block_id);
    assert!(manager.used_block_ids.contains(&block_id));

    // Then deallocate it
    manager.deallocate_block(block_id);
    assert!(!manager.used_block_ids.contains(&block_id));
    assert!(manager.free_block_ids.contains(&block_id));
    assert_eq!(manager.blocks[block_id].ref_count, 0);
}

#[test]
fn test_can_allocate() {
    let mut manager = block_manager_helpers::create_test_block_manager();
    let seq = sequence_helpers::create_test_sequence(512); // 2 blocks needed

    // Should be able to allocate when we have enough free blocks
    assert!(manager.can_allocate(seq.clone()));

    // Remove most free blocks
    manager.free_block_ids.clear();
    manager.free_block_ids.push_back(0);

    // Should not be able to allocate when we don't have enough free blocks
    let seq2 = sequence_helpers::create_test_sequence(512);
    assert!(!manager.can_allocate(seq2));
}

#[test]
fn test_can_append() {
    let manager = block_manager_helpers::create_test_block_manager();

    // Test case where seq.len() % BLOCK_SIZE == 1 (needs 1 free block)
    let seq1 = sequence_helpers::create_test_sequence(257); // 257 % 256 == 1
    assert!(manager.can_append(seq1));

    // Test case where seq.len() % BLOCK_SIZE != 1 (needs 0 free blocks)
    let seq2 = sequence_helpers::create_test_sequence(255); // 255 % 256 != 1
    assert!(manager.can_append(seq2));

    // Test with no free blocks but seq doesn't need new block
    let empty_manager = block_manager_helpers::create_empty_block_manager();
    let seq3 = sequence_helpers::create_test_sequence(255);
    assert!(empty_manager.can_append(seq3));
}

#[test]
fn test_allocate_full_blocks() {
    let mut manager = block_manager_helpers::create_test_block_manager();
    let mut seq = sequence_helpers::create_sequence_with_full_blocks(2); // Exactly 2 full blocks

    // Should be able to allocate
    assert!(manager.can_allocate(seq.clone()));

    // Allocate the sequence
    manager.allocate(&mut seq);

    // Check that blocks were allocated
    assertions::assert_sequence_blocks(&seq, 2);
    assertions::assert_block_manager_capacity(&manager, 8, 2); // Started with 10, used 2
}

#[test]
fn test_allocate_partial_block() {
    let mut manager = block_manager_helpers::create_test_block_manager();
    let mut seq = sequence_helpers::create_sequence_with_partial_block(1, 44); // 1 full block + 1 partial block

    manager.allocate(&mut seq);

    // Should allocate 2 blocks (1 full + 1 partial)
    assertions::assert_sequence_blocks(&seq, 2);
}

#[test]
fn test_may_append_case_1() {
    // Test case: seq.len() % BLOCK_SIZE == 1
    let mut manager = block_manager_helpers::create_test_block_manager();
    let mut seq = sequence_helpers::create_test_sequence(257); // 257 % 256 == 1

    // Set up a block table with one block
    seq.push_block_id(0);
    manager.blocks[0].hash = 42; // hash != -1

    let initial_block_count = seq.block_table().len();
    manager.may_append(&mut seq);

    // Should have allocated a new block
    assert_eq!(seq.block_table().len(), initial_block_count + 1);
}

#[test]
fn test_may_append_case_2() {
    // Test case: seq.len() % BLOCK_SIZE == 0
    let mut manager = block_manager_helpers::create_test_block_manager();
    let mut seq = sequence_helpers::create_sequence_with_full_blocks(1); // 256 % 256 == 0

    // Set up a block table with one block
    seq.push_block_id(0);
    manager.blocks[0].hash = -1; // hash == -1

    manager.may_append(&mut seq);

    // Should have updated the block with hash
    assert_ne!(manager.blocks[0].hash, -1);
    assert!(
        manager
            .hash_to_block_id
            .contains_key(&manager.blocks[0].hash)
    );
}

#[test]
fn test_may_append_case_3() {
    // Test case: seq.len() % BLOCK_SIZE != 0 and != 1
    let mut manager = block_manager_helpers::create_test_block_manager();
    let mut seq = sequence_helpers::create_test_sequence(255); // 255 % 256 != 0 and != 1

    // Set up a block table with one block
    seq.push_block_id(0);
    manager.blocks[0].hash = -1; // hash == -1

    let initial_hash = manager.blocks[0].hash;
    manager.may_append(&mut seq);

    // Hash should remain unchanged
    assert_eq!(manager.blocks[0].hash, initial_hash);
}

#[test]
fn test_block_manager_trait_implementation() {
    // Test that BlockManager implements BlockManagerTrait correctly
    fn test_with_trait<T: BlockManagerTrait<Block = Block, Sequence = Sequence>>(manager: T) {
        let seq = sequence_helpers::create_sequence_with_full_blocks(1);
        let _ = manager.can_allocate(seq.clone());
        let _ = manager.can_append(seq);
    }

    let manager = block_manager_helpers::create_test_block_manager();
    test_with_trait(manager);
}

#[test]
fn test_hash_consistency() {
    // Test that hash computation is consistent across calls
    let token_ids = vec![1u64, 2u64, 3u64];
    let prefix = Some(42u64);

    let hash1 = BlockManager::compute_hash(prefix, &token_ids);
    let hash2 = BlockManager::compute_hash(prefix, &token_ids);

    assertions::assert_hash_consistency(&token_ids, prefix);
}

#[test]
fn test_block_ref_count_management() {
    let mut manager = block_manager_helpers::create_test_block_manager();
    let block_id = 0;

    // Initially ref_count should be 0
    assert_eq!(manager.blocks[block_id].ref_count, 0);

    // After allocation, ref_count should be 1
    manager.allocate_block(block_id);
    assert_eq!(manager.blocks[block_id].ref_count, 1);

    // After deallocation, ref_count should be 0
    manager.deallocate_block(block_id);
    assert_eq!(manager.blocks[block_id].ref_count, 0);
}

#[test]
fn test_sequence_integration() {
    let manager = block_manager_helpers::create_test_block_manager();
    let seq = sequence_helpers::create_sequence_with_full_blocks(1);

    // Test trait methods
    assert!(manager.can_allocate(seq.clone()));
    assert!(manager.can_append(seq));
}

#[test]
fn test_large_sequence() {
    let mut manager = block_manager_helpers::create_large_block_manager();
    let mut seq = sequence_helpers::create_test_sequence(constants::LARGE_SEQUENCE_SIZE);

    assert!(manager.can_allocate(seq.clone()));
    manager.allocate(&mut seq);

    let expected_blocks =
        (constants::LARGE_SEQUENCE_SIZE + constants::BLOCK_SIZE - 1) / constants::BLOCK_SIZE;
    assertions::assert_sequence_blocks(&seq, expected_blocks);
}

#[test]
fn test_end_to_end_allocation_workflow() {
    let scenario = scenarios::AllocationTestScenario::new(384);
    let mut manager = scenario.manager;
    let mut seq = scenario.sequence;

    // Test the full workflow
    assert!(manager.can_allocate(seq.clone()));

    manager.allocate(&mut seq);

    // Verify allocation results
    assertions::assert_sequence_blocks(&seq, 2); // 1 full + 1 partial block
    assertions::assert_block_manager_capacity(&manager, 8, 2); // 10 - 2 = 8

    // Test append capability
    assert!(manager.can_append(seq.clone()));

    // Test may_append for different cases
    manager.may_append(&mut seq);
}
