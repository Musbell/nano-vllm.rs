//! Common test utilities shared across integration tests.
//!
//! This module provides helper functions, constants, and utilities
//! to reduce code duplication in test files and make tests more maintainable.

use nano_vllm_rs::engine::block_manager::{Block, BlockManager, BlockManagerTrait, BlockTrait};
use nano_vllm_rs::engine::sequence::{Sequence, SequenceTrait};
use nano_vllm_rs::sampling_params::SamplingParams;

/// Common test constants
pub mod constants {
    pub const BLOCK_SIZE: usize = 256;
    pub const DEFAULT_TEST_TOKENS: usize = 100;
    pub const LARGE_SEQUENCE_SIZE: usize = 1000;
    pub const SMALL_SEQUENCE_SIZE: usize = 10;
}

/// Sequence creation helpers
pub mod sequence_helpers {
    use super::*;

    /// Create a test sequence with a specified number of tokens (0, 1, 2, ..., token_count-1)
    pub fn create_test_sequence(token_count: usize) -> Sequence {
        let tokens: Vec<u32> = (0..token_count).map(|i| i as u32).collect();
        Sequence::new(tokens, None)
    }

    /// Create a test sequence with custom token values
    pub fn create_test_sequence_with_tokens(tokens: Vec<u32>) -> Sequence {
        Sequence::new(tokens, None)
    }

    /// Create a test sequence with custom sampling parameters
    pub fn create_test_sequence_with_params(tokens: Vec<u32>, params: SamplingParams) -> Sequence {
        Sequence::new(tokens, Some(params))
    }

    /// Create a sequence that exactly fills N complete blocks
    pub fn create_sequence_with_full_blocks(block_count: usize) -> Sequence {
        let token_count = block_count * constants::BLOCK_SIZE;
        create_test_sequence(token_count)
    }

    /// Create a sequence with N complete blocks plus some partial tokens
    pub fn create_sequence_with_partial_block(
        full_blocks: usize,
        partial_tokens: usize,
    ) -> Sequence {
        let token_count = full_blocks * constants::BLOCK_SIZE + partial_tokens;
        create_test_sequence(token_count)
    }

    /// Create a minimal sequence for testing edge cases
    pub fn create_minimal_sequence() -> Sequence {
        create_test_sequence_with_tokens(vec![42])
    }

    /// Create an empty-like sequence (single token to avoid panics)
    pub fn create_empty_like_sequence() -> Sequence {
        create_test_sequence_with_tokens(vec![0])
    }
}

/// BlockManager creation helpers
pub mod block_manager_helpers {
    use super::*;

    /// Create a test block manager with pre-allocated blocks and free block IDs
    pub fn create_test_block_manager() -> BlockManager {
        create_block_manager_with_capacity(10)
    }

    /// Create a block manager with a specific number of free blocks
    pub fn create_block_manager_with_capacity(capacity: usize) -> BlockManager {
        let mut manager = BlockManager::defaults();

        // Add free block IDs
        for i in 0..capacity {
            manager.free_block_ids.push_back(i);
        }

        // Create corresponding blocks
        for i in 0..capacity {
            manager.blocks.push(Block::new(i));
        }

        manager
    }

    /// Create a block manager with no free blocks (for testing allocation failures)
    pub fn create_empty_block_manager() -> BlockManager {
        BlockManager::defaults()
    }

    /// Create a block manager suitable for large sequences
    pub fn create_large_block_manager() -> BlockManager {
        create_block_manager_with_capacity(20)
    }
}

/// Test data generators
pub mod data_generators {
    use super::*;

    /// Generate a sequence of consecutive tokens starting from a base value
    pub fn generate_consecutive_tokens(start: u32, count: usize) -> Vec<u32> {
        (start..start + count as u32).collect()
    }

    /// Generate a sequence of random-like tokens (deterministic for testing)
    pub fn generate_pseudo_random_tokens(count: usize, seed: u32) -> Vec<u32> {
        (0..count)
            .map(|i| (seed.wrapping_mul(31).wrapping_add(i as u32)) % 10000)
            .collect()
    }

    /// Generate tokens that will result in specific block boundaries
    pub fn generate_tokens_for_blocks(full_blocks: usize, partial_tokens: usize) -> Vec<u32> {
        let total_tokens = full_blocks * constants::BLOCK_SIZE + partial_tokens;
        generate_consecutive_tokens(1, total_tokens)
    }

    /// Generate sampling parameters for testing
    pub fn create_test_sampling_params() -> SamplingParams {
        SamplingParams::new(0.8, 100, false)
    }

    /// Generate various sampling parameter combinations for comprehensive testing
    pub fn generate_sampling_params_variants() -> Vec<SamplingParams> {
        vec![
            SamplingParams::new(0.1, 10, false),
            SamplingParams::new(0.5, 50, false),
            SamplingParams::new(1.0, 100, true),
            SamplingParams::new(1.5, 200, false),
            SamplingParams::new(2.0, -1, true),
        ]
    }
}

/// Assertion helpers for common test patterns
pub mod assertions {
    use super::*;

    /// Assert that a sequence has the expected number of blocks
    pub fn assert_sequence_blocks(seq: &Sequence, expected_blocks: usize) {
        assert_eq!(
            seq.num_blocks(),
            expected_blocks,
            "Sequence should have {} blocks, but has {}",
            expected_blocks,
            seq.num_blocks()
        );
    }

    /// Assert that a sequence's last block has the expected number of tokens
    pub fn assert_last_block_tokens(seq: &Sequence, expected_tokens: usize) {
        assert_eq!(
            seq.last_block_num_tokens(),
            expected_tokens,
            "Last block should have {} tokens, but has {}",
            expected_tokens,
            seq.last_block_num_tokens()
        );
    }

    /// Assert that two sequences are equivalent in structure but have different IDs
    pub fn assert_sequences_equivalent_but_distinct(seq1: &Sequence, seq2: &Sequence) {
        assert_ne!(seq1.id(), seq2.id(), "Sequences should have different IDs");
        assert_eq!(seq1.len(), seq2.len(), "Sequences should have same length");
        assert_eq!(
            seq1.num_blocks(),
            seq2.num_blocks(),
            "Sequences should have same block count"
        );
    }

    /// Assert that a block manager has the expected capacity
    pub fn assert_block_manager_capacity(
        manager: &BlockManager,
        expected_free: usize,
        expected_used: usize,
    ) {
        assert_eq!(
            manager.free_block_ids.len(),
            expected_free,
            "Manager should have {} free blocks, but has {}",
            expected_free,
            manager.free_block_ids.len()
        );
        assert_eq!(
            manager.used_block_ids.len(),
            expected_used,
            "Manager should have {} used blocks, but has {}",
            expected_used,
            manager.used_block_ids.len()
        );
    }

    /// Assert that hash computation is consistent
    pub fn assert_hash_consistency(token_ids: &[u64], prefix: Option<u64>) {
        let hash1 = BlockManager::compute_hash(prefix, token_ids);
        let hash2 = BlockManager::compute_hash(prefix, token_ids);
        assert_eq!(hash1, hash2, "Hash computation should be consistent");
    }
}

/// Mock objects and test doubles
pub mod mocks {
    use super::*;

    /// Create a sequence with predetermined behavior for testing
    pub fn create_mock_sequence_for_allocation_test() -> Sequence {
        // Create a sequence that will test various allocation scenarios
        sequence_helpers::create_sequence_with_partial_block(2, 50)
    }

    /// Create a block manager in a specific state for testing
    pub fn create_partially_allocated_manager() -> BlockManager {
        let mut manager = block_manager_helpers::create_test_block_manager();

        // Allocate a few blocks to simulate real usage
        let _ = manager.allocate_block(0);
        let _ = manager.allocate_block(1);

        manager
    }
}

/// Test scenario builders
pub mod scenarios {
    use super::*;

    /// Create a complete test scenario for allocation testing
    pub struct AllocationTestScenario {
        pub manager: BlockManager,
        pub sequence: Sequence,
        pub expected_blocks: usize,
    }

    impl AllocationTestScenario {
        pub fn new(token_count: usize) -> Self {
            let manager = block_manager_helpers::create_test_block_manager();
            let sequence = sequence_helpers::create_test_sequence(token_count);
            let expected_blocks = (token_count + constants::BLOCK_SIZE - 1) / constants::BLOCK_SIZE;

            Self {
                manager,
                sequence,
                expected_blocks,
            }
        }

        pub fn large_sequence() -> Self {
            Self::new(constants::LARGE_SEQUENCE_SIZE)
        }

        pub fn small_sequence() -> Self {
            Self::new(constants::SMALL_SEQUENCE_SIZE)
        }

        pub fn boundary_sequence() -> Self {
            Self::new(constants::BLOCK_SIZE)
        }

        pub fn over_boundary_sequence() -> Self {
            Self::new(constants::BLOCK_SIZE + 1)
        }
    }

    /// Create test scenarios for append operations
    pub struct AppendTestScenario {
        pub manager: BlockManager,
        pub sequence: Sequence,
        pub should_need_new_block: bool,
    }

    impl AppendTestScenario {
        pub fn new_block_needed() -> Self {
            let manager = block_manager_helpers::create_test_block_manager();
            let sequence = sequence_helpers::create_test_sequence(257); // 257 % 256 == 1

            Self {
                manager,
                sequence,
                should_need_new_block: true,
            }
        }

        pub fn no_new_block_needed() -> Self {
            let manager = block_manager_helpers::create_test_block_manager();
            let sequence = sequence_helpers::create_test_sequence(255); // 255 % 256 != 1

            Self {
                manager,
                sequence,
                should_need_new_block: false,
            }
        }

        pub fn at_boundary() -> Self {
            let manager = block_manager_helpers::create_test_block_manager();
            let sequence = sequence_helpers::create_test_sequence(256); // 256 % 256 == 0

            Self {
                manager,
                sequence,
                should_need_new_block: false,
            }
        }
    }
}

/// Performance test utilities
pub mod performance {
    use super::*;
    use std::time::{Duration, Instant};

    /// Measure the execution time of a function
    pub fn measure_execution_time<F, R>(f: F) -> (R, Duration)
    where
        F: FnOnce() -> R,
    {
        let start = Instant::now();
        let result = f();
        let duration = start.elapsed();
        (result, duration)
    }

    /// Create a large sequence for performance testing
    pub fn create_performance_test_sequence() -> Sequence {
        sequence_helpers::create_test_sequence(10000)
    }

    /// Create a block manager suitable for performance testing
    pub fn create_performance_test_manager() -> BlockManager {
        block_manager_helpers::create_block_manager_with_capacity(100)
    }
}

/// Utility functions for test validation
pub mod validation {
    use super::*;

    /// Validate that a sequence is in a consistent state
    pub fn validate_sequence_consistency(seq: &Sequence) {
        assert!(
            !seq.is_empty() || seq.len() == 0,
            "Empty sequences should have length 0"
        );
        assert!(
            seq.num_blocks() > 0 || seq.len() == 0,
            "Non-empty sequences should have blocks"
        );

        if seq.len() > 0 {
            let expected_blocks = (seq.len() + constants::BLOCK_SIZE - 1) / constants::BLOCK_SIZE;
            assert_eq!(
                seq.num_blocks(),
                expected_blocks,
                "Block count calculation mismatch"
            );
        }
    }

    /// Validate that a block manager is in a consistent state
    pub fn validate_block_manager_consistency(manager: &BlockManager) {
        let total_blocks = manager.blocks.len();
        let free_blocks = manager.free_block_ids.len();
        let used_blocks = manager.used_block_ids.len();

        assert!(
            free_blocks + used_blocks <= total_blocks,
            "Free + used blocks cannot exceed total blocks"
        );
    }
}
