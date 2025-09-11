use crate::engine::sequence::Sequence;
use crate::engine::sequence::SequenceTrait;

use nohash_hasher::BuildNoHashHasher;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

use xxhash_rust::xxh3::xxh3_64;

type FastMap<K, V> = FxHashMap<K, V>;
type NoHashMap<K, V> = std::collections::HashMap<K, V, BuildNoHashHasher<K>>;

const DEFAULT_REF_COUNT: i64 = 0;
const DEFAULT_HASH: i64 = -1;

pub trait BlockTrait {
    fn new(block_id: usize) -> Self;
    fn update(&mut self, hash: i64, token_ids: Vec<i64>);
    fn reset(&mut self);
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    block_id: usize,
    ref_count: i64,
    hash: i64,
    token_ids: Vec<i64>,
}

impl Block {
    pub const fn defaults() -> Self {
        Self {
            block_id: 0,
            ref_count: DEFAULT_REF_COUNT,
            hash: DEFAULT_HASH,
            token_ids: Vec::new(),
        }
    }
}

impl Default for Block {
    #[inline]
    fn default() -> Self {
        Self::defaults()
    }
}

impl BlockTrait for Block {
    #[inline]
    fn new(block_id: usize) -> Self {
        Self {
            block_id,
            ..Default::default()
        }
    }

    fn update(&mut self, hash: i64, token_ids: Vec<i64>) {
        self.hash = hash;
        self.token_ids = token_ids;
    }

    fn reset(&mut self) {
        self.ref_count = 1;
        self.hash = DEFAULT_HASH;
        self.token_ids = Vec::new();
    }
}

pub trait BlockManagerTrait {
    type Block;
    type Sequence;

    fn new() -> Self
    where
        Self: Sized;
    fn compute_hash(prefix: Option<u64>, token_ids: &[u64]) -> u64
    where
        Self: Sized;
    fn allocate_block(&mut self, block_id: usize) -> &mut Self::Block;
    fn deallocate_block(&mut self, block_id: usize);
    fn can_allocate(&self, seq: Self::Sequence) -> bool;
    fn allocate(&mut self, seq: &mut Self::Sequence);
    fn can_append(&self, seq: Self::Sequence) -> bool;
    fn may_append(&mut self, seq: &mut Self::Sequence);
}

pub struct BlockManager {
    pub block_size: usize,
    pub blocks: Vec<Block>,
    pub hash_to_block_id: FastMap<i64, usize>,
    pub free_block_ids: VecDeque<usize>,
    pub used_block_ids: FxHashSet<usize>,
}

impl BlockManagerTrait for BlockManager {
    type Block = Block;
    type Sequence = Sequence;

    fn new() -> Self {
        Self::defaults()
    }

    fn compute_hash(prefix: Option<u64>, token_ids: &[u64]) -> u64 {
        Self::compute_hash(prefix, token_ids)
    }

    fn allocate_block(&mut self, block_id: usize) -> &mut Self::Block {
        self.allocate_block(block_id)
    }

    fn deallocate_block(&mut self, block_id: usize) {
        self.deallocate_block(block_id)
    }

    fn can_allocate(&self, seq: Self::Sequence) -> bool {
        self.can_allocate(seq)
    }

    fn allocate(&mut self, seq: &mut Self::Sequence) {
        self.allocate(seq)
    }

    fn can_append(&self, seq: Self::Sequence) -> bool {
        self.can_append(seq)
    }

    fn may_append(&mut self, seq: &mut Self::Sequence) {
        self.may_append(seq)
    }
}

impl BlockManager {
    const BLOCK_SIZE: usize = 256;

    #[inline]
    pub fn defaults() -> Self {
        Self {
            block_size: Self::BLOCK_SIZE,
            blocks: Vec::new(),
            hash_to_block_id: FastMap::default(),
            free_block_ids: VecDeque::new(),
            used_block_ids: FxHashSet::default(),
        }
    }

    pub fn compute_hash(prefix: Option<u64>, token_ids: &[u64]) -> u64 {
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                token_ids.as_ptr() as *const u8,
                token_ids.len() * std::mem::size_of::<u64>(),
            )
        };

        if let Some(pref) = prefix {
            let mut data = Vec::with_capacity(8 + bytes.len());
            data.extend_from_slice(&pref.to_le_bytes());
            data.extend_from_slice(bytes);
            xxh3_64(&data)
        } else {
            xxh3_64(bytes)
        }
    }

    fn allocate_block(&mut self, block_id: usize) -> &mut Block {
        let block = &self.blocks[block_id];
        assert!(block.ref_count == 0, "Block is already in use");

        self.blocks[block_id].reset();

        if let Some(pos) = self.free_block_ids.iter().position(|&x| x == block_id) {
            self.free_block_ids.remove(pos);
        }

        self.used_block_ids.insert(block_id);

        &mut self.blocks[block_id]
    }

    fn deallocate_block(&mut self, block_id: usize) {
        assert!(self.blocks[block_id].ref_count != 0, "Block is not in use");
        self.blocks[block_id].ref_count = 0;
        self.used_block_ids.remove(&block_id);
        self.free_block_ids.push_back(block_id);
    }

    pub fn can_allocate(&self, seq: Sequence) -> bool {
        self.free_block_ids.len() >= seq.num_blocks()
    }

    pub fn allocate(&mut self, seq: &mut Sequence) {
        assert!(seq.block_table_is_empty(), "Block table should be empty");

        let mut h: Option<u64> = None;
        let mut cache_miss = false;

        (0..seq.num_blocks()).for_each(|i| {
            let token_ids: Vec<u32> = seq.block(i).to_vec();

            h = if token_ids.len() == Self::BLOCK_SIZE {
                let token_ids_u64: Vec<u64> = token_ids.par_iter().map(|&x| x as u64).collect();
                Some(Self::compute_hash(h, &token_ids_u64))
            } else {
                None
            };

            let mut block_id = h
                .and_then(|hash| self.hash_to_block_id.get(&(hash as i64)).copied())
                .unwrap_or(usize::MAX);

            if block_id == usize::MAX {
                cache_miss = true;
            } else {
                let block_token_ids: Vec<u32> = self.blocks[block_id]
                    .token_ids
                    .iter()
                    .map(|&x| x as u32)
                    .collect();
                if block_token_ids != token_ids {
                    cache_miss = true;
                }
            }

            if cache_miss {
                block_id = self.free_block_ids[0];
                let _block = self.allocate_block(block_id);
            } else {
                seq.add_cached_tokens(Self::BLOCK_SIZE);
                if self.used_block_ids.contains(&block_id) {
                    let block = &mut self.blocks[block_id];
                    block.ref_count += 1;
                } else {
                    let _block = self.allocate_block(block_id);
                }
            }

            if let Some(hash) = h {
                let token_ids_i64: Vec<i64> = token_ids.iter().map(|&x| x as i64).collect();
                self.blocks[block_id].update(hash as i64, token_ids_i64);
                self.hash_to_block_id.insert(hash as i64, block_id);
            }
            seq.push_block_id(block_id as u32);
        });
    }

    pub fn can_append(&self, seq: Sequence) -> bool {
        self.free_block_ids.len() >= (seq.len() % Self::BLOCK_SIZE == 1) as usize
    }

    pub fn may_append(&mut self, seq: &mut Sequence) {
        let block_table = seq.block_table().clone(); // Clone to avoid borrow conflicts
        let last_block_id = block_table[block_table.len() - 1] as usize;

        if seq.len() % Self::BLOCK_SIZE == 1 {
            assert!(self.blocks[last_block_id].hash != -1);
            let block_id = self.free_block_ids[0];
            let _block = self.allocate_block(block_id);
            seq.push_block_id(block_id as u32);
        } else if seq.len() % Self::BLOCK_SIZE == 0 {
            assert!(self.blocks[last_block_id].hash == -1);
            let token_ids: Vec<u32> = seq.block(seq.num_blocks() - 1).to_vec();
            let prefix = if block_table.len() > 1 {
                Some(self.blocks[block_table[block_table.len() - 2] as usize].hash as u64)
            } else {
                None
            };
            let token_ids_u64: Vec<u64> = token_ids.iter().map(|&x| x as u64).collect();
            let h = Self::compute_hash(prefix, &token_ids_u64);
            let token_ids_i64: Vec<i64> = token_ids.iter().map(|&x| x as i64).collect();
            self.blocks[last_block_id].update(h as i64, token_ids_i64);
            self.hash_to_block_id
                .insert(h as i64, self.blocks[last_block_id].block_id);
        } else {
            assert!(self.blocks[last_block_id].hash == -1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::sequence::Sequence;

    fn create_test_sequence(token_count: usize) -> Sequence {
        let tokens: Vec<u32> = (0..token_count).map(|i| i as u32).collect();
        Sequence::new(tokens, None)
    }

    fn create_test_block_manager() -> BlockManager {
        let mut manager = BlockManager::defaults();
        // Add some free block IDs for testing
        for i in 0..10 {
            manager.free_block_ids.push_back(i);
        }
        // Create some blocks
        for i in 0..10 {
            manager.blocks.push(Block::new(i));
        }
        manager
    }

    #[test]
    fn test_block_manager_creation() {
        let manager = BlockManager::defaults();
        assert_eq!(manager.block_size, BlockManager::BLOCK_SIZE);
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
        let mut manager = create_test_block_manager();
        let block_id = 0;

        let block = manager.allocate_block(block_id);
        assert_eq!(block.block_id, block_id);
        assert_eq!(block.ref_count, 1);
        assert!(manager.used_block_ids.contains(&block_id));
        assert!(!manager.free_block_ids.contains(&block_id));
    }

    #[test]
    fn test_deallocate_block() {
        let mut manager = create_test_block_manager();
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
        let mut manager = create_test_block_manager();
        let seq = create_test_sequence(512); // 2 blocks needed

        // Should be able to allocate when we have enough free blocks
        assert!(manager.can_allocate(seq.clone()));

        // Remove most free blocks
        manager.free_block_ids.clear();
        manager.free_block_ids.push_back(0);

        // Should not be able to allocate when we don't have enough free blocks
        let seq2 = create_test_sequence(512);
        assert!(!manager.can_allocate(seq2));
    }

    #[test]
    fn test_can_append() {
        let manager = create_test_block_manager();

        // Test case where seq.len() % BLOCK_SIZE == 1 (needs 1 free block)
        let seq1 = create_test_sequence(257); // 257 % 256 == 1
        assert!(manager.can_append(seq1));

        // Test case where seq.len() % BLOCK_SIZE != 1 (needs 0 free blocks)
        let seq2 = create_test_sequence(255); // 255 % 256 != 1
        assert!(manager.can_append(seq2));

        // Test with no free blocks but seq doesn't need new block
        let empty_manager = BlockManager::defaults();
        let seq3 = create_test_sequence(255);
        assert!(empty_manager.can_append(seq3));
    }

    #[test]
    fn test_allocate_full_blocks() {
        let mut manager = create_test_block_manager();
        let mut seq = create_test_sequence(512); // Exactly 2 full blocks

        // Should be able to allocate
        assert!(manager.can_allocate(seq.clone()));

        // Allocate the sequence
        manager.allocate(&mut seq);

        // Check that blocks were allocated
        assert_eq!(seq.block_table().len(), 2);
        assert_eq!(manager.free_block_ids.len(), 8); // Started with 10, used 2
    }

    #[test]
    fn test_allocate_partial_block() {
        let mut manager = create_test_block_manager();
        let mut seq = create_test_sequence(300); // 1 full block + 1 partial block

        manager.allocate(&mut seq);

        // Should allocate 2 blocks (1 full + 1 partial)
        assert_eq!(seq.block_table().len(), 2);
    }

    #[test]
    fn test_may_append_case_1() {
        // Test case: seq.len() % BLOCK_SIZE == 1
        let mut manager = create_test_block_manager();
        let mut seq = create_test_sequence(257); // 257 % 256 == 1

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
        let mut manager = create_test_block_manager();
        let mut seq = create_test_sequence(256); // 256 % 256 == 0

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
        let mut manager = create_test_block_manager();
        let mut seq = create_test_sequence(255); // 255 % 256 != 0 and != 1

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
            let seq = create_test_sequence(256);
            let _ = manager.can_allocate(seq.clone());
            let _ = manager.can_append(seq);
        }

        let manager = create_test_block_manager();
        test_with_trait(manager);
    }

    #[test]
    fn test_hash_consistency() {
        // Test that hash computation is consistent across calls
        let token_ids = vec![1u64, 2u64, 3u64];
        let prefix = Some(42u64);

        let hash1 = BlockManager::compute_hash(prefix, &token_ids);
        let hash2 = BlockManager::compute_hash(prefix, &token_ids);

        assert_eq!(hash1, hash2);
    }

    #[test]
    fn test_block_ref_count_management() {
        let mut manager = create_test_block_manager();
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
    fn test_empty_sequence() {
        let manager = create_test_block_manager();
        let seq = create_test_sequence(256);

        // Test trait methods
        assert!(manager.can_allocate(seq.clone()));
        assert!(manager.can_append(seq));
    }

    #[test]
    fn test_large_sequence() {
        let mut manager = create_test_block_manager();
        // Create more blocks for large sequence
        for i in 10..20 {
            manager.free_block_ids.push_back(i);
            manager.blocks.push(Block::new(i));
        }

        let mut seq = create_test_sequence(1000); // Multiple blocks

        assert!(manager.can_allocate(seq.clone()));
        manager.allocate(&mut seq);

        let expected_blocks = (1000 + BlockManager::BLOCK_SIZE - 1) / BlockManager::BLOCK_SIZE;
        assert_eq!(seq.block_table().len(), expected_blocks);
    }
}
