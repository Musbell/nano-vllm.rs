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
    pub block_id: usize,
    pub ref_count: i64,
    pub hash: i64,
    pub token_ids: Vec<i64>,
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
