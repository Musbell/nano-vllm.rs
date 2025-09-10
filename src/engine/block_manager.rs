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

pub struct BlockManager {
    pub block_size: usize,
    pub blocks: Vec<Block>,
    pub hash_to_block_id: FastMap<i64, usize>,
    pub free_block_ids: VecDeque<usize>,
    pub used_block_ids: FxHashSet<usize>,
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

        if let Some(pos) = self
            .free_block_ids
            .par_iter()
            .position_any(|&x| x == block_id)
        {
            self.free_block_ids.remove(pos);
        }

        self.used_block_ids.insert(block_id);

        &mut self.blocks[block_id]
    }

    pub fn initialize_blocks(&mut self, num_blocks: usize) {
        self.blocks = (0..num_blocks).map(Block::new).collect();
        self.free_block_ids = (0..num_blocks).collect();
        self.used_block_ids = FxHashSet::default();
        self.hash_to_block_id = FastMap::default();
    }

    pub fn num_total_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn num_free_blocks(&self) -> usize {
        self.free_block_ids.len()
    }

    pub fn num_used_blocks(&self) -> usize {
        self.used_block_ids.len()
    }

    pub fn allocate_block_from_pool(&mut self) -> Option<&mut Block> {
        if let Some(block_id) = self.free_block_ids.pop_front() {
            self.used_block_ids.insert(block_id);
            Some(&mut self.blocks[block_id])
        } else {
            None
        }
    }

    pub fn get_block(&self, block_id: usize) -> Option<&Block> {
        self.blocks.get(block_id)
    }

    pub fn add_hash_mapping(&mut self, hash: i64, block_id: usize) {
        self.hash_to_block_id.insert(hash, block_id);
    }

    pub fn find_block_by_hash(&self, hash: i64) -> Option<usize> {
        self.hash_to_block_id.get(&hash).copied()
    }

    pub fn deallocate_block(&mut self, block_id: usize) {
        if self.used_block_ids.remove(&block_id) {
            self.free_block_ids.push_back(block_id);
        }
    }

    pub fn get_block_mut(&mut self, block_id: usize) -> Option<&mut Block> {
        self.blocks.get_mut(block_id)
    }
}

impl Block {
    pub fn block_id(&self) -> usize {
        self.block_id
    }

    pub fn ref_count(&self) -> i64 {
        self.ref_count
    }

    pub fn token_ids(&self) -> &Vec<i64> {
        &self.token_ids
    }

    pub fn hash(&self) -> i64 {
        self.hash
    }

    pub fn increment_ref_count(&mut self) {
        self.ref_count += 1;
    }

    pub fn decrement_ref_count(&mut self) {
        self.ref_count -= 1;
    }
}
