use nohash_hasher::BuildNoHashHasher;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

type FastMap<K, V> = FxHashMap<K, V>;
type NoHashMap<K, V> = std::collections::HashMap<K, V, BuildNoHashHasher>;

const DEFAULT_REF_COUNT: i64 = 0;
const DEFAULT_HASH: i64 = -1;

pub trait BlockTrait {
    fn new(block_id: usize) -> Self;
    fn update(&self, hash: i64, token_ids: Vec<i64>);
    fn reset(&self);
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

    fn update(&self, hash: i64, token_ids: Vec<i64>) {
        self.hash = hash;
        self.token_ids = token_ids;
    }

    fn reset(&self) {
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
    const BLOCK_SIZE: usize;

    #[inline]
    pub const fn defaults() -> Self {
        Self {}
    }
}
