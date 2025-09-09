const DEFAULT_REF_COUNT: i64 = 0;
const DEFAULT_HASH: i64 = -1;

trait BlockTrait {
    fn new(block_id: i64) -> Self;
    fn update(&self, hash: i64, token_ids: Vec<i64>);
    fn reset(&self);
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Block {
    block_id: i64,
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
    fn new(block_id: i64) -> Self {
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

struct BlockManager {}
