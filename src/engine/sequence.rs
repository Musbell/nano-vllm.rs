use crate::sampling_params::SamplingParams;
use std::ops::Index;
use std::sync::atomic::{AtomicU64, Ordering};

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SequenceStatus {
    Waiting,
    Running,
    Finished,
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug)]
pub struct Sequence {
    seq_id: u64,
    status: SequenceStatus,
    token_ids: Vec<u32>,
    num_prompt_tokens: usize,
    num_cached_tokens: usize,
    block_table: Vec<u32>,
    temperature: f64,
    max_tokens: i64,
    ignore_eos: bool,
}

pub trait SequenceLike {
    const BLOCK_SIZE: usize;

    fn len(&self) -> usize;
    fn is_empty(&self) -> bool;
    fn is_finished(&self) -> bool;
    fn num_completion_tokens(&self) -> usize;
    fn prompt_token_ids(&self) -> &[u32];
    fn completion_token_ids(&self) -> &[u32];
    fn num_cached_blocks(&self) -> usize;
    fn last_block_num_tokens(&self) -> usize;
    fn block(&self, i: usize) -> &[u32];
    fn append_token(&mut self, token_id: u32);
}

impl Sequence {
    pub const BLOCK_SIZE: usize = 256;

    pub fn new(token_ids: Vec<u32>, sampling_params: Option<SamplingParams>) -> Self {
        assert!(!token_ids.is_empty(), "token_ids cannot be empty");

        let params = sampling_params.unwrap_or_default();
        let num_prompt_tokens = token_ids.len();

        Self {
            seq_id: COUNTER.fetch_add(1, Ordering::Relaxed),
            status: SequenceStatus::Waiting,
            token_ids,
            num_prompt_tokens,
            num_cached_tokens: 0,
            block_table: Vec::new(),
            temperature: params.temperature,
            max_tokens: params.max_tokens,
            ignore_eos: params.ignore_eos,
        }
    }

    // --- Small accessors (inline is fine here) ---
    #[inline]
    pub fn id(&self) -> u64 {
        self.seq_id
    }
    #[inline]
    pub fn status(&self) -> SequenceStatus {
        self.status
    }
    #[inline]
    pub fn temperature(&self) -> f64 {
        self.temperature
    }
    #[inline]
    pub fn max_tokens(&self) -> i64 {
        self.max_tokens
    }
    #[inline]
    pub fn ignore_eos(&self) -> bool {
        self.ignore_eos
    }
    #[inline]
    pub fn last_token(&self) -> Option<u32> {
        self.token_ids.last().copied()
    }
}

impl SequenceLike for Sequence {
    const BLOCK_SIZE: usize = Sequence::BLOCK_SIZE;

    #[inline]
    fn len(&self) -> usize {
        self.token_ids.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.token_ids.is_empty()
    }

    #[inline]
    fn is_finished(&self) -> bool {
        self.status == SequenceStatus::Finished
    }

    #[inline]
    fn num_completion_tokens(&self) -> usize {
        self.len().saturating_sub(self.num_prompt_tokens)
    }

    #[inline]
    fn prompt_token_ids(&self) -> &[u32] {
        &self.token_ids[..self.num_prompt_tokens]
    }

    #[inline]
    fn completion_token_ids(&self) -> &[u32] {
        &self.token_ids[self.num_prompt_tokens..]
    }

    #[inline]
    fn num_cached_blocks(&self) -> usize {
        self.num_cached_tokens / Self::BLOCK_SIZE
    }

    #[inline]
    fn last_block_num_tokens(&self) -> usize {
        let len = self.len();
        if len == 0 {
            0
        } else {
            (len - 1) % Self::BLOCK_SIZE + 1
        }
    }

    fn block(&self, i: usize) -> &[u32] {
        let len = self.len();
        let nb = if len == 0 {
            0
        } else {
            (len + Self::BLOCK_SIZE - 1) / Self::BLOCK_SIZE
        };
        assert!(i < nb, "Block index out of bounds");
        let start = i * Self::BLOCK_SIZE;
        let end = (start + Self::BLOCK_SIZE).min(len);
        &self.token_ids[start..end]
    }

    fn append_token(&mut self, token_id: u32) {
        // (Optionally enforce max_tokens/ignore_eos here)
        self.token_ids.push(token_id);
    }
}

impl Index<usize> for Sequence {
    type Output = u32;
    fn index(&self, index: usize) -> &Self::Output {
        &self.token_ids[index]
    }
}
