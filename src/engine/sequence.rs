use crate::sampling_params::SamplingParams;
use serde::{Deserialize, Serialize, Serializer};
use std::ops::Index;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SequenceStatus {
    WAITING,
    RUNNING,
    FINISHED,
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub struct Sequence {
    pub seq_id: u64,
    pub status: SequenceStatus,
    pub token_ids: Vec<u32>,
    pub last_token: u32,
    pub num_tokens: usize,
    pub num_prompt_tokens: usize,
    pub num_cached_tokens: usize,
    pub block_table: Vec<u32>,
    pub temperature: f64,
    pub max_tokens: i64,
    pub ignore_eos: bool,
}

pub trait SequenceLike {
    // Associated const declared in the trait
    const BLOCK_SIZE: usize;

    // Behavior surface (no `pub` here)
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
        let last_token = *token_ids.last().unwrap();
        let num_tokens = token_ids.len();

        Self {
            seq_id: COUNTER.fetch_add(1, Ordering::Relaxed),
            status: SequenceStatus::WAITING,
            token_ids,
            last_token,
            num_tokens,
            num_prompt_tokens: num_tokens,
            num_cached_tokens: 0,
            block_table: Vec::new(),
            temperature: params.temperature,
            max_tokens: params.max_tokens,
            ignore_eos: params.ignore_eos,
        }
    }
}

impl SequenceLike for Sequence {
    const BLOCK_SIZE: usize = Sequence::BLOCK_SIZE;

    #[inline]
    fn len(&self) -> usize {
        self.num_tokens
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.num_tokens == 0
    }

    #[inline]
    fn is_finished(&self) -> bool {
        self.status == SequenceStatus::FINISHED
    }

    #[inline]
    fn num_completion_tokens(&self) -> usize {
        self.num_tokens.saturating_sub(self.num_prompt_tokens)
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
        let nb = if self.num_tokens == 0 {
            0
        } else {
            (self.num_tokens + Self::BLOCK_SIZE - 1) / Self::BLOCK_SIZE
        };
        if nb == 0 {
            0
        } else {
            self.num_tokens - (nb - 1) * Self::BLOCK_SIZE
        }
    }

    fn block(&self, i: usize) -> &[u32] {
        let nb = if self.num_tokens == 0 {
            0
        } else {
            (self.num_tokens + Self::BLOCK_SIZE - 1) / Self::BLOCK_SIZE
        };
        assert!(i < nb, "Block index out of bounds");
        let start = i * Self::BLOCK_SIZE;
        let end = ((i + 1) * Self::BLOCK_SIZE).min(self.token_ids.len());
        &self.token_ids[start..end]
    }

    fn append_token(&mut self, token_id: u32) {
        self.token_ids.push(token_id);
        self.last_token = token_id;
        self.num_tokens += 1;
    }
}

impl Index<usize> for Sequence {
    type Output = u32;

    fn index(&self, index: usize) -> &Self::Output {
        &self.token_ids[index]
    }
}

impl Serialize for Sequence {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        use serde::ser::SerializeTuple;
        let mut tuple = serializer.serialize_tuple(5)?;

        tuple.serialize_element(&self.num_tokens)?;
        tuple.serialize_element(&self.num_prompt_tokens)?;
        tuple.serialize_element(&self.num_cached_tokens)?;
        tuple.serialize_element(&self.block_table)?;

        // Compute directly to avoid relying on trait method dispatch here
        let num_completion = self.num_tokens.saturating_sub(self.num_prompt_tokens);
        if num_completion == 0 {
            tuple.serialize_element(&self.token_ids)?;
        } else {
            tuple.serialize_element(&self.last_token)?;
        }

        tuple.end()
    }
}
