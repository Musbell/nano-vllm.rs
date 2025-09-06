use crate::sampling_params::SamplingParams;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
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

impl Sequence {
    const BLOCK_SIZE: usize = 256;

    pub fn new(token_ids: Vec<u32>, sampling_params: Option<SamplingParams>) -> Self {
        let params = sampling_params.unwrap_or_default();
        let last_token = *token_ids.last().expect("token_ids cannot be empty");
        let num_tokens = token_ids.len();

        Self {
            seq_id: COUNTER.fetch_add(1, Ordering::Relaxed),
            status: SequenceStatus::WAITING,
            token_ids: token_ids.clone(), // equivalent to copy()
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

    pub fn len(&self) -> usize {
        self.num_tokens
    }

    pub fn is_empty(&self) -> bool {
        self.num_tokens == 0
    }

    pub fn is_finished(&self) -> bool {
        self.status == SequenceStatus::FINISHED
    }

    pub fn num_completion_tokens(&self) -> usize {
        self.num_tokens - self.num_prompt_tokens
    }

    pub fn prompt_token_ids(&self) -> &[u32] {
        &self.token_ids[..self.num_prompt_tokens]
    }

    pub fn completion_token_ids(&self) -> &[u32] {
        &self.token_ids[self.num_prompt_tokens..]
    }

    pub fn num_cached_blocks(&self) -> usize {
        self.num_cached_tokens / Self::BLOCK_SIZE
    }

    pub fn num_blocks(&self) -> usize {
        (self.num_tokens + Self::BLOCK_SIZE - 1) / Self::BLOCK_SIZE
    }

    pub fn last_block_num_tokens(&self) -> usize {
        self.num_tokens - (self.num_blocks() - 1) * Self::BLOCK_SIZE
    }

    pub fn block(&self, i: usize) -> &[u32] {
        assert!(i < self.num_blocks(), "Block index out of bounds");
        let start = i * Self::BLOCK_SIZE;
        let end = ((i + 1) * Self::BLOCK_SIZE).min(self.token_ids.len());
        &self.token_ids[start..end]
    }

    pub fn append_token(&mut self, token_id: u32) {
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

        if self.num_completion_tokens() == 0 {
            tuple.serialize_element(&self.token_ids)?;
        } else {
            tuple.serialize_element(&self.last_token)?;
        }

        tuple.end()
    }
}
