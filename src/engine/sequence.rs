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

#[derive(Debug, Clone)]
pub struct Sequence {
    seq_id: u64,
    status: SequenceStatus,
    token_ids: Vec<u32>,
    last_token: u32,
    num_tokens: usize,
    num_prompt_tokens: usize,
    num_cached_tokens: usize,
    block_table: Vec<u32>,
    temperature: f64,
    max_tokens: i64,
    ignore_eos: bool,
}

pub trait SequenceTrait {
    const BLOCK_SIZE: usize;

    fn len(&self) -> usize;
    fn is_empty(&self) -> bool;
    fn is_finished(&self) -> bool;
    fn num_completion_tokens(&self) -> usize;
    fn prompt_token_ids(&self) -> &[u32];
    fn completion_token_ids(&self) -> &[u32];
    fn num_cached_blocks(&self) -> usize;
    fn num_blocks(&self) -> usize;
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
        let last_token = token_ids[token_ids.len() - 1];

        Self {
            seq_id: COUNTER.fetch_add(1, Ordering::Relaxed),
            status: SequenceStatus::Waiting,
            last_token,
            token_ids,
            num_tokens: num_prompt_tokens,
            num_prompt_tokens,
            num_cached_tokens: 0,
            block_table: Vec::new(),
            temperature: params.temperature,
            max_tokens: params.max_tokens,
            ignore_eos: params.ignore_eos,
        }
    }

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

    #[inline]
    pub fn block_table_is_empty(&self) -> bool {
        self.block_table.is_empty()
    }

    #[inline]
    pub fn push_block_id(&mut self, block_id: u32) {
        self.block_table.push(block_id);
    }

    #[inline]
    pub fn add_cached_tokens(&mut self, count: usize) {
        self.num_cached_tokens += count;
    }

    #[inline]
    pub fn get_num_cached_tokens(&self) -> usize {
        self.num_cached_tokens
    }

    #[inline]
    pub fn block_table(&self) -> &Vec<u32> {
        &self.block_table
    }
}

impl SequenceTrait for Sequence {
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
    fn num_blocks(&self) -> usize {
        (self.num_tokens + Self::BLOCK_SIZE - 1) / Self::BLOCK_SIZE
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
        self.token_ids.push(token_id);
    }
}

impl Index<usize> for Sequence {
    type Output = u32;
    fn index(&self, index: usize) -> &Self::Output {
        &self.token_ids[index]
    }
}

#[cfg(test)]
mod tests {
    //! Comprehensive unit tests for the sequence module.
    //!
    //! This test suite covers:
    //! - SequenceStatus enum functionality and equality
    //! - Sequence struct construction and validation
    //! - All getter methods and field access
    //! - SequenceTrait trait implementation and all methods
    //! - Block-based operations and calculations
    //! - Token manipulation and indexing
    //! - Atomic ID generation and uniqueness
    //! - Edge cases and boundary conditions
    //! - Error handling for invalid operations

    use super::*;
    use crate::sampling_params::SamplingParams;

    #[test]
    fn test_sequence_status_variants() {
        let waiting = SequenceStatus::Waiting;
        let running = SequenceStatus::Running;
        let finished = SequenceStatus::Finished;

        assert_eq!(waiting, SequenceStatus::Waiting);
        assert_eq!(running, SequenceStatus::Running);
        assert_eq!(finished, SequenceStatus::Finished);

        assert_ne!(waiting, running);
        assert_ne!(running, finished);
        assert_ne!(waiting, finished);
    }

    #[test]
    fn test_sequence_status_debug() {
        let status = SequenceStatus::Running;
        let debug_str = format!("{:?}", status);
        assert_eq!(debug_str, "Running");
    }

    #[test]
    fn test_sequence_status_clone_copy() {
        let original = SequenceStatus::Finished;
        let cloned = original.clone();
        let copied = original;

        assert_eq!(original, cloned);
        assert_eq!(original, copied);
        assert_eq!(cloned, copied);
    }

    #[test]
    fn test_sequence_new_with_default_params() {
        let token_ids = vec![1, 2, 3, 4, 5];
        let sequence = Sequence::new(token_ids.clone(), None);

        assert_eq!(sequence.len(), 5);
        assert_eq!(sequence.status(), SequenceStatus::Waiting);
        assert_eq!(sequence.temperature(), 1.0); // DEFAULT_TEMPERATURE
        assert_eq!(sequence.max_tokens(), 64); // DEFAULT_MAX_TOKENS
        assert_eq!(sequence.ignore_eos(), false);
        assert_eq!(sequence.prompt_token_ids(), &token_ids);
        assert_eq!(sequence.completion_token_ids(), &[] as &[u32]);
    }

    #[test]
    fn test_sequence_new_with_custom_params() {
        let token_ids = vec![10, 20, 30];
        let params = SamplingParams::new(0.8, 128, true);
        let sequence = Sequence::new(token_ids.clone(), Some(params));

        assert_eq!(sequence.len(), 3);
        assert_eq!(sequence.temperature(), 0.8);
        assert_eq!(sequence.max_tokens(), 128);
        assert_eq!(sequence.ignore_eos(), true);
        assert_eq!(sequence.prompt_token_ids(), &token_ids);
    }

    #[test]
    fn test_sequence_unique_ids() {
        let seq1 = Sequence::new(vec![1, 2], None);
        let seq2 = Sequence::new(vec![3, 4], None);
        let seq3 = Sequence::new(vec![5, 6], None);

        assert_ne!(seq1.id(), seq2.id());
        assert_ne!(seq2.id(), seq3.id());
        assert_ne!(seq1.id(), seq3.id());

        // IDs should be sequential
        assert!(seq2.id() > seq1.id());
        assert!(seq3.id() > seq2.id());
    }

    #[test]
    #[should_panic(expected = "token_ids cannot be empty")]
    fn test_sequence_new_with_empty_tokens() {
        Sequence::new(vec![], None);
    }

    #[test]
    fn test_sequence_basic_getters() {
        let token_ids = vec![100, 200, 300];
        let params = SamplingParams::new(1.5, 256, false);
        let sequence = Sequence::new(token_ids, Some(params));

        assert_eq!(sequence.temperature(), 1.5);
        assert_eq!(sequence.max_tokens(), 256);
        assert_eq!(sequence.ignore_eos(), false);
        assert_eq!(sequence.status(), SequenceStatus::Waiting);
    }

    #[test]
    fn test_sequence_last_token() {
        let mut sequence = Sequence::new(vec![1, 2, 3], None);
        assert_eq!(sequence.last_token(), Some(3));

        sequence.append_token(4);
        assert_eq!(sequence.last_token(), Some(4));

        // Test with single token
        let single_sequence = Sequence::new(vec![42], None);
        assert_eq!(single_sequence.last_token(), Some(42));
    }

    #[test]
    fn test_sequence_like_len_and_is_empty() {
        let sequence = Sequence::new(vec![1, 2, 3, 4], None);
        assert_eq!(sequence.len(), 4);
        assert!(!sequence.is_empty());

        let single_sequence = Sequence::new(vec![42], None);
        assert_eq!(single_sequence.len(), 1);
        assert!(!single_sequence.is_empty());
    }

    #[test]
    fn test_sequence_like_is_finished() {
        let sequence = Sequence::new(vec![1, 2, 3], None);
        assert!(!sequence.is_finished());
        assert_eq!(sequence.status(), SequenceStatus::Waiting);

        // Since status is private, we can only test the initial state
        // In a real implementation, there would be methods to change status
    }

    #[test]
    fn test_sequence_like_completion_tokens() {
        let token_ids = vec![1, 2, 3, 4, 5];
        let mut sequence = Sequence::new(token_ids.clone(), None);

        // Initially, all tokens are prompt tokens, no completion tokens
        assert_eq!(sequence.num_completion_tokens(), 0);
        assert_eq!(sequence.completion_token_ids(), &[] as &[u32]);

        // Add some completion tokens
        sequence.append_token(6);
        sequence.append_token(7);

        assert_eq!(sequence.num_completion_tokens(), 2);
        assert_eq!(sequence.completion_token_ids(), &[6, 7]);
        assert_eq!(sequence.prompt_token_ids(), &token_ids);
    }

    #[test]
    fn test_sequence_like_blocks() {
        // Test with tokens that fit exactly in blocks
        let mut token_ids = Vec::new();
        for i in 0..Sequence::BLOCK_SIZE * 2 {
            token_ids.push(i as u32);
        }
        let sequence = Sequence::new(token_ids, None);

        // Should have exactly 2 complete blocks
        assert_eq!(sequence.block(0).len(), Sequence::BLOCK_SIZE);
        assert_eq!(sequence.block(1).len(), Sequence::BLOCK_SIZE);

        // Last block should be full
        assert_eq!(sequence.last_block_num_tokens(), Sequence::BLOCK_SIZE);
    }

    #[test]
    fn test_sequence_like_partial_blocks() {
        // Test with tokens that don't fit exactly in blocks
        let mut token_ids = Vec::new();
        for i in 0..(Sequence::BLOCK_SIZE + 50) {
            token_ids.push(i as u32);
        }
        let sequence = Sequence::new(token_ids, None);

        // First block should be full
        assert_eq!(sequence.block(0).len(), Sequence::BLOCK_SIZE);
        // Second block should be partial
        assert_eq!(sequence.block(1).len(), 50);
        // Last block should have 50 tokens
        assert_eq!(sequence.last_block_num_tokens(), 50);
    }

    #[test]
    fn test_sequence_like_single_token_block() {
        let sequence = Sequence::new(vec![42], None);
        assert_eq!(sequence.block(0).len(), 1);
        assert_eq!(sequence.last_block_num_tokens(), 1);
    }

    #[test]
    fn test_sequence_like_cached_blocks() {
        let sequence = Sequence::new(vec![1, 2, 3], None);
        // Initially no cached tokens, so no cached blocks
        assert_eq!(sequence.num_cached_blocks(), 0);
    }

    #[test]
    fn test_sequence_like_block_boundary() {
        // Test exactly at block boundary
        let mut token_ids = Vec::new();
        for i in 0..Sequence::BLOCK_SIZE {
            token_ids.push(i as u32);
        }
        let sequence = Sequence::new(token_ids, None);

        assert_eq!(sequence.block(0).len(), Sequence::BLOCK_SIZE);
        assert_eq!(sequence.last_block_num_tokens(), Sequence::BLOCK_SIZE);
    }

    #[test]
    #[should_panic(expected = "Block index out of bounds")]
    fn test_sequence_like_block_out_of_bounds() {
        let sequence = Sequence::new(vec![1, 2, 3], None);
        sequence.block(1); // Should panic - only one partial block exists
    }

    #[test]
    fn test_sequence_append_token() {
        let mut sequence = Sequence::new(vec![1, 2, 3], None);
        assert_eq!(sequence.len(), 3);

        sequence.append_token(4);
        assert_eq!(sequence.len(), 4);
        assert_eq!(sequence.last_token(), Some(4));

        sequence.append_token(5);
        assert_eq!(sequence.len(), 5);
        assert_eq!(sequence.last_token(), Some(5));

        // Check completion tokens
        assert_eq!(sequence.num_completion_tokens(), 2);
        assert_eq!(sequence.completion_token_ids(), &[4, 5]);
    }

    #[test]
    fn test_sequence_index() {
        let token_ids = vec![10, 20, 30, 40, 50];
        let sequence = Sequence::new(token_ids.clone(), None);

        for (i, &expected) in token_ids.iter().enumerate() {
            assert_eq!(sequence[i], expected);
        }
    }

    #[test]
    #[should_panic]
    fn test_sequence_index_out_of_bounds() {
        let sequence = Sequence::new(vec![1, 2, 3], None);
        let _ = sequence[10]; // Should panic
    }

    #[test]
    fn test_sequence_block_size_constant() {
        assert_eq!(Sequence::BLOCK_SIZE, 256);
        assert_eq!(<Sequence as SequenceTrait>::BLOCK_SIZE, 256);
    }

    #[test]
    fn test_sequence_with_large_number_of_tokens() {
        let mut token_ids = Vec::new();
        for i in 0..1000 {
            token_ids.push(i as u32);
        }
        let mut sequence = Sequence::new(token_ids.clone(), None);

        assert_eq!(sequence.len(), 1000);
        assert_eq!(sequence.prompt_token_ids(), &token_ids);

        // Add completion tokens
        for i in 1000..1100 {
            sequence.append_token(i as u32);
        }

        assert_eq!(sequence.len(), 1100);
        assert_eq!(sequence.num_completion_tokens(), 100);
    }

    #[test]
    fn test_sequence_debug_formatting() {
        let sequence = Sequence::new(vec![1, 2, 3], None);
        let debug_str = format!("{:?}", sequence);

        // Should contain key information
        assert!(debug_str.contains("Sequence"));
        assert!(debug_str.contains("seq_id"));
        assert!(debug_str.contains("status"));
        assert!(debug_str.contains("Waiting"));
    }

    #[test]
    fn test_sequence_block_content_correctness() {
        let token_ids: Vec<u32> = (0..300).collect();
        let sequence = Sequence::new(token_ids.clone(), None);

        // Test first block
        let first_block = sequence.block(0);
        assert_eq!(first_block.len(), Sequence::BLOCK_SIZE);
        for (i, &token) in first_block.iter().enumerate() {
            assert_eq!(token, i as u32);
        }

        // Test second block (partial)
        let second_block = sequence.block(1);
        assert_eq!(second_block.len(), 44); // 300 - 256 = 44
        for (i, &token) in second_block.iter().enumerate() {
            assert_eq!(token, (Sequence::BLOCK_SIZE + i) as u32);
        }
    }

    #[test]
    fn test_sequence_prompt_vs_completion_boundary() {
        let prompt_tokens = vec![1, 2, 3, 4, 5];
        let mut sequence = Sequence::new(prompt_tokens.clone(), None);

        // All tokens are initially prompt tokens
        assert_eq!(sequence.prompt_token_ids(), &prompt_tokens);
        assert_eq!(sequence.completion_token_ids(), &[] as &[u32]);

        // Add completion tokens
        sequence.append_token(6);
        sequence.append_token(7);
        sequence.append_token(8);

        // Prompt tokens should remain unchanged
        assert_eq!(sequence.prompt_token_ids(), &prompt_tokens);
        // Completion tokens should be the new ones
        assert_eq!(sequence.completion_token_ids(), &[6, 7, 8]);
        // Total length should be sum
        assert_eq!(sequence.len(), 8);
    }

    #[test]
    fn test_sequence_edge_case_calculations() {
        // Test last_block_num_tokens with various sizes

        // Single token
        let seq1 = Sequence::new(vec![1], None);
        assert_eq!(seq1.last_block_num_tokens(), 1);

        // Exactly block size
        let token_ids: Vec<u32> = (0..Sequence::BLOCK_SIZE as u32).collect();
        let seq2 = Sequence::new(token_ids, None);
        assert_eq!(seq2.last_block_num_tokens(), Sequence::BLOCK_SIZE);

        // One more than block size
        let token_ids: Vec<u32> = (0..(Sequence::BLOCK_SIZE + 1) as u32).collect();
        let seq3 = Sequence::new(token_ids, None);
        assert_eq!(seq3.last_block_num_tokens(), 1);
    }

    #[test]
    fn test_multiple_sequences_independence() {
        let mut seq1 = Sequence::new(vec![1, 2], None);
        let seq2 = Sequence::new(vec![10, 20], None);

        // Modify seq1
        seq1.append_token(3);

        // seq2 should be unaffected
        assert_eq!(seq1.len(), 3);
        assert_eq!(seq2.len(), 2);
        assert_eq!(seq1.completion_token_ids(), &[3]);
        assert_eq!(seq2.completion_token_ids(), &[] as &[u32]);
    }

    #[test]
    fn test_sequence_like_trait_consistency() {
        let mut sequence = Sequence::new(vec![1, 2, 3, 4, 5], None);

        // Test trait methods consistency
        assert_eq!(sequence.len(), 5);
        assert_eq!(sequence.is_empty(), false);
        assert_eq!(sequence.num_completion_tokens(), 0);

        sequence.append_token(6);
        assert_eq!(sequence.len(), 6);
        assert_eq!(sequence.num_completion_tokens(), 1);
    }
}
