use nano_vllm_rs::engine::sequence::{Sequence, SequenceStatus, SequenceTrait};
use nano_vllm_rs::sampling_params::SamplingParams;

fn create_test_sequence_with_tokens(tokens: Vec<u32>) -> Sequence {
    Sequence::new(tokens, None)
}

fn create_test_sequence_with_params(tokens: Vec<u32>, params: SamplingParams) -> Sequence {
    Sequence::new(tokens, Some(params))
}

#[test]
fn test_sequence_creation_with_defaults() {
    let tokens = vec![1, 2, 3, 4, 5];
    let seq = create_test_sequence_with_tokens(tokens.clone());

    assert_eq!(seq.len(), tokens.len());
    assert!(!seq.is_empty());
    assert_eq!(seq.status(), SequenceStatus::Waiting);
    assert_eq!(seq.temperature(), 1.0);
    assert_eq!(seq.max_tokens(), 64);
    assert!(!seq.ignore_eos());
}

#[test]
fn test_sequence_creation_with_custom_params() {
    let tokens = vec![1, 2, 3, 4, 5];
    let params = SamplingParams::new(0.8, 100, true);
    let seq = create_test_sequence_with_params(tokens.clone(), params);

    assert_eq!(seq.len(), tokens.len());
    assert_eq!(seq.temperature(), 0.8);
    assert_eq!(seq.max_tokens(), 100);
    assert!(seq.ignore_eos());
}

#[test]
fn test_sequence_unique_ids() {
    let tokens = vec![1, 2, 3];
    let seq1 = create_test_sequence_with_tokens(tokens.clone());
    let seq2 = create_test_sequence_with_tokens(tokens);

    assert_ne!(seq1.id(), seq2.id());
}

#[test]
fn test_sequence_trait_implementation() {
    let tokens = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let seq = create_test_sequence_with_tokens(tokens);

    // Test basic trait methods
    assert_eq!(seq.len(), 10);
    assert!(!seq.is_empty());
    assert!(!seq.is_finished());

    // Test block calculations
    assert_eq!(seq.num_blocks(), 1); // 10 tokens fit in 1 block (256 tokens per block)
    assert_eq!(seq.last_block_num_tokens(), 10);
}

#[test]
fn test_sequence_block_operations() {
    // Create sequence with multiple blocks worth of tokens
    let tokens: Vec<u32> = (0..300).map(|i| i as u32).collect();
    let seq = create_test_sequence_with_tokens(tokens);

    assert_eq!(seq.len(), 300);
    assert_eq!(seq.num_blocks(), 2); // 300 tokens = 2 blocks (256 + 44)
    assert_eq!(seq.last_block_num_tokens(), 44);

    // Test block access
    let first_block = seq.block(0);
    assert_eq!(first_block.len(), 256);
    assert_eq!(first_block[0], 0);
    assert_eq!(first_block[255], 255);

    let second_block = seq.block(1);
    assert_eq!(second_block.len(), 44);
    assert_eq!(second_block[0], 256);
    assert_eq!(second_block[43], 299);
}

#[test]
fn test_sequence_exact_block_boundary() {
    // Create sequence with exactly one block of tokens
    let tokens: Vec<u32> = (0..256).map(|i| i as u32).collect();
    let seq = create_test_sequence_with_tokens(tokens);

    assert_eq!(seq.len(), 256);
    assert_eq!(seq.num_blocks(), 1);
    assert_eq!(seq.last_block_num_tokens(), 256);

    let block = seq.block(0);
    assert_eq!(block.len(), 256);
    assert_eq!(block[0], 0);
    assert_eq!(block[255], 255);
}

#[test]
fn test_sequence_single_token() {
    let seq = create_test_sequence_with_tokens(vec![42]);

    assert_eq!(seq.len(), 1);
    assert_eq!(seq.num_blocks(), 1);
    assert_eq!(seq.last_block_num_tokens(), 1);

    let block = seq.block(0);
    assert_eq!(block.len(), 1);
    assert_eq!(block[0], 42);
}

#[test]
fn test_sequence_completion_tokens() {
    let tokens = vec![1, 2, 3, 4, 5];
    let seq = create_test_sequence_with_tokens(tokens);

    // Initially, all tokens are prompt tokens
    assert_eq!(seq.num_completion_tokens(), 0);
    assert_eq!(seq.prompt_token_ids(), &[1, 2, 3, 4, 5]);
    assert_eq!(seq.completion_token_ids(), &[]);
}

#[test]
fn test_sequence_cached_blocks() {
    let tokens: Vec<u32> = (0..300).map(|i| i as u32).collect();
    let seq = create_test_sequence_with_tokens(tokens);

    // Initially no cached blocks
    assert_eq!(seq.num_cached_blocks(), 0);
}

#[test]
fn test_sequence_append_token() {
    let mut seq = create_test_sequence_with_tokens(vec![1, 2, 3]);

    assert_eq!(seq.len(), 3);

    seq.append_token(4);
    assert_eq!(seq.len(), 4);
    assert_eq!(seq[3], 4);

    seq.append_token(5);
    assert_eq!(seq.len(), 5);
    assert_eq!(seq[4], 5);
}

#[test]
fn test_sequence_indexing() {
    let tokens = vec![10, 20, 30, 40, 50];
    let seq = create_test_sequence_with_tokens(tokens);

    assert_eq!(seq[0], 10);
    assert_eq!(seq[1], 20);
    assert_eq!(seq[2], 30);
    assert_eq!(seq[3], 40);
    assert_eq!(seq[4], 50);
}

#[test]
#[should_panic]
fn test_sequence_index_out_of_bounds() {
    let seq = create_test_sequence_with_tokens(vec![1, 2, 3]);
    let _ = seq[5]; // Should panic
}

#[test]
#[should_panic]
fn test_sequence_block_out_of_bounds() {
    let seq = create_test_sequence_with_tokens(vec![1, 2, 3]);
    let _ = seq.block(2); // Only 1 block exists, should panic
}

#[test]
fn test_sequence_last_token() {
    let seq = create_test_sequence_with_tokens(vec![1, 2, 3, 4, 5]);
    assert_eq!(seq.last_token(), Some(5));

    let empty_like_seq = create_test_sequence_with_tokens(vec![42]);
    assert_eq!(empty_like_seq.last_token(), Some(42));
}

#[test]
fn test_sequence_status_variations() {
    let seq = create_test_sequence_with_tokens(vec![1, 2, 3]);

    // Default status should be Waiting
    assert_eq!(seq.status(), SequenceStatus::Waiting);

    // Test status equality and debug formatting
    let status = seq.status();
    assert_eq!(status, SequenceStatus::Waiting);
    assert_ne!(status, SequenceStatus::Running);
    assert_ne!(status, SequenceStatus::Finished);

    // Test debug formatting
    let debug_str = format!("{:?}", status);
    assert!(debug_str.contains("Waiting"));
}

#[test]
fn test_sequence_block_size_constant() {
    assert_eq!(Sequence::BLOCK_SIZE, 256);
    assert_eq!(<Sequence as SequenceTrait>::BLOCK_SIZE, 256);
}

#[test]
fn test_sequence_with_large_number_of_tokens() {
    let tokens: Vec<u32> = (0..1000).map(|i| i as u32).collect();
    let seq = create_test_sequence_with_tokens(tokens);

    assert_eq!(seq.len(), 1000);
    assert_eq!(seq.num_blocks(), 4); // 1000 tokens = 4 blocks (256*3 + 232)
    assert_eq!(seq.last_block_num_tokens(), 232);

    // Test accessing different blocks
    let first_block = seq.block(0);
    assert_eq!(first_block.len(), 256);
    assert_eq!(first_block[0], 0);
    assert_eq!(first_block[255], 255);

    let last_block = seq.block(3);
    assert_eq!(last_block.len(), 232);
    assert_eq!(last_block[0], 768); // 256 * 3
    assert_eq!(last_block[231], 999);
}

#[test]
fn test_sequence_debug_formatting() {
    let tokens = vec![1, 2, 3];
    let seq = create_test_sequence_with_tokens(tokens);

    let debug_str = format!("{:?}", seq);
    assert!(debug_str.contains("Sequence"));
}

#[test]
fn test_sequence_block_content_correctness() {
    let tokens: Vec<u32> = (100..356).map(|i| i as u32).collect(); // 256 tokens
    let seq = create_test_sequence_with_tokens(tokens.clone());

    assert_eq!(seq.num_blocks(), 1);

    let block = seq.block(0);
    for (i, &token) in block.iter().enumerate() {
        assert_eq!(token, tokens[i], "Token at position {} should match", i);
    }
}

#[test]
fn test_sequence_helper_methods() {
    let seq = create_test_sequence_with_tokens(vec![1, 2, 3, 4, 5]);

    // Test helper methods added for BlockManager integration
    assert!(seq.block_table_is_empty());

    // These methods exist but we can't test them thoroughly without mutable access
    // or without the full BlockManager integration
}

#[test]
fn test_sequence_clone_behavior() {
    let tokens = vec![1, 2, 3, 4, 5];
    let seq1 = create_test_sequence_with_tokens(tokens.clone());
    let seq2 = create_test_sequence_with_tokens(tokens);

    // Test that sequences are equivalent but have different IDs
    assert_eq!(seq1.len(), seq2.len());
    assert_eq!(seq1[0], seq2[0]);
    assert_ne!(seq1.id(), seq2.id()); // Should have different IDs
}

#[test]
fn test_multiple_sequences_independence() {
    let seq1 = create_test_sequence_with_tokens(vec![1, 2, 3]);
    let seq2 = create_test_sequence_with_tokens(vec![4, 5, 6]);

    assert_ne!(seq1.id(), seq2.id());
    assert_eq!(seq1.len(), seq2.len());
    assert_ne!(seq1[0], seq2[0]);
    assert_eq!(seq1.num_blocks(), seq2.num_blocks());
}

#[test]
fn test_sequence_edge_case_calculations() {
    // Test edge cases for block calculations

    // Exactly at boundary - 1
    let seq1 = create_test_sequence_with_tokens((0..255).map(|i| i as u32).collect());
    assert_eq!(seq1.num_blocks(), 1);
    assert_eq!(seq1.last_block_num_tokens(), 255);

    // Exactly at boundary
    let seq2 = create_test_sequence_with_tokens((0..256).map(|i| i as u32).collect());
    assert_eq!(seq2.num_blocks(), 1);
    assert_eq!(seq2.last_block_num_tokens(), 256);

    // Just over boundary
    let seq3 = create_test_sequence_with_tokens((0..257).map(|i| i as u32).collect());
    assert_eq!(seq3.num_blocks(), 2);
    assert_eq!(seq3.last_block_num_tokens(), 1);
}

#[test]
fn test_sequence_prompt_vs_completion_boundary() {
    let tokens = vec![1, 2, 3, 4, 5];
    let seq = create_test_sequence_with_tokens(tokens.clone());

    // All tokens should be prompt tokens initially
    assert_eq!(seq.prompt_token_ids().len(), tokens.len());
    assert_eq!(seq.completion_token_ids().len(), 0);
    assert_eq!(seq.num_completion_tokens(), 0);

    // Verify actual content
    assert_eq!(seq.prompt_token_ids(), &tokens);
    assert_eq!(seq.completion_token_ids(), &[] as &[u32]);
}

#[test]
fn test_sequence_trait_consistency() {
    fn test_with_trait<T: SequenceTrait>(seq: &T) {
        assert_eq!(T::BLOCK_SIZE, 256);

        if !seq.is_empty() {
            assert!(seq.len() > 0);
            assert!(seq.num_blocks() > 0);
        }
    }

    let seq = create_test_sequence_with_tokens(vec![1, 2, 3]);
    test_with_trait(&seq);
}
