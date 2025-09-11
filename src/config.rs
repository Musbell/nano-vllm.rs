pub struct Config {
    model: String,
    max_num_batched_tokens: usize,
    max_num_seqs: usize,
    max_model_len: usize,
    gpu_memory_utilization: f32,
    tensor_parallel_size: usize,
    enforce_eager: bool,
    hf_config: Option<String>,
    eos: usize,
    kvcache_block_size: usize,
    num_kvcache_blocks: usize,
}
