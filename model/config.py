from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 2000
    d_model: int = 128
    max_len: int = 256
    n_heads: int = 1  # reserved for future multi-head support
    dropout: float = 0.0


@dataclass
class TrainConfig:
    # data
    data_path: str = "data/processed_data/train.pt"
    tokenizer_path: str = "tokenizer/tokenizer.json"
    corpus_dir: str = "data/steinbeck_texts"

    # training
    block_size: int = 256
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 0.01
    max_steps: int = 2000
    eval_interval: int = 200
    eval_iters: int = 50
    grad_clip: float = 1.0

    # runtime
    device: str = "cpu"
    seed: int = 33

    # checkpoints
    out_dir: str = "experiments"
    ckpt_name: str = "tiny_steinbeck.pt"
