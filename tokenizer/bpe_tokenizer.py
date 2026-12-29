# uses huggingface's tokenizers library to train custom BPE
from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

CORPUS_DIR = Path("data/steinbeck_texts")
OUTPUT_PATH = "tokenizer/tokenizer.json"

VOCAB_SIZE = 8000 # generally in 2k-16k range for small media corpus

# 1: Initialize BPE Model
tokenizer = Tokenizer(
    models.BPE()
)

# 2: Configure byte-level processing for pre_tokenizer and decoder
# ByteLevel is for all 256 characters so no unknowns are thrown
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
    add_prefix_space=False
)

tokenizer.decoder = decoders.ByteLevel()

# 3: Configure BPE training
trainer = trainers.BpeTrainer(
    vocab_size=VOCAB_SIZE,
    min_frequency=2,
    special_tokens=["<|endoftext|>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
)

# 4: Read corpus
files = list(CORPUS_DIR.glob("*.txt"))

if not files:
    raise ValueError(f"No .txt files found in {CORPUS_DIR} directory")

def corpus_iterator():
    for file in files:
        with open(file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield line

# 5. Train tokenizer
tokenizer.train_from_iterator(
    corpus_iterator(),
    trainer=trainer
)

# 6. Save tokenizer
Path("tokenizer").mkdir(exist_ok=True)
tokenizer.save(OUTPUT_PATH)

print("Vocabulary size:", tokenizer.get_vocab_size())
print("EOS token ID:", tokenizer.token_to_id("<|endoftext|>"))