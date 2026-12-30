from tokenizers import Tokenizer
from pathlib import Path
import torch

tokenizer = Tokenizer.from_file(
    "tokenizer/tokenizer.json"
) 

eos_id = tokenizer.token_to_id("<|endoftext|>")

all_tokens = []

for file in Path("data/raw").glob("*.txt"):
    text = file.read_text(encoding="utf-8")

    ids = tokenizer.encode(text).ids

    all_tokens.extend(ids)
    all_tokens.append(eos_id)

data = torch.tensor(all_tokens, dtype=torch.long)

torch.save(data, "data/processed_data/train.pt")

print("Total tokens:", len(data))