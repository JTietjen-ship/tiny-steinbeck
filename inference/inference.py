import torch
from tokenizers import Tokenizer
from model.transformer import TinySteinbeck

ckpt = torch.load("experiments/tiny_steinbeck.pt", map_location="cpu")  # or smoke.pt
mcfg = ckpt["model_config"]
model = TinySteinbeck(
    vocab_size=mcfg["vocab_size"],
    d_model=mcfg["d_model"],
    max_len=mcfg["max_len"],
    dropout=mcfg.get("dropout", 0.0),
)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

tok = Tokenizer.from_file("tokenizer/tokenizer.json")
prompt = "The morning fog rolled over the fields"
idx = torch.tensor([tok.encode(prompt).ids], dtype=torch.long)

out = model.generate(idx, max_new_tokens=100, temperature=0.8)[0].tolist()
print(tok.decode(out))

# Try temperature=0 for greedy output or 0.7–1.0 for sampling.