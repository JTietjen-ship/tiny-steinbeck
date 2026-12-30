### Run training:
venv/bin/python training/train.py --max-steps 2000 --batch-size 32 --block-size 256 --device cpu

### Generate text:
run inference/inference.py as module from repo root:
// venv/bin/python -m inference.inference