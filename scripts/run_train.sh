
#!/usr/bin/env bash
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=0
python -u src/train.py --config configs/default.yaml 2>&1 | tee logs/train_$(date +%Y%m%d_%H%M%S).log
