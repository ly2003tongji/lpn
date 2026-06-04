#!/bin/bash
cd /mnt/cpfs/prediction/lipeinan/DriveNarrate/code
echo "启动 DriveNarrate 训练 (使用 InternVL-7B)"
echo "配置文件: configs/paper_vlm.json"
echo "VLM模型: /mnt/cpfs/prediction/lipeinan/models/internvl"
echo ""
python3 scripts/train_lite.py \
  --config configs/paper_vlm.json \
  --use-vlm \
  --llm-model /mnt/cpfs/prediction/lipeinan/models/internvl
