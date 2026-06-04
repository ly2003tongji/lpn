#!/bin/bash
# 完整实验运行脚本：训练所有变体 + 评估 + 导出可视化
# 使用方法: bash run_experiments.sh

set -e  # 遇到错误立即退出

echo "=========================================="
echo " ACM MM 实验自动化流程"
echo "=========================================="
echo ""

# 配置
CODE_DIR="/mnt/cpfs/prediction/lipeinan/ACM/code"
OUTPUT_DIR="${CODE_DIR}/outputs"
CHECKPOINT_DIR="${OUTPUT_DIR}/checkpoints"
LOG_DIR="${OUTPUT_DIR}/logs"

# 创建输出目录
mkdir -p "${CHECKPOINT_DIR}"
mkdir -p "${LOG_DIR}"

cd "${CODE_DIR}"

# ==========================================
# 步骤 0: 验证环境和数据
# ==========================================
echo "[步骤 0] 验证环境和数据..."
echo "----------------------------------------"

# 检查数据集
if [ ! -d "/mnt/cpfs/prediction/lipeinan/ACM/data/mvtec_ad" ]; then
    echo "❌ 错误: MVTec AD 数据集不存在"
    echo "   路径: /mnt/cpfs/prediction/lipeinan/ACM/data/mvtec_ad"
    exit 1
fi

# 检查GPU
python -c "import torch; assert torch.cuda.is_available(), 'CUDA不可用'"
GPU_COUNT=$(python -c "import torch; print(torch.cuda.device_count())")
echo "✅ GPU数量: ${GPU_COUNT}"
echo "✅ 数据集: MVTec AD 已就绪"
echo ""

# ==========================================
# 步骤 1: 训练 "ours" 变体（主要方法）
# ==========================================
echo "[步骤 1] 训练 Ours 变体（共享bottleneck + 一致性学习）..."
echo "----------------------------------------"

# 修改配置文件为 ours
python -c "
import yaml
with open('configs/model.yaml', 'r') as f:
    cfg = yaml.safe_load(f)
cfg['variant'] = 'ours'
with open('configs/model.yaml', 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False)
print(f'✅ 配置: variant={cfg[\"variant\"]}, K={cfg[\"K\"]}')
"

# 更新checkpoint目录
python -c "
import yaml
with open('configs/train.yaml', 'r') as f:
    cfg = yaml.safe_load(f)
cfg['checkpoint_dir'] = 'outputs/checkpoints/ours'
with open('configs/train.yaml', 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False)
"

# 开始训练
python tools/train.py \
    --dataset configs/dataset_mvtec.yaml \
    --model configs/model.yaml \
    --train configs/train.yaml \
    2>&1 | tee "${LOG_DIR}/train_ours.log"

echo "✅ Ours 训练完成"
echo ""

# ==========================================
# 步骤 2: 评估 "ours" 变体
# ==========================================
echo "[步骤 2] 评估 Ours 变体..."
echo "----------------------------------------"

python tools/eval.py \
    --dataset configs/dataset_mvtec.yaml \
    --eval configs/eval.yaml \
    --checkpoint outputs/checkpoints/ours/latest.pt \
    2>&1 | tee "${LOG_DIR}/eval_ours.log"

echo "✅ Ours 评估完成"
echo ""

# ==========================================
# 步骤 3: 训练 "mtl_naive" 变体（baseline）
# ==========================================
echo "[步骤 3] 训练 MTL-Naive 变体（无bottleneck，无一致性学习）..."
echo "----------------------------------------"

# 修改配置
python -c "
import yaml
with open('configs/model.yaml', 'r') as f:
    cfg = yaml.safe_load(f)
cfg['variant'] = 'mtl_naive'
with open('configs/model.yaml', 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False)
print(f'✅ 配置: variant={cfg[\"variant\"]}')
"

python -c "
import yaml
with open('configs/train.yaml', 'r') as f:
    cfg = yaml.safe_load(f)
cfg['checkpoint_dir'] = 'outputs/checkpoints/mtl_naive'
with open('configs/train.yaml', 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False)
"

python tools/train.py \
    --dataset configs/dataset_mvtec.yaml \
    --model configs/model.yaml \
    --train configs/train.yaml \
    2>&1 | tee "${LOG_DIR}/train_mtl_naive.log"

echo "✅ MTL-Naive 训练完成"
echo ""

# ==========================================
# 步骤 4: 评估 "mtl_naive" 变体
# ==========================================
echo "[步骤 4] 评估 MTL-Naive 变体..."
echo "----------------------------------------"

python tools/eval.py \
    --dataset configs/dataset_mvtec.yaml \
    --eval configs/eval.yaml \
    --checkpoint outputs/checkpoints/mtl_naive/latest.pt \
    2>&1 | tee "${LOG_DIR}/eval_mtl_naive.log"

echo "✅ MTL-Naive 评估完成"
echo ""

# ==========================================
# 步骤 5: 训练 "loc_only" 变体（仅定位）
# ==========================================
echo "[步骤 5] 训练 Loc-Only 变体（仅定位，无解释）..."
echo "----------------------------------------"

python -c "
import yaml
with open('configs/model.yaml', 'r') as f:
    cfg = yaml.safe_load(f)
cfg['variant'] = 'loc_only'
with open('configs/model.yaml', 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False)
print(f'✅ 配置: variant={cfg[\"variant\"]}')
"

python -c "
import yaml
with open('configs/train.yaml', 'r') as f:
    cfg = yaml.safe_load(f)
cfg['checkpoint_dir'] = 'outputs/checkpoints/loc_only'
with open('configs/train.yaml', 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False)
"

python tools/train.py \
    --dataset configs/dataset_mvtec.yaml \
    --model configs/model.yaml \
    --train configs/train.yaml \
    2>&1 | tee "${LOG_DIR}/train_loc_only.log"

echo "✅ Loc-Only 训练完成"
echo ""

# ==========================================
# 步骤 6: 评估 "loc_only" 变体
# ==========================================
echo "[步骤 6] 评估 Loc-Only 变体..."
echo "----------------------------------------"

python tools/eval.py \
    --dataset configs/dataset_mvtec.yaml \
    --eval configs/eval.yaml \
    --checkpoint outputs/checkpoints/loc_only/latest.pt \
    2>&1 | tee "${LOG_DIR}/eval_loc_only.log"

echo "✅ Loc-Only 评估完成"
echo ""

# ==========================================
# 步骤 7: 导出可视化结果
# ==========================================
echo "[步骤 7] 导出可视化结果..."
echo "----------------------------------------"

# 恢复为 ours 配置用于可视化
python -c "
import yaml
with open('configs/model.yaml', 'r') as f:
    cfg = yaml.safe_load(f)
cfg['variant'] = 'ours'
with open('configs/model.yaml', 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False)
"

python tools/export_cases.py \
    --checkpoint outputs/checkpoints/ours/latest.pt \
    --out outputs/figures/ours \
    --limit 20 \
    2>&1 | tee "${LOG_DIR}/export_ours.log"

echo "✅ 可视化导出完成"
echo ""

# ==========================================
# 步骤 8: 生成实验报告
# ==========================================
echo "[步骤 8] 生成实验报告..."
echo "----------------------------------------"

python -c "
import json
from pathlib import Path

print('=' * 60)
print('实验结果汇总')
print('=' * 60)
print()

# 读取所有评估结果
variants = ['ours', 'mtl_naive', 'loc_only']
results = {}

for variant in variants:
    eval_log = Path('outputs/logs') / f'eval_{variant}.log'
    if eval_log.exists():
        # 从日志中提取JSON结果
        with open(eval_log) as f:
            content = f.read()
            # 查找JSON行
            for line in content.split('\n'):
                if line.strip().startswith('{'):
                    try:
                        results[variant] = json.loads(line)
                        break
                    except:
                        pass

# 打印对比表格
print(f'{\"Variant\":<15} | {\"Img AUROC\":<10} | {\"Pix AUROC\":<10} | {\"AUPRO\":<8} | {\"PCS\":<8} | {\"GS\":<8}')
print('-' * 70)

for variant in variants:
    if variant in results:
        r = results[variant]
        img_auc = r.get('image_auroc', 'N/A')
        pix_auc = r.get('pixel_auroc', 'N/A')
        aupro = r.get('aupro', 'N/A')
        pcs = r.get('pcs', 'N/A')
        gs = r.get('gs', 'N/A')
        
        # 格式化
        img_auc = f'{img_auc:.2f}' if isinstance(img_auc, (int, float)) else 'N/A'
        pix_auc = f'{pix_auc:.2f}' if isinstance(pix_auc, (int, float)) else 'N/A'
        aupro = f'{aupro:.2f}' if isinstance(aupro, (int, float)) else 'N/A'
        pcs = f'{pcs:.4f}' if isinstance(pcs, (int, float)) else 'N/A'
        gs = f'{gs:.4f}' if isinstance(gs, (int, float)) else 'N/A'
        
        print(f'{variant:<15} | {img_auc:<10} | {pix_auc:<10} | {aupro:<8} | {pcs:<8} | {gs:<8}')

print()
print('✅ 实验完成！')
print(f'📁 Checkpoints: outputs/checkpoints/')
print(f'📊 Logs: outputs/logs/')
print(f'🖼️  Figures: outputs/figures/')
"

echo ""
echo "=========================================="
echo " 🎉 所有实验完成！"
echo "=========================================="
