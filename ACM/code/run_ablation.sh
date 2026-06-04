#!/bin/bash
# 完整消融实验脚本
# 运行所有变体并生成对比结果

set -e

CODE_DIR="/mnt/cpfs/prediction/lipeinan/ACM/code"
cd "${CODE_DIR}"

echo "=========================================="
echo " 消融实验自动化流程"
echo "=========================================="
echo ""

# ==========================================
# 函数：训练指定变体
# ==========================================
train_variant() {
    local variant=$1
    echo ""
    echo "=========================================="
    echo "训练变体: ${variant}"
    echo "=========================================="
    
    # 修改配置
    python -c "
import yaml
with open('configs/model.yaml', 'r') as f:
    cfg = yaml.safe_load(f)
cfg['variant'] = '${variant}'
with open('configs/model.yaml', 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False)
"
    
    python -c "
import yaml
with open('configs/train.yaml', 'r') as f:
    cfg = yaml.safe_load(f)
cfg['checkpoint_dir'] = 'outputs/checkpoints/${variant}'
with open('configs/train.yaml', 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False)
"
    
    echo "配置: variant=${variant}, checkpoint_dir=outputs/checkpoints/${variant}"
    
    # 训练
    python tools/train.py \
        --dataset configs/dataset_mvtec.yaml \
        --model configs/model.yaml \
        --train configs/train.yaml \
        2>&1 | tee outputs/logs/train_${variant}.log
    
    echo "✅ ${variant} 训练完成"
}

# ==========================================
# 函数：评估指定变体
# ==========================================
eval_variant() {
    local variant=$1
    echo ""
    echo "=========================================="
    echo "评估变体: ${variant}"
    echo "=========================================="
    
    python tools/eval.py \
        --dataset configs/dataset_mvtec.yaml \
        --eval configs/eval.yaml \
        --checkpoint outputs/checkpoints/${variant}/latest.pt \
        2>&1 | tee outputs/logs/eval_${variant}.log
    
    echo "✅ ${variant} 评估完成"
}

# ==========================================
# 主流程
# ==========================================

# 检查是否跳过训练（如果checkpoint已存在）
SKIP_TRAIN=${SKIP_TRAIN:-false}

if [ "${SKIP_TRAIN}" = "false" ]; then
    # 1. 训练 Ours
    train_variant "ours"
    
    # 2. 训练 MTL-Naive
    train_variant "mtl_naive"
    
    # 3. 训练 Loc-Only
    train_variant "loc_only"
else
    echo "⏭️  跳过训练阶段"
fi

# 4. 评估所有变体
echo ""
echo "=========================================="
echo "开始评估所有变体"
echo "=========================================="

for variant in ours mtl_naive loc_only; do
    if [ -f "outputs/checkpoints/${variant}/latest.pt" ]; then
        eval_variant "${variant}"
    else
        echo "⚠️  跳过 ${variant}：checkpoint不存在"
    fi
done

# 5. 生成对比报告
echo ""
echo "=========================================="
echo "生成对比报告"
echo "=========================================="

python -c "
import json
from pathlib import Path

print('=' * 80)
print('消融实验结果对比')
print('=' * 80)
print()

variants = {
    'Ours': 'outputs/logs/eval_ours.log',
    'MTL-Naive': 'outputs/logs/eval_mtl_naive.log',
    'Loc-Only': 'outputs/logs/eval_loc_only.log'
}

results = {}

for name, log_file in variants.items():
    log_path = Path(log_file)
    # 尝试新日志
    if not log_path.exists():
        log_path = Path(log_file.replace('.log', '_new.log'))
    
    if log_path.exists():
        with open(log_path) as f:
            content = f.read()
            for line in content.split('\n'):
                if line.strip().startswith('{'):
                    try:
                        results[name] = json.loads(line)
                        break
                    except:
                        pass

# 打印表格
print(f'{\"Method\":<15} | {\"Img AUROC\":<10} | {\"Pix AUROC\":<10} | {\"AUPRO\":<8} | {\"PCS\":<8} | {\"GS\":<8}')
print('-' * 80)

for name in ['Ours', 'MTL-Naive', 'Loc-Only']:
    if name in results:
        r = results[name]
        img = f'{r.get(\"image_auroc\", 0)*100:.2f}' if r.get('image_auroc') else 'N/A'
        pix = f'{r.get(\"pixel_auroc\", 0)*100:.2f}' if r.get('pixel_auroc') else 'N/A'
        aupro = f'{r.get(\"aupro\", 0)*100:.2f}' if r.get('aupro') else 'N/A'
        pcs = f'{r.get(\"pcs\", 0):.4f}' if r.get('pcs') else 'N/A'
        gs = f'{r.get(\"gs\", 0):.4f}' if r.get('gs') else 'N/A'
        
        print(f'{name:<15} | {img:<10} | {pix:<10} | {aupro:<8} | {pcs:<8} | {gs:<8}')
    else:
        print(f'{name:<15} | {\"N/A\":<10} | {\"N/A\":<10} | {\"N/A\":<8} | {\"N/A\":<8} | {\"N/A\":<8}')

print()
print('=' * 80)
print('✅ 对比报告生成完成')
print('=' * 80)
"

echo ""
echo "=========================================="
echo "🎉 所有实验完成！"
echo "=========================================="
echo ""
echo "结果文件:"
echo "  - 训练日志: outputs/logs/train_*.log"
echo "  - 评估日志: outputs/logs/eval_*.log"
echo "  - Checkpoints: outputs/checkpoints/*/"
echo ""
