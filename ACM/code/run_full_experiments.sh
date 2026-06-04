#!/bin/bash
# 完整实验脚本：复现论文表3（多数据集）和表4（消融实验）
# 使用方法: bash run_full_experiments.sh

set -e

echo "=========================================="
echo " ACM MM 完整实验流程"
echo " 复现表3（多数据集）+ 表4（消融实验）"
echo "=========================================="
echo ""

CODE_DIR="/mnt/cpfs/prediction/lipeinan/ACM/code"
OUTPUT_DIR="${CODE_DIR}/outputs"
CHECKPOINT_DIR="${OUTPUT_DIR}/checkpoints"
LOG_DIR="${OUTPUT_DIR}/logs"
RESULTS_DIR="${OUTPUT_DIR}/results"

mkdir -p "${CHECKPOINT_DIR}" "${LOG_DIR}" "${RESULTS_DIR}"
cd "${CODE_DIR}"

# ==========================================
# 配置参数
# ==========================================
SKIP_TRAIN=${SKIP_TRAIN:-false}
SKIP_EVAL=${SKIP_EVAL:-false}
DATASETS=("mvtec" "visa" "loco")
VARIANTS=("ours" "mtl_naive" "w/o_shared_bottleneck" "w/o_consistency" "random_masking" "separate_features")

# ==========================================
# 函数：训练指定变体和数据集
# ==========================================
train_variant() {
    local variant=$1
    local dataset_type=$2
    local dataset_config=$3
    
    echo ""
    echo "=========================================="
    echo "训练: variant=${variant}, dataset=${dataset_type}"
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
cfg['checkpoint_dir'] = 'outputs/checkpoints/${variant}_${dataset_type}'
with open('configs/train.yaml', 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False)
"
    
    echo "配置: variant=${variant}, dataset=${dataset_type}, checkpoint_dir=outputs/checkpoints/${variant}_${dataset_type}"
    
    # 训练
    python tools/train.py \
        --dataset "${dataset_config}" \
        --model configs/model.yaml \
        --train configs/train.yaml \
        --dataset_type "${dataset_type}" \
        2>&1 | tee "${LOG_DIR}/train_${variant}_${dataset_type}.log"
    
    echo "✅ ${variant} on ${dataset_type} 训练完成"
}

# ==========================================
# 函数：评估指定变体和数据集
# ==========================================
eval_variant() {
    local variant=$1
    local dataset_type=$2
    local dataset_config=$3
    
    echo ""
    echo "=========================================="
    echo "评估: variant=${variant}, dataset=${dataset_type}"
    echo "=========================================="
    
    python tools/eval.py \
        --dataset "${dataset_config}" \
        --eval configs/eval.yaml \
        --checkpoint "outputs/checkpoints/${variant}_${dataset_type}/latest.pt" \
        --dataset_type "${dataset_type}" \
        2>&1 | tee "${LOG_DIR}/eval_${variant}_${dataset_type}.log"
    
    echo "✅ ${variant} on ${dataset_type} 评估完成"
}

# ==========================================
# 主流程
# ==========================================

# 数据集配置文件
declare -A DATASET_CONFIGS
DATASET_CONFIGS["mvtec"]="configs/dataset_mvtec.yaml"
DATASET_CONFIGS["visa"]="configs/dataset_visa.yaml"
DATASET_CONFIGS["loco"]="configs/dataset_loco.yaml"

# 变体显示名称
declare -A VARIANT_NAMES
VARIANT_NAMES["ours"]="Ours"
VARIANT_NAMES["mtl_naive"]="MTL-Naive"
VARIANT_NAMES["w/o_shared_bottleneck"]="w/o Shared Bottleneck"
VARIANT_NAMES["w/o_consistency"]="w/o Consistency Learning"
VARIANT_NAMES["random_masking"]="Random Token Masking"
VARIANT_NAMES["separate_features"]="Separate Features"

# 步骤 1: 训练所有变体
if [ "${SKIP_TRAIN}" = "false" ]; then
    echo ""
    echo "=========================================="
    echo "步骤 1: 训练所有变体"
    echo "=========================================="
    
    for dataset_type in "${DATASETS[@]}"; do
        echo ""
        echo ">>> 数据集: ${dataset_type} <<<"
        
        for variant in "${VARIANTS[@]}"; do
            # 检查 checkpoint 是否已存在
            if [ -f "outputs/checkpoints/${variant}_${dataset_type}/latest.pt" ]; then
                echo "⏭️  跳过 ${variant} on ${dataset_type}：checkpoint已存在"
                continue
            fi
            
            train_variant "${variant}" "${dataset_type}" "${DATASET_CONFIGS[$dataset_type]}"
        done
    done
else
    echo "⏭️  跳过训练阶段"
fi

# 步骤 2: 评估所有变体
if [ "${SKIP_EVAL}" = "false" ]; then
    echo ""
    echo "=========================================="
    echo "步骤 2: 评估所有变体"
    echo "=========================================="
    
    for dataset_type in "${DATASETS[@]}"; do
        echo ""
        echo ">>> 数据集: ${dataset_type} <<<"
        
        for variant in "${VARIANTS[@]}"; do
            if [ -f "outputs/checkpoints/${variant}_${dataset_type}/latest.pt" ]; then
                eval_variant "${variant}" "${dataset_type}" "${DATASET_CONFIGS[$dataset_type]}"
            else
                echo "⚠️  跳过 ${variant} on ${dataset_type}：checkpoint不存在"
            fi
        done
    done
else
    echo "⏭️  跳过评估阶段"
fi

# 步骤 3: 生成结果报告
echo ""
echo "=========================================="
echo "步骤 3: 生成结果报告"
echo "=========================================="

python -c "
import json
from pathlib import Path

print('=' * 100)
print('实验结果汇总')
print('=' * 100)
print()

datasets = ['mvtec', 'visa', 'loco']
dataset_names = {'mvtec': 'MVTec AD', 'visa': 'VisA', 'loco': 'MVTec LOCO'}
variants = ['ours', 'mtl_naive', 'w/o_shared_bottleneck', 'w/o_consistency', 'random_masking', 'separate_features']
variant_names = {
    'ours': 'Ours',
    'mtl_naive': 'MTL-Naive',
    'w/o_shared_bottleneck': 'w/o Shared Bottleneck',
    'w/o_consistency': 'w/o Consistency',
    'random_masking': 'Random Masking',
    'separate_features': 'Separate Features'
}

# 收集所有结果
all_results = {}
for dataset_type in datasets:
    all_results[dataset_type] = {}
    for variant in variants:
        log_file = Path(f'outputs/logs/eval_{variant}_{dataset_type}.log')
        if log_file.exists():
            with open(log_file) as f:
                content = f.read()
                for line in content.split('\n'):
                    if line.strip().startswith('{'):
                        try:
                            all_results[dataset_type][variant] = json.loads(line)
                            break
                        except:
                            pass

# ==========================================
# 表 3: 多数据集结果 (Ours)
# ==========================================
print('表 3: 多数据集结果 (Ours)')
print('-' * 100)
print(f'{\"Dataset\":<15} | {\"PCS\":<8} | {\"GS\":<8} | {\"Pix AUROC\":<12} | {\"AUPRO\":<8} | {\"Img AUROC\":<12}')
print('-' * 100)

for dataset_type in datasets:
    if 'ours' in all_results[dataset_type]:
        r = all_results[dataset_type]['ours']
        pcs = f'{r.get(\"pcs\", 0)*100:.2f}' if r.get('pcs') else 'N/A'
        gs = f'{r.get(\"gs\", 0)*100:.2f}' if r.get('gs') else 'N/A'
        pix = f'{r.get(\"pixel_auroc\", 0)*100:.2f}' if r.get('pixel_auroc') else 'N/A'
        aupro = f'{r.get(\"aupro\", 0)*100:.2f}' if r.get('aupro') else 'N/A'
        img = f'{r.get(\"image_auroc\", 0)*100:.2f}' if r.get('image_auroc') else 'N/A'
        print(f'{dataset_names[dataset_type]:<15} | {pcs:<8} | {gs:<8} | {pix:<12} | {aupro:<8} | {img:<12}')

print()

# ==========================================
# 表 4: 消融实验 (MVTec AD)
# ==========================================
print('表 4: 消融实验 (MVTec AD)')
print('-' * 100)
print(f'{\"Method\":<25} | {\"Pix AUROC\":<12} | {\"AUPRO\":<8} | {\"PCS\":<8} | {\"GS\":<8}')
print('-' * 100)

for variant in variants:
    if variant in all_results['mvtec']:
        r = all_results['mvtec'][variant]
        pix = f'{r.get(\"pixel_auroc\", 0)*100:.2f}' if r.get('pixel_auroc') else 'N/A'
        aupro = f'{r.get(\"aupro\", 0)*100:.2f}' if r.get('aupro') else 'N/A'
        pcs = f'{r.get(\"pcs\", 0)*100:.2f}' if r.get('pcs') else 'N/A'
        gs = f'{r.get(\"gs\", 0)*100:.2f}' if r.get('gs') else 'N/A'
        print(f'{variant_names[variant]:<25} | {pix:<12} | {aupro:<8} | {pcs:<8} | {gs:<8}')

print()
print('=' * 100)
print('✅ 结果报告生成完成')
print('=' * 100)
print()
print('详细结果保存在: outputs/results/')
print('训练日志: outputs/logs/train_*.log')
print('评估日志: outputs/logs/eval_*.log')
print('Checkpoints: outputs/checkpoints/*/')
"

echo ""
echo "=========================================="
echo "🎉 所有实验完成！"
echo "=========================================="
