#!/bin/bash
# 检查是否已下载 VLM 模型

echo "========================================="
echo "检查 VLM 模型下载状态"
echo "========================================="
echo ""

# 检查常见的模型存储位置
LOCATIONS=(
    "$HOME/.cache/huggingface/hub"
    "/mnt/cpfs/prediction/lipeinan/models"
    "/mnt/cpfs/prediction/models"
    "/workspace/models"
    "/data/models"
)

echo "📍 检查模型存储位置..."
echo ""

FOUND=0

for loc in "${LOCATIONS[@]}"; do
    if [ -d "$loc" ]; then
        echo "✅ 找到目录: $loc"
        
        # 查找 LLaVA 或 InternVL 相关模型
        if ls "$loc" 2>/dev/null | grep -iq "llava\|internvl"; then
            echo "   🎯 发现 VLM 模型:"
            ls -lh "$loc" | grep -i "llava\|internvl" | head -5
            FOUND=1
        else
            echo "   ℹ️  未发现 VLM 模型"
        fi
        echo ""
    fi
done

# 检查 HuggingFace cache
if [ -d "$HOME/.cache/huggingface" ]; then
    echo "📦 HuggingFace 缓存:"
    du -sh "$HOME/.cache/huggingface/hub" 2>/dev/null || echo "  无缓存"
    echo ""
    
    # 列出已下载的模型
    if [ -d "$HOME/.cache/huggingface/hub" ]; then
        echo "已下载的模型:"
        ls -1 "$HOME/.cache/huggingface/hub" 2>/dev/null | grep -E "models--" | sed 's/models--//' | head -10
    fi
    echo ""
fi

# 检查 transformers 缓存
if [ -d "$HOME/.cache/huggingface/transformers" ]; then
    echo "🤗 Transformers 缓存:"
    du -sh "$HOME/.cache/huggingface/transformers" 2>/dev/null
    echo ""
fi

if [ $FOUND -eq 0 ]; then
    echo "❌ 未找到已下载的 VLM 模型"
    echo ""
    echo "可用选项:"
    echo "1. 使用 LLaVA-1.5-7B (推荐)"
    echo "   命令: python3 scripts/train_lite.py --config configs/paper_main.json --use-vlm --llm-model llava-hf/llava-1.5-7b-hf"
    echo ""
    echo "2. 使用 InternVL-7B (论文提及)"
    echo "   命令: python3 scripts/train_lite.py --config configs/paper_main.json --use-vlm --llm-model OpenGVLab/InternVL-7B"
    echo ""
    echo "首次运行会自动下载模型 (~14GB)"
else
    echo "✅ 找到已下载的模型!"
    echo ""
    echo "可以使用 --llm-model 参数指定模型路径"
fi

echo ""
echo "========================================="
