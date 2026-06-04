#!/usr/bin/env python3
"""VLM 快速测试脚本 - 验证 VLMExplanationHead 功能"""

import sys
import os
sys.path.insert(0, 'src')

# 设置 HuggingFace 镜像（加速下载）
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

print("="*70)
print(" DriveNarrate++ VLM 功能测试")
print("="*70)
print()

# 1. 检查依赖
print("1. 检查依赖...")
try:
    import transformers
    import accelerate
    import torch
    print(f"   ✅ transformers {transformers.__version__}")
    print(f"   ✅ accelerate {accelerate.__version__}")
    print(f"   ✅ torch {torch.__version__}")
    print(f"   ✅ CUDA {torch.cuda.is_available()} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'})")
except ImportError as e:
    print(f"   ❌ 依赖缺失: {e}")
    print("   请运行: pip install transformers accelerate")
    sys.exit(1)

print()

# 2. 测试 VLMExplanationHead 加载
print("2. 测试 VLMExplanationHead 加载...")
print("   使用小型模型: TinyLlama/TinyLlama-1.1B-Chat-v1.0")
print("   (首次运行会下载模型，约 2GB，后续会使用缓存)")
print()

try:
    from drivenarrate.models.heads import VLMExplanationHead
    
    head = VLMExplanationHead(
        hidden_dim=512,
        llm_model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        max_generation_length=32,
        freeze_llm=True
    )
    
    print("   ✅ 模型加载成功")
    print(f"   - LLM 参数量: {sum(p.numel() for p in head.llm.parameters()) / 1e9:.2f}B")
    print(f"   - LLM 已冻结: {all(not p.requires_grad for p in head.llm.parameters())}")
    print(f"   - 可训练参数 (prefix projection): {sum(p.numel() for p in head.prefix_projection.parameters())}")
    
except Exception as e:
    print(f"   ❌ 加载失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print()

# 3. 测试前向传播
print("3. 测试前向传播...")
try:
    batch_size = 2
    bottleneck_tokens = torch.randn(batch_size, 9, 512).cuda()
    bottleneck_mask = torch.ones(batch_size, 9, dtype=torch.bool).cuda()
    input_ids = torch.randint(0, 1000, (batch_size, 10)).cuda()
    
    with torch.no_grad():
        output = head(bottleneck_tokens, bottleneck_mask, input_ids)
    
    print(f"   ✅ 前向传播成功")
    print(f"   - 输入: bottleneck_tokens {bottleneck_tokens.shape}")
    print(f"   - 输出: logits {output['logits'].shape}, state {output['state'].shape}")
    
except Exception as e:
    print(f"   ❌ 前向传播失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print()
print("="*70)
print(" ✅ 所有测试通过! VLM 功能就绪")
print("="*70)
print()
print("下一步:")
print("  1. 使用 LLaVA-7B 训练:")
print("     python3 scripts/train_lite.py \\")
print("       --config configs/nuscenes_main.json \\")
print("       --use-vlm \\")
print("       --llm-model llava-hf/llava-1.5-7b-hf")
print()
print("  2. 如需使用本地模型:")
print("     --llm-model /path/to/local/llm")
print()
