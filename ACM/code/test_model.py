"""验证三种 variant 的模型前向/反向传播正确性."""

import sys
sys.path.insert(0, "/mnt/cpfs/prediction/lipeinan/ACM/code")

import torch

def test_variant(variant: str, device: str = "cuda"):
    from models.full_model import GroundedDefectModel
    print(f"\n{'='*60}")
    print(f"测试 variant: {variant}")
    print(f"{'='*60}")

    model = GroundedDefectModel(
        variant=variant,
        clip_model="ViT-B-16",
        clip_pretrained="laion400m_e32",
        K=16,
        r_suppress=2,
        image_size=224,
        loc_hidden=256,
        loc_refine_ch=64,
        num_presence=2,
        num_defect_type=6,
        num_location=4,
        suppress_alpha=0.1,
    )
    model = model.to(device)
    model.train()

    # 前向传播 (不带扰动)
    images = torch.randn(2, 3, 224, 224, device=device)
    out = model(images, apply_perturbation=False)
    print(f"  mask_logits shape: {out.mask_logits.shape}")
    print(f"  presence_logits: {out.presence_logits.shape if out.presence_logits is not None else None}")
    print(f"  defect_type_logits: {out.defect_type_logits.shape if out.defect_type_logits is not None else None}")
    print(f"  location_logits: {out.location_logits.shape if out.location_logits is not None else None}")
    print(f"  token_contrib: {out.token_contrib.shape if out.token_contrib is not None else None}")
    print(f"  mask_logits_perturbed: {out.mask_logits_perturbed}")

    # 前向传播 (带扰动)
    out_p = model(images, apply_perturbation=True)
    if out_p.mask_logits_perturbed is not None:
        print(f"  [perturbed] mask_logits_perturbed shape: {out_p.mask_logits_perturbed.shape}")
        print(f"  [perturbed] presence_logits_p: {out_p.presence_logits_p.shape}")
    else:
        print(f"  [perturbed] 未触发扰动 (variant={variant})")

    # 反向传播
    loss = out_p.mask_logits.mean()
    if out_p.presence_logits is not None:
        loss = loss + out_p.presence_logits.mean()
    if out_p.mask_logits_perturbed is not None:
        loss = loss + out_p.mask_logits_perturbed.mean()
    loss.backward()

    # 检查梯度
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    grad_ok = sum(1 for _, p in trainable if p.grad is not None and p.grad.abs().sum() > 0)
    total = len(trainable)
    print(f"  可训练参数: {total}, 有梯度: {grad_ok}")

    # backbone 应该冻结
    backbone_grads = sum(
        1 for n, p in model.named_parameters()
        if "backbone" in n and p.grad is not None and p.grad.abs().sum() > 0
    )
    print(f"  backbone 参数有梯度 (应为0): {backbone_grads}")

    # 参数量统计
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  总参数: {total_params/1e6:.1f}M, 可训练: {trainable_params/1e6:.1f}M")

    print(f"  ✓ {variant} 前向/反向传播正常!")
    return True


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    for v in ["ours", "mtl_naive", "loc_only"]:
        try:
            test_variant(v, device)
        except Exception as e:
            print(f"  ✗ {v} 失败: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "="*60)
    print("所有测试完成!")
