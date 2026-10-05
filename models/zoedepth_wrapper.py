import torch

def load_zoedepth(device="cuda"):
    """Loads the NYU-pretrained ZoeDepth model."""
    model = torch.hub.load("isl-org/ZoeDepth", "ZoeD_N", pretrained=True)
    model = model.to(device)
    return model


def inspect_structure(model):
    """Print top-level and second-level module names — run this first to verify."""
    for name, module in model.named_children():
        print(f"[top] {name}: {type(module).__name__}")
        for sub_name, _ in module.named_children():
            print(f"    [sub] {name}.{sub_name}")


def freeze_encoder(model, verbose=True):
    """
    Freezes the pretrained encoder backbone (inside core.core.pretrained),
    leaves decoder + metric bins module trainable.
    ZoeDepth's structure: model.core (MidasCore) -> core.core.pretrained (encoder)
                                                   -> core.core.scratch (decoder)
    Everything outside `core` (attractors, bin regressors, projectors) stays trainable.
    """
    frozen_count = 0
    trainable_count = 0

    for name, param in model.named_parameters():
        if "pretrained" in name:  # targets the encoder backbone specifically
            param.requires_grad = False
            frozen_count += 1
        else:
            param.requires_grad = True
            trainable_count += 1

    if verbose:
        print(f"Frozen parameters: {frozen_count}")
        print(f"Trainable parameters: {trainable_count}")

    return model


def unfreeze_all(model):
    """Unfreeze everything — use for full fine-tuning if you later decide encoder needs adapting too."""
    for param in model.parameters():
        param.requires_grad = True
    return model


def count_trainable_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / Total: {total:,} ({100*trainable/total:.1f}%)")