"""Function-preserving expansion of a smaller stage-one network."""
import torch


@torch.no_grad()
def expand_network(net, checkpoint):
    old_c, old_depth = checkpoint["config"]
    channels, depth = net.config
    if checkpoint.get("stage", "stage1") != "stage1" or checkpoint.get("ema") is not None:
        raise ValueError("扩容起点必须是阶段一模型")
    if old_c > channels or old_depth > depth:
        raise ValueError("扩容不支持减少通道数或残差块")
    # Copy the old subnetwork and initially isolate it from new input channels.
    state = net.state_dict()
    for key, old in checkpoint["net"].items():
        dst = state[key]
        if old.ndim >= 2 and dst.shape[1] > old.shape[1]:
            dst[:old.shape[0], old.shape[1]:].zero_()
        dst[tuple(slice(0, dim) for dim in old.shape)].copy_(old)
    # The trunk is nonnegative, so ReLU(x + 0) is an exact identity.
    for block in net.trunk[3 + old_depth:]:
        block.body[-1].weight.zero_()
        block.body[-1].bias.zero_()
