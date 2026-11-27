import torch
from typing import Tuple, Callable
import math

def do_nothing(x: torch.Tensor, mode:str=None):
    return x

def find_patch_max_indices(tensor, sx, sy):  # tensor: (B,N)
    b, N = tensor.size()
    n = int(math.sqrt(N))
    tensor = tensor.view(b, n, n)
    h_patches = n // sy
    w_patches = n // sx
    tensor = tensor[:, :h_patches * sy, :w_patches * sx]
    tensor_reshaped = tensor.view(b, h_patches, sy, w_patches, sx)
    tensor_reshaped = tensor_reshaped.permute(0, 1, 3, 2, 4).contiguous()
    tensor_reshaped = tensor_reshaped.view(b, h_patches, w_patches, sy * sx)
    _, max_indices = tensor_reshaped.max(dim=-1, keepdim=True)
    return max_indices

def mps_gather_workaround(input, dim, index):
    if input.shape[-1] == 1:
        return torch.gather(
            input.unsqueeze(-1),
            dim - 1 if dim < 0 else dim,
            index.unsqueeze(-1)
        ).squeeze(-1)
    else:
        return torch.gather(input, dim, index)

def bipartite_soft_matching_random(metric: torch.Tensor,
                                   r: int,
                                   no_rand: bool = False,
                                   generator: torch.Generator = None):
    """
    Partitions the tokens into src and dst and merges r tokens from src to dst.

    Args:
     - metric [B, N, C]: metric to use for similarity
     - r: number of tokens to remove (by merging)
     - no_rand: if true, disable randomness (use top left corner only)
    """
    B, N, _ = metric.shape
    if r <= 0:
        return do_nothing, do_nothing
    gather = mps_gather_workaround if metric.device.type == "mps" else torch.gather
    
    with torch.no_grad():
        if no_rand:
            a_idx = torch.arange(0, N, 2,device=metric.device).reshape(1,-1,1)
            b_idx = torch.arange(1, N, 2,device=metric.device).reshape(1,-1,1)
        else:
            perm = torch.randperm(N, device=metric.device, generator=generator)
            a_idx = perm[:N//2].reshape(1,-1,1)
            b_idx = perm[N//2:].reshape(1,-1,1)
        num_dst = b_idx.shape[1]

        def split(x):
            C = x.shape[-1]
            src = gather(x, dim=1, index=a_idx.expand(B, -1, C))
            dst = gather(x, dim=1, index=b_idx.expand(B, -1, C))
            return src, dst

        # Cosine similarity between A and B
        metric = metric / metric.norm(dim=-1, keepdim=True)
        a, b = split(metric)
        scores = a @ b.transpose(-1, -2)
        r = min(a.shape[1], r)

        # Find the most similar greedily
        node_max, node_idx = scores.max(dim=-1)
        edge_idx = node_max.argsort(dim=-1, descending=True)[..., None]

        unm_idx = edge_idx[..., r:, :]  # Unmerged Tokens
        src_idx = edge_idx[..., :r, :]  # Merged Tokens
        dst_idx = gather(node_idx[..., None], dim=-2, index=src_idx)
        device=metric.device
        # 初始化 cluster_map
        cluster_map = torch.full((B, N), -1, device=device, dtype=torch.long)
        batch_idx = torch.arange(B, device=device)[:, None]  # (B,1)
        b_idx_exp = b_idx.expand(B, -1, -1)  # (B, num_dst, 1)
        cluster_map[batch_idx, b_idx_exp.squeeze(-1)] = torch.arange(num_dst, device=device)
        a_idx_exp = a_idx.expand(B, -1, -1)  # (B, N, 1)
        b_idx_exp = b_idx.expand(B, -1, -1)  # (B, N, 1)
        src_tokens = a_idx_exp.gather(1, src_idx)[:, :, 0]  # (B, M)
        dst_tokens = b_idx_exp.gather(1, dst_idx)[:, :, 0]  # (B, M)
        cluster_map[batch_idx[:, None], src_tokens] = cluster_map[batch_idx[:, None], dst_tokens]
        tokens = a_idx_exp.gather(1, unm_idx)[:, :, 0]  # (B, K)
        base = num_dst
        cluster_map[batch_idx[:, None], tokens] = torch.arange(base, base + unm_idx.shape[1], device=device)[None, :]
        return cluster_map