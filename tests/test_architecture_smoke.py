"""Check that the JEPA encoder and predictor can learn from one synthetic batch."""

import copy

import torch
import torch.nn.functional as F

from architecture.model import FlowVisionTransformer, NetFlowTPredictor


@torch.no_grad()
def ema_update(ctx_model: torch.nn.Module, tgt_model: torch.nn.Module, tau: float = 0.996):
    for p_ctx, p_tgt in zip(ctx_model.parameters(), tgt_model.parameters()):
        p_tgt.data.mul_(tau).add_(p_ctx.data, alpha=1.0 - tau)


def run_jepa_smoke_test(device: str = "cpu"):
    torch.manual_seed(42)
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

    # 1. Toy schema matching start-event flow features (no end-event leakage columns)
    cat_cardinalities = [50, 50, 20, 20, 6, 4, 15, 15]  # e.g., src_ip, dst_ip, ports, proto, ver, cric...
    num_continuous = 3  # e.g., scaled start_rtt + cyclical flow_start features
    num_tokens = len(cat_cardinalities) + num_continuous

    B = 16
    M_vis = 7
    M_mask = 4
    embed_dim = 64
    pred_dim = 32

    # Synthetic batch (int64 IDs for categoricals, float32 for continuous)
    x_cat = torch.stack([
        torch.randint(0, card, (B,), device=dev, dtype=torch.long)
        for card in cat_cardinalities
    ], dim=1)
    x_cont = torch.randn(B, num_continuous, device=dev, dtype=torch.float32)

    # Disjoint visible context and masked target column indices per row
    ctx_idx = torch.zeros((B, M_vis), device=dev, dtype=torch.long)
    tgt_idx = torch.zeros((B, M_mask), device=dev, dtype=torch.long)
    for b in range(B):
        perm = torch.randperm(num_tokens, device=dev)
        ctx_idx[b] = torch.sort(perm[:M_vis]).values
        tgt_idx[b] = torch.sort(perm[M_vis : M_vis + M_mask]).values

    # 2. Instantiate context encoder, EMA target encoder, and predictor
    context_encoder = FlowVisionTransformer(
        cat_cardinalities=cat_cardinalities,
        num_continuous=num_continuous,
        embed_dim=embed_dim,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
    ).to(dev)

    target_encoder = copy.deepcopy(context_encoder).to(dev)
    for p in target_encoder.parameters():
        p.requires_grad = False

    predictor = NetFlowTPredictor(
        num_tokens=num_tokens,
        embed_dim=embed_dim,
        predictor_embed_dim=pred_dim,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
    ).to(dev)

    # Verify initial weight parity between context and target encoders
    for (n1, p1), (n2, p2) in zip(context_encoder.named_parameters(), target_encoder.named_parameters()):
        assert n1 == n2 and torch.equal(p1.data, p2.data), f"Initial mismatch on {n1}"

    optimizer = torch.optim.AdamW(
        list(context_encoder.parameters()) + list(predictor.parameters()),
        lr=3e-3,
    )

    # 3. Overfit one batch for 50 steps
    losses = []
    for step in range(50):
        optimizer.zero_grad()

        # Target branch: encode ALL tokens without gradients, then gather masked targets
        with torch.no_grad():
            full_tgt = target_encoder(x_cat, x_cont, masks=None)  # (B, num_tokens, embed_dim)
            gather_t = tgt_idx.unsqueeze(-1).expand(-1, -1, embed_dim)
            z_tgt = torch.gather(full_tgt, dim=1, index=gather_t)  # (B, M_mask, embed_dim)
            z_tgt = F.layer_norm(z_tgt, (embed_dim,))

        # Context branch: encode ONLY visible tokens
        z_ctx = context_encoder(x_cat, x_cont, masks=ctx_idx)  # (B, M_vis, embed_dim)

        # Predictor branch: predict target latents for tgt_idx
        z_pred = predictor(z_ctx, ctx_idx, tgt_idx)  # (B, M_mask, embed_dim)
        z_pred_norm = F.layer_norm(z_pred, (embed_dim,))

        assert z_pred.shape == z_tgt.shape, f"Shape mismatch: {z_pred.shape} vs {z_tgt.shape}"
        loss = F.smooth_l1_loss(z_pred_norm, z_tgt)
        assert torch.isfinite(loss), f"Non-finite loss at step {step}: {loss.item()}"

        loss.backward()
        optimizer.step()
        ema_update(context_encoder, target_encoder, tau=0.99)
        losses.append(loss.item())

    # Check gradients & EMA movement
    ctx_grads = [p.grad for p in context_encoder.parameters() if p.requires_grad]
    tgt_grads = [p.grad for p in target_encoder.parameters()]
    assert all(g is not None for g in ctx_grads), "Missing gradients in context_encoder"
    assert all(g is None for g in tgt_grads), "target_encoder should not receive gradients"
    assert not torch.equal(
        context_encoder.col_identity.data, target_encoder.col_identity.data
    ), "target_encoder did not update via EMA"

    print(f"Step 0 loss:  {losses[0]:.4f}")
    print(f"Step 49 loss: {losses[-1]:.4f}")
    assert losses[-1] < losses[0], "Loss did not decrease on single-batch test"
    print("Smoke test passed!")


def test_jepa_architecture_smoke():
    run_jepa_smoke_test("cpu")


if __name__ == "__main__":
    test_jepa_architecture_smoke()
