import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from architecture.blocks import FlowVisionTransformer, NetFlowTPredictor


class JEPA(nn.Module):
    """Joint-Embedding Predictive Architecture for tabular network flow tokens.

    Encapsulates:
    - context_encoder: trained with gradients on visible start-event column tokens
    - target_encoder: EMA copy of context_encoder (no gradients) over all start-event tokens
    - predictor: predicts target-encoder latents for masked target column tokens
    - rtt_head: downstream regression head for predicting delta_rtt = end_rtt - start_rtt

    parameters:
    - context_encoder: FlowVisionTransformer for visible start-event tokens
    - predictor: NetFlowTPredictor for predicting target-encoder latents
    - ema_tau: EMA momentum factor for target_encoder update (default 0.996)
    - ema_tau_end: final EMA momentum factor for cosine annealing (default None, no annealing)
    - total_steps: total training steps for cosine annealing (default None, no annealing)
    - loss_type: loss function for latent prediction ('smooth_l1' or 'mse')
    - huber_beta: beta parameter for smooth L1 loss (default 1.0)
    - normalize_targets: whether to layer-normalize latents before loss (default True)
    - head_hidden_dim: hidden dimension for downstream regression head (default 128)
    """

    def __init__(
        self,
        context_encoder: FlowVisionTransformer,
        predictor: NetFlowTPredictor,
        # --- JEPA hyperparameters ---
        ema_tau: float = 0.996,
        ema_tau_end: float | None = None,
        total_steps: int | None = None,
        loss_type: str = "smooth_l1",
        huber_beta: float = 1.0,
        normalize_targets: bool = True,
        head_hidden_dim: int = 128,
        norm_layer=nn.LayerNorm,
        seed: int | None = None,
    ):
        super().__init__()
        assert context_encoder.embed_dim == predictor.embed_dim, (
            f"embed_dim mismatch: context_encoder={context_encoder.embed_dim}"
            f" vs predictor={predictor.embed_dim}"
        )
        assert context_encoder.num_tokens == predictor.num_tokens, (
            f"num_tokens mismatch: context_encoder={context_encoder.num_tokens}"
            f" vs predictor={predictor.num_tokens}"
        )

        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        self.context_encoder = context_encoder
        self.predictor = predictor
        self.embed_dim = context_encoder.embed_dim
        self.num_tokens = context_encoder.num_tokens

        # EMA target encoder initialized as a copy of the context encoder
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for param in self.target_encoder.parameters():
            param.requires_grad = False # never updated via backprop, only via EMA update

        # JEPA training & loss hyperparameters
        # TODO: possible to use MAE or MSE loss ?
        self.ema_tau = ema_tau
        self.ema_tau_end = ema_tau_end if ema_tau_end is not None else ema_tau
        self.total_steps = total_steps
        self.loss_type = loss_type
        self.huber_beta = huber_beta
        self.normalize_targets = normalize_targets

        # downstream regression head for delta_rtt from latent representation
        self.rtt_head = nn.Sequential(
            norm_layer(self.embed_dim),
            nn.Linear(self.embed_dim, head_hidden_dim),
            nn.GELU(),
            nn.Linear(head_hidden_dim, 1),
        )

    def get_ema_tau(self, step: int | None = None) -> float:
        """Return constant or cosine-annealed EMA momentum factor tau."""
        if step is None or self.total_steps is None or self.total_steps <= 1:
            return self.ema_tau
        progress = min(max(step / (self.total_steps - 1), 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.ema_tau_end - (self.ema_tau_end - self.ema_tau) * cosine

    @torch.no_grad()
    def update_target_encoder(self, step: int | None = None) -> float:
        """EMA update: target_params <- tau * target_params + (1 - tau) * context_params."""
        tau = self.get_ema_tau(step)
        for p_ctx, p_tgt in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            # update target encoder parameters with EMA of context encoder parameters
            p_tgt.data.mul_(tau).add_(p_ctx.data, alpha=1.0 - tau)
        return tau

    @staticmethod
    def _gather_targets(full_latents: torch.Tensor, tgt_masks) -> torch.Tensor:
        """Gather target latents matching tgt_masks (tensor or list of tensors)."""
        mask_list = tgt_masks if isinstance(tgt_masks, list) else [tgt_masks]
        gathered = []
        dim = full_latents.size(-1)
        for m in mask_list:
            idx = m.unsqueeze(-1).expand(-1, -1, dim)
            gathered.append(torch.gather(full_latents, dim=1, index=idx))
        return torch.cat(gathered, dim=0)

    def _compute_loss(self, z_pred: torch.Tensor, z_tgt: torch.Tensor) -> torch.Tensor:
        if self.normalize_targets:
            z_pred = F.layer_norm(z_pred, (z_pred.size(-1),))
            z_tgt = F.layer_norm(z_tgt, (z_tgt.size(-1),))
        if self.loss_type == "smooth_l1":
            return F.smooth_l1_loss(z_pred, z_tgt, beta=self.huber_beta)
        if self.loss_type == "mse":
            return F.mse_loss(z_pred, z_tgt)
        if self.loss_type == "l1":
            return F.l1_loss(z_pred, z_tgt)
        raise ValueError(f"Unsupported loss_type '{self.loss_type}'. Use 'smooth_l1' /'mse' /'l1'.")

    @staticmethod
    @torch.no_grad()
    def compute_collapse_metrics(latents: torch.Tensor) -> dict[str, float]:
        """Compute batch feature std and effective rank to monitor representation collapse.

        latents: (B, N, D) or (B, D)
        """
        flows = latents.float()
        if flows.ndim == 3:
            flows = flows.mean(dim=1)
        if flows.size(0) < 2:
            return {"feat_std": 0.0, "effective_rank": 0.0}

        # Subtract one flow first so identical rows center to exactly zero.
        differences = flows - flows[:1]
        centered = differences - differences.mean(dim=0, keepdim=True)
        feat_std = centered.std(dim=0, unbiased=False).mean().item()

        # Effective rank via singular value entropy
        s = torch.linalg.svdvals(centered)
        s_sum = s.sum()
        if s_sum <= 0:
            eff_rank = 0.0
        else:
            p = s / s_sum
            p = p[p > 0]
            entropy = -(p * torch.log(p)).sum().item()
            eff_rank = math.exp(entropy)

        return {"feat_std": feat_std, "effective_rank": eff_rank}

    # ------------------------------------------------------------------
    # Phase 1: Self-supervised JEPA pretraining (unlabeled start-event features)
    # ------------------------------------------------------------------
    def pretrain_step(
        self,
        x_cat: torch.Tensor,
        x_cont: torch.Tensor,
        ctx_masks,
        tgt_masks,
        step: int | None = None,
        log_collapse: bool = False,
    ) -> dict[str, torch.Tensor | float | dict[str, float]]:
        """Compute the latent loss. The training loop updates the target after its optimizer step."""
        self.target_encoder.eval()

        with torch.no_grad():
            full_tgt = self.target_encoder(x_cat, x_cont, masks=None)
            z_tgt = self._gather_targets(full_tgt, tgt_masks)

        z_ctx = self.context_encoder(x_cat, x_cont, masks=ctx_masks)
        z_pred = self.predictor(z_ctx, ctx_masks, tgt_masks)
        loss = self._compute_loss(z_pred, z_tgt)

        out: dict[str, torch.Tensor | float | dict[str, float]] = {
            "loss": loss,
            "z_pred": z_pred,
            "z_tgt": z_tgt,
            "ema_tau": self.get_ema_tau(step),
        }
        if log_collapse:
            out["collapse"] = self.compute_collapse_metrics(full_tgt)
        return out

    # ------------------------------------------------------------------
    # Shared representation extractor for downstream & inference
    # ------------------------------------------------------------------
    def encode_flow(
        self,
        x_cat: torch.Tensor,
        x_cont: torch.Tensor,
        use_target_encoder: bool = True,
        freeze_encoder: bool = False,
    ) -> torch.Tensor:
        """Encode all start-event column tokens and mean-pool to (B, embed_dim)."""
        encoder = self.target_encoder if use_target_encoder else self.context_encoder
        if freeze_encoder:
            with torch.no_grad():
                tokens = encoder(x_cat, x_cont, masks=None)
        else:
            tokens = encoder(x_cat, x_cont, masks=None)
        return tokens.mean(dim=1)

    # ------------------------------------------------------------------
    # Phase 2: Downstream supervised fine-tuning / probing for delta_rtt
    # ------------------------------------------------------------------
    def finetune_step(
        self,
        x_cat: torch.Tensor,
        x_cont: torch.Tensor,
        target_delta_rtt: torch.Tensor,
        use_target_encoder: bool = True,
        freeze_encoder: bool = True,
    ) -> dict[str, torch.Tensor]:
        enc = self.target_encoder if use_target_encoder else self.context_encoder

        if freeze_encoder:
            self.context_encoder.eval()
            self.target_encoder.eval()
        else:
            for p in enc.parameters():
                p.requires_grad = True
            enc.train()

        pooled = self.encode_flow(
            x_cat,
            x_cont,
            use_target_encoder=use_target_encoder,
            freeze_encoder=freeze_encoder,
        )
        return self.probe_step(pooled, target_delta_rtt)

    def probe_step(self, pooled, target_delta_rtt):
        """Use exactly the same regression loss with live or cached embeddings."""
        self.rtt_head.train()
        pred_delta_rtt = self.rtt_head(pooled).squeeze(-1)
        target = target_delta_rtt.view(-1).to(pred_delta_rtt.dtype)
        loss = F.smooth_l1_loss(pred_delta_rtt, target, beta=self.huber_beta)
        return {"loss": loss, "pred_delta_rtt": pred_delta_rtt}

    # ------------------------------------------------------------------
    # Phase 3: Inference on new start-event flow inputs
    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict_delta_rtt(
        self,
        x_cat: torch.Tensor,
        x_cont: torch.Tensor,
        use_target_encoder: bool = True,
    ) -> torch.Tensor:
        self.eval()
        pooled = self.encode_flow(
            x_cat,
            x_cont,
            use_target_encoder=use_target_encoder,
            freeze_encoder=True,
        )
        return self.rtt_head(pooled).squeeze(-1)
