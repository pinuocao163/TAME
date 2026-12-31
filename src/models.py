import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class OrthogonalDecouplingLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x_shared, x_specific):
        x_shared = x_shared.view(-1, x_shared.size(-1))
        x_specific = x_specific.view(-1, x_specific.size(-1))
        if x_shared.size(0) == 0:
            return x_shared.new_tensor(0.0)
        x_shared_norm = F.normalize(x_shared, p=2, dim=1)
        x_specific_norm = F.normalize(x_specific, p=2, dim=1)
        correlation_matrix = torch.matmul(x_shared_norm.t(), x_specific_norm)
        return torch.norm(correlation_matrix, p='fro') / x_shared.size(0)


class MaskedKLDivLoss(nn.Module):
    """Dispersion-weighted cross-view KL loss L_view^q (Eq. 14)."""

    def __init__(self, reliability_floor=0.2):
        super().__init__()
        self.loss = nn.KLDivLoss(reduction='none')
        if not 0.0 <= reliability_floor <= 1.0:
            raise ValueError('reliability_floor must be in [0, 1]')
        self.reliability_floor = float(reliability_floor)

    def forward(self, log_pred, target, mask, u_student=None):
        valid = mask.reshape(-1).bool()
        loss_elements = self.loss(log_pred[valid], target[valid])
        loss_per_sample = loss_elements.sum(dim=-1)
        if u_student is not None:
            u_detached = u_student.detach().reshape(-1)[valid]
            weight = torch.clamp(1.0 - u_detached, min=self.reliability_floor)
        else:
            weight = torch.ones_like(loss_per_sample)
        loss_per_sample = loss_per_sample * weight
        denom = valid.sum().clamp_min(1)
        return torch.sum(loss_per_sample) / denom


class MaskedEvidentialLoss(nn.Module):
    """Dirichlet supervision loss L_dir (Eq. 13 & Appendix A.1)."""

    def __init__(self, kl_weight=1.0):
        super().__init__()
        self.kl_weight = kl_weight

    @staticmethod
    def _kl_to_uniform(alpha):
        num_classes = alpha.size(-1)
        sum_alpha = alpha.sum(dim=-1, keepdim=True)
        log_norm = torch.lgamma(sum_alpha) - torch.lgamma(alpha).sum(dim=-1, keepdim=True)
        log_norm_uniform = -torch.lgamma(
            torch.tensor(float(num_classes), device=alpha.device, dtype=alpha.dtype)
        )
        digamma_term = ((alpha - 1.0) * (torch.digamma(alpha) - torch.digamma(sum_alpha))).sum(
            dim=-1, keepdim=True
        )
        return (log_norm + log_norm_uniform + digamma_term).squeeze(-1)

    def forward(self, alpha, target, mask):
        valid = mask.reshape(-1).bool()
        alpha = alpha[valid]
        target = target[valid]
        num_classes = alpha.size(-1)
        target_one_hot = F.one_hot(target, num_classes=num_classes).to(alpha.dtype)
        strength = alpha.sum(dim=-1, keepdim=True)
        mean = alpha / strength
        fit = ((target_one_hot - mean) ** 2).sum(dim=-1)
        variance = (alpha * (strength - alpha) / (strength.pow(2) * (strength + 1.0))).sum(dim=-1)
        adjusted_alpha = target_one_hot + (1.0 - target_one_hot) * alpha
        kl = self._kl_to_uniform(adjusted_alpha)
        return (fit + variance + self.kl_weight * kl).sum() / valid.sum().clamp_min(1)


class MaskedNLLLoss(nn.Module):
    def __init__(self, weight=None):
        super().__init__()
        self.weight = weight
        self.loss = nn.NLLLoss(weight=weight, reduction='sum')

    def forward(self, pred, target, mask):
        valid = mask.reshape(-1).bool()
        target = target[valid]
        loss = self.loss(pred[valid], target)
        if self.weight is None:
            return loss / valid.sum().clamp_min(1)
        denom = self.weight[target].sum().clamp_min(torch.finfo(pred.dtype).tiny)
        return loss / denom


def gelu(x):
    return F.gelu(x)


def compute_dirichlet_alpha(logits, evidence_temp=1.0, centered=True):
    """Dirichlet parameters alpha_c = 1 + softplus(xi_c) (Appendix A.1)."""
    if centered:
        xi = logits - logits.mean(dim=-1, keepdim=True)
    else:
        xi = logits
    return 1.0 + F.softplus(xi / evidence_temp)


def matched_dense_width(budget_params, d_model):
    """Hidden width w = round((B - 3d) / (2d + 1)) matching budget B within d (Appendix B.1)."""
    return int(round((budget_params - 3 * d_model) / (2 * d_model + 1)))


def _deterministic_orthogonal(dim, seed=1337):
    gen = torch.Generator(device='cpu')
    gen.manual_seed(int(seed))
    mat = torch.randn((dim, dim), generator=gen, dtype=torch.float32)
    q, r = torch.linalg.qr(mat)
    signs = torch.sign(torch.diag(r))
    signs[signs == 0] = 1.0
    return q * signs.unsqueeze(0)


class UnfrozenTextEncoder(nn.Module):
    """End-to-end unfrozen RoBERTa encoder for utterance-level [CLS] features (Tables 2, 10, 12, and 13)."""

    def __init__(self, model_name='roberta-large', max_length=128, top_layers=None):
        super().__init__()
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                'transformers is required when --unfreeze-text-encoder is enabled.'
            ) from exc
        self.model_name = model_name
        self.max_length = int(max_length)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        self.hidden_size = int(self.encoder.config.hidden_size)
        if top_layers is not None:
            blocks = self.encoder.encoder.layer
            if not 1 <= top_layers <= len(blocks):
                raise ValueError(f'top_layers must be between 1 and {len(blocks)}')
            self.encoder.requires_grad_(False)
            for block in blocks[-top_layers:]:
                block.requires_grad_(True)

    def forward(self, raw_sentences, lengths, device):
        bsz = len(raw_sentences)
        max_len = max(lengths) if lengths else 1
        flat_texts = []
        coords = []
        for b, (sents, length) in enumerate(zip(raw_sentences, lengths)):
            for i in range(int(length)):
                flat_texts.append(sents[i] if i < len(sents) else '')
                coords.append((i, b))

        out = torch.zeros((max_len, bsz, self.hidden_size), device=device, dtype=torch.float32)
        if not flat_texts:
            return out

        enc = self.tokenizer(
            flat_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt',
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        hidden = self.encoder(**enc).last_hidden_state[:, 0, :]
        out = out.to(hidden.dtype)
        row_idx = torch.tensor([c[0] for c in coords], device=device, dtype=torch.long)
        col_idx = torch.tensor([c[1] for c in coords], device=device, dtype=torch.long)
        out[row_idx, col_idx] = hidden
        return out


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1, use_ln=True):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.use_ln = use_ln
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6) if use_ln else nn.Identity()
        self.dropout_1 = nn.Dropout(dropout)
        self.dropout_2 = nn.Dropout(dropout)

    def forward(self, u, shortcut=None):
        if shortcut is None:
            shortcut = u
        inter = self.dropout_1(gelu(self.w_1(self.layer_norm(u))))
        return self.dropout_2(self.w_2(inter)) + shortcut


class ParallelExpert(nn.Module):
    """Conditioning control (iii): parallel normalization and projection LN_x(x)B_k + LN_h(h)C_k."""

    def __init__(self, d_model, d_ff, dropout=0.1, use_ln=True):
        super().__init__()
        self.ln_x = nn.LayerNorm(d_model, eps=1e-6) if use_ln else nn.Identity()
        self.ln_h = nn.LayerNorm(d_model, eps=1e-6) if use_ln else nn.Identity()
        self.b_k = nn.Linear(d_model, d_ff)
        self.c_k = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout_1 = nn.Dropout(dropout)
        self.dropout_2 = nn.Dropout(dropout)

    def forward(self, x, h=None):
        if h is None:
            inter = self.b_k(self.ln_x(x))
        else:
            inter = self.b_k(self.ln_x(x)) + self.c_k(self.ln_h(h))
        inter = self.dropout_1(gelu(inter))
        return self.dropout_2(self.w_2(inter)) + x


class ExpertInputConditioner(nn.Module):
    """Expert conditioning variants (Section 3.2 & Appendix C.2)."""

    def __init__(self, d_model, cond_type='dynamic', rank=7):
        super().__init__()
        self.cond_type = cond_type
        if cond_type == 'dynamic':
            self.gate = nn.Linear(2 * d_model, d_model)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        elif cond_type == 'rank7':
            self.r1 = nn.Linear(d_model, rank, bias=False)
            self.r2 = nn.Linear(rank, d_model, bias=False)
        elif cond_type == 'film':
            self.gamma = nn.Linear(d_model, d_model)
            self.beta = nn.Linear(d_model, d_model)
            nn.init.zeros_(self.gamma.weight)
            nn.init.zeros_(self.gamma.bias)
            nn.init.zeros_(self.beta.weight)
            nn.init.zeros_(self.beta.bias)
        elif cond_type not in ('additive', 'shortcut', 'parallel'):
            raise ValueError(f'Unknown expert conditioning type: {cond_type}')

    def forward(self, x, h):
        if h is None:
            return x
        if self.cond_type in ('additive', 'shortcut', 'parallel'):
            return x + h
        if self.cond_type == 'dynamic':
            g = torch.sigmoid(self.gate(torch.cat([x, h], dim=-1)))
            return x + g * h
        if self.cond_type == 'rank7':
            return x + self.r2(self.r1(h))
        if self.cond_type == 'film':
            return (1.0 + self.gamma(h)) * x + self.beta(h)
        return x + h


def build_causal_mask(seq_len, device):
    return torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)


def compute_topology_bias(
    spk_idx,
    w_spk,
    w_dist,
    bias_mode='both',
    zero_diag=False,
    permute_speakers=False,
    perm_seed=None,
    valid_mask=None,
    bias_spk_idx=None,
):
    """Relational bias Phi_ij = w_s * 1[s_i = s_j] - w_t * |i - j| (Eq. 2)."""
    bsz, seq_len = spk_idx.shape
    device = spk_idx.device
    if bias_mode == 'none':
        return spk_idx.new_zeros((bsz, seq_len, seq_len), dtype=torch.float32)

    pos = torch.arange(seq_len, device=device).float()
    dist_mat = torch.abs(pos.unsqueeze(0) - pos.unsqueeze(1)).unsqueeze(0).expand(bsz, seq_len, seq_len)

    if bias_spk_idx is not None:
        spk_for_bias = bias_spk_idx
    elif permute_speakers:
        spk_for_bias = spk_idx.clone()
        gen = torch.Generator(device=device) if perm_seed is not None else None
        if gen is not None:
            gen.manual_seed(int(perm_seed))
        for b in range(bsz):
            if valid_mask is not None:
                vidx = torch.nonzero(valid_mask[b], as_tuple=False).squeeze(-1)
                if vidx.numel() > 1:
                    perm = vidx[torch.randperm(vidx.numel(), device=device, generator=gen)]
                    spk_for_bias[b, vidx] = spk_idx[b, perm]
            else:
                perm = torch.randperm(seq_len, device=device, generator=gen)
                spk_for_bias[b] = spk_idx[b, perm]
    else:
        spk_for_bias = spk_idx

    spk_mat = (spk_for_bias.unsqueeze(1) == spk_for_bias.unsqueeze(2)).float()
    if zero_diag:
        eye = torch.eye(seq_len, device=device).unsqueeze(0)
        spk_mat = spk_mat * (1.0 - eye)

    phi = torch.zeros((bsz, seq_len, seq_len), device=device, dtype=torch.float32)
    if bias_mode in ('both', 'speaker'):
        phi = phi + w_spk * spk_mat
    if bias_mode in ('both', 'distance'):
        phi = phi - w_dist * dist_mat
    return phi


class RelationalMoELayer(nn.Module):
    """Stage-2 relational attention and Context-Routed MoE / dense FFN head (Section 3.1-3.2)."""

    def __init__(
        self,
        d_model,
        d_ff,
        num_experts,
        dropout=0.1,
        bottleneck_in_path=True,
        placement='gate',
        expert_cond='dynamic',
        bias_mode='both',
        zero_diag=False,
        fixed_bias=False,
        permute_speakers=False,
        norm_policy='default',
        sg_balance=False,
        causal_mask=False,
        logvar_max=10.0,
        determ_bottleneck=False,
        use_bottleneck=True,
        ungrouped=False,
        top_k=0,
        router_summary=None,
        expert_summary=None,
        variant='tamed',
        dense_single_width=1167,
        dense_two_width=518,
        separate_stage2=False,
        placebo_scale=1.0,
        pathway_dropout=0.0,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.d_model = d_model
        self.placement = placement
        self.variant = variant
        self.is_dense_single = variant == 'dense_single'
        self.is_dense_two = variant == 'dense_two_path'
        # Both dense FFN controls read x + h (Appendix B.1 Table 6 & Appendix C.3).
        self.expert_cond = 'additive' if (self.is_dense_single or self.is_dense_two) else expert_cond
        self.bias_mode = bias_mode
        self.zero_diag = zero_diag
        self.fixed_bias = fixed_bias
        self.permute_speakers = permute_speakers
        self.norm_policy = norm_policy
        self.sg_balance = sg_balance
        self.causal_mask = causal_mask
        self.logvar_max = float(logvar_max)
        self.determ_bottleneck = determ_bottleneck
        self.use_bottleneck = use_bottleneck
        self.ungrouped = ungrouped
        self.top_k = int(top_k)
        self.separate_stage2 = separate_stage2
        self.placebo_scale = float(placebo_scale)
        self.pathway_dropout = float(pathway_dropout)

        if router_summary is None:
            self.router_summary = 'drop' if placement in ('input', 'onepass') else 'phi'
        else:
            self.router_summary = router_summary
        if expert_summary is None:
            if self.is_dense_single or self.is_dense_two:
                self.expert_summary = 'phi'
            else:
                self.expert_summary = 'drop' if placement in ('gate', 'onepass') else 'phi'
        else:
            self.expert_summary = expert_summary

        self._override_router_summary = None
        self._override_expert_summary = None
        self._override_perturb_h = None

        self.num_specific = num_experts // 2
        self.num_shared = num_experts - self.num_specific
        self.bottleneck_in_path = bottleneck_in_path

        if norm_policy == 'both_ln':
            self.router_ln = nn.LayerNorm(d_model, eps=1e-6)
            expert_ln = True
            self.shared_pre_ln = False
        elif norm_policy == 'neither_ln':
            self.router_ln = nn.Identity()
            expert_ln = False
            self.shared_pre_ln = False
        elif norm_policy == 'shared_pre_ln':
            self.router_ln = nn.Identity()
            self.pre_ln_x = nn.LayerNorm(d_model, eps=1e-6)
            self.pre_ln_h = nn.LayerNorm(d_model, eps=1e-6)
            expert_ln = False
            self.shared_pre_ln = True
        else:
            self.router_ln = nn.Identity()
            expert_ln = True
            self.shared_pre_ln = False

        if self.is_dense_single:
            self.dense_ffn = PositionwiseFeedForward(d_model, dense_single_width, dropout, use_ln=expert_ln)
        elif self.is_dense_two:
            self.dense_direct = PositionwiseFeedForward(d_model, dense_two_width, dropout, use_ln=expert_ln)
            self.dense_bottleneck = PositionwiseFeedForward(d_model, dense_two_width, dropout, use_ln=expert_ln)
        else:
            if self.expert_cond == 'parallel':
                self.experts = nn.ModuleList(
                    [ParallelExpert(d_model, d_ff, dropout, use_ln=expert_ln) for _ in range(num_experts)]
                )
            else:
                self.experts = nn.ModuleList(
                    [PositionwiseFeedForward(d_model, d_ff, dropout, use_ln=expert_ln) for _ in range(num_experts)]
                )

        self.needs_conditioner = (
            placement in ('input', 'joint')
            or self.expert_summary != 'drop'
            or self.is_dense_single
            or self.is_dense_two
        )
        self.conditioner = (
            ExpertInputConditioner(d_model, cond_type=self.expert_cond) if self.needs_conditioner else None
        )

        self.router_q = nn.Linear(d_model, d_model)
        self.router_k = nn.Linear(d_model, d_model)
        self.router_v = nn.Linear(d_model, d_model)

        init_dist = math.log(math.expm1(0.1))
        init_spk = math.log(math.expm1(1.0))
        if fixed_bias:
            self.register_buffer('raw_w_dist', torch.tensor(init_dist))
            self.register_buffer('raw_w_spk', torch.tensor(init_spk))
        else:
            self.raw_w_dist = nn.Parameter(torch.tensor(init_dist))
            self.raw_w_spk = nn.Parameter(torch.tensor(init_spk))

        if separate_stage2:
            self.expert_q = nn.Linear(d_model, d_model)
            self.expert_k = nn.Linear(d_model, d_model)
            self.expert_v = nn.Linear(d_model, d_model)
            self.expert_q.load_state_dict(self.router_q.state_dict())
            self.expert_k.load_state_dict(self.router_k.state_dict())
            self.expert_v.load_state_dict(self.router_v.state_dict())
            if fixed_bias:
                self.register_buffer('expert_raw_w_dist', torch.tensor(init_dist))
                self.register_buffer('expert_raw_w_spk', torch.tensor(init_spk))
            else:
                self.expert_raw_w_dist = nn.Parameter(self.raw_w_dist.detach().clone())
                self.expert_raw_w_spk = nn.Parameter(self.raw_w_spk.detach().clone())
        else:
            self.expert_q = None
            self.expert_k = None
            self.expert_v = None
            self.expert_raw_w_dist = None
            self.expert_raw_w_spk = None

        self.router_out = None if (self.is_dense_single or self.is_dense_two) else nn.Linear(d_model, num_experts)
        if self.use_bottleneck and not (self.ungrouped or self.is_dense_single):
            self.vib_mu = nn.Linear(d_model, d_model)
            self.vib_logvar = nn.Linear(d_model, d_model)
        else:
            self.vib_mu = None
            self.vib_logvar = None
        self.ortho_loss = OrthogonalDecouplingLoss()

        # Non-persistent fixed orthogonal map for placebo perturbation (Appendix D.1).
        # Uses an isolated CPU generator so model init RNG and checkpoints are unaffected.
        self.register_buffer('placebo_orth', _deterministic_orthogonal(d_model, seed=1337), persistent=False)

        self.last_x = None
        self.last_attn_phi = None
        self.last_attn_zero = None
        self.last_h_phi = None
        self.last_h_zero = None
        self.last_v = None
        self.last_expert_weights = None
        self.last_shared_pre_bottleneck = None
        self.last_shared_post_bottleneck = None

    def set_ablation_override(
        self,
        router_summary=None,
        expert_summary=None,
        perturb_h=None,
    ):
        self._override_router_summary = router_summary
        self._override_expert_summary = expert_summary
        self._override_perturb_h = perturb_h

    def clear_ablation_override(self):
        self.set_ablation_override()

    def summary_sources(self):
        """Identify the tensor producers read by the intact router and expert bank."""
        sources = set()
        if self.router_out is not None and self.router_summary != 'drop':
            sources.add((self.router_q, self.router_k, self.router_v, self.router_summary))
        if self.expert_summary != 'drop':
            projections = (self.expert_q, self.expert_k, self.expert_v) if self.separate_stage2 else (
                self.router_q, self.router_k, self.router_v
            )
            sources.add((*projections, self.expert_summary))
        return sources

    def _compute_attn_summary(
        self,
        q,
        k,
        v,
        valid_mask,
        spk_idx,
        raw_w_spk,
        raw_w_dist,
        use_bias=True,
        bias_spk_idx=None,
    ):
        bsz, seq_len, dim = q.shape
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(dim)
        if use_bias and self.bias_mode != 'none':
            w_dist = F.softplus(raw_w_dist)
            w_spk = F.softplus(raw_w_spk)
            phi = compute_topology_bias(
                spk_idx,
                w_spk,
                w_dist,
                bias_mode=self.bias_mode,
                zero_diag=self.zero_diag,
                permute_speakers=self.permute_speakers,
                valid_mask=valid_mask,
                bias_spk_idx=bias_spk_idx,
            )
            scores = scores + phi

        key_mask = ~valid_mask.unsqueeze(1).expand(bsz, seq_len, seq_len)
        if self.causal_mask:
            key_mask = key_mask | build_causal_mask(seq_len, q.device).unsqueeze(0)

        all_masked = key_mask.all(dim=-1, keepdim=True)
        if all_masked.any():
            eye = torch.eye(seq_len, device=q.device, dtype=torch.bool).unsqueeze(0)
            key_mask = torch.where(all_masked, ~eye, key_mask)

        scores = scores.masked_fill(key_mask, -1e10)
        attn_weights = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn_weights, v)
        return ctx, attn_weights

    def _compute_placebo_summary(self, h_phi, h_zero):
        """Perturbation of h_phi with norm placebo_scale * ||h_phi - h_zero||_2 orthogonal to (h_phi - h_zero) (Appendix A.4 & D.1)."""
        diff = h_phi - h_zero
        target_norm = diff.norm(dim=-1, keepdim=True)
        rot = torch.matmul(h_phi, self.placebo_orth.to(device=h_phi.device, dtype=h_phi.dtype))
        diff_sq = (diff * diff).sum(dim=-1, keepdim=True)
        proj = ((rot * diff).sum(dim=-1, keepdim=True) / (diff_sq + 1e-12)) * diff
        orth_dir = rot - proj
        orth_norm = orth_dir.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return h_phi + (self.placebo_scale * target_norm) * (orth_dir / orth_norm)

    def _select_summary(self, kind, h_phi, h_zero, valid_mask):
        if kind == 'drop':
            return None
        if kind == 'phi':
            return h_phi
        if kind == 'zero':
            return h_zero
        if kind == 'placebo':
            return self._compute_placebo_summary(h_phi, h_zero)
        if kind == 'mean':
            valid_f = valid_mask.unsqueeze(-1).to(h_phi.dtype)
            mean_h = (h_phi * valid_f).sum(dim=1, keepdim=True) / valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            return mean_h.expand_as(h_phi)
        if kind == 'resample':
            bsz = h_phi.size(0)
            out = h_phi.clone()
            for b in range(bsz):
                vidx = torch.nonzero(valid_mask[b], as_tuple=False).squeeze(-1)
                if vidx.numel() > 1:
                    perm = vidx[torch.randperm(vidx.numel(), device=h_phi.device)]
                    out[b, vidx] = h_phi[b, perm]
            return out
        return h_phi

    def _apply_topk(self, logits):
        if self.top_k <= 0 or self.top_k >= self.num_experts:
            return F.softmax(logits, dim=-1)
        if self.ungrouped:
            vals, idx = torch.topk(logits, self.top_k, dim=-1)
            probs = torch.zeros_like(logits)
            probs.scatter_(-1, idx, F.softmax(vals, dim=-1))
            return probs
        k_each = max(1, min(self.top_k, self.num_specific))
        probs = torch.zeros_like(logits)
        d_logits = logits[..., :self.num_specific]
        b_logits = logits[..., self.num_specific:]
        dv, di = torch.topk(d_logits, k_each, dim=-1)
        bv, bi = torch.topk(b_logits, k_each, dim=-1)
        probs_d = torch.zeros_like(d_logits).scatter_(-1, di, F.softmax(dv, dim=-1))
        probs_b = torch.zeros_like(b_logits).scatter_(-1, bi, F.softmax(bv, dim=-1))
        full_p = F.softmax(logits, dim=-1)
        m_d = full_p[..., :self.num_specific].sum(dim=-1, keepdim=True)
        m_b = full_p[..., self.num_specific:].sum(dim=-1, keepdim=True)
        probs[..., :self.num_specific] = m_d * probs_d
        probs[..., self.num_specific:] = m_b * probs_b
        return probs

    def forward(self, x, spk_idx, valid_mask, bias_spk_idx=None, expert_x=None):
        ex = x if expert_x is None else expert_x
        r_kind = self._override_router_summary if self._override_router_summary is not None else self.router_summary
        e_kind = self._override_expert_summary if self._override_expert_summary is not None else self.expert_summary
        if (
            self.training
            and self.pathway_dropout > 0.0
            and self._override_router_summary is None
            and self._override_expert_summary is None
        ):
            if r_kind == 'phi' and torch.rand((), device=x.device).item() < self.pathway_dropout:
                r_kind = 'zero'
            if e_kind == 'phi' and torch.rand((), device=x.device).item() < self.pathway_dropout:
                e_kind = 'zero'

        r_need_phi = r_kind in ('phi', 'mean', 'resample', 'placebo')
        r_need_zero = r_kind in ('zero', 'placebo')
        e_need_phi = e_kind in ('phi', 'mean', 'resample', 'placebo')
        e_need_zero = e_kind in ('zero', 'placebo')

        h_r_phi = h_r_zero = attn_phi = attn_zero = v_proj = None
        if self.separate_stage2:
            if r_need_phi or r_need_zero:
                rq = self.router_q(x)
                rk = self.router_k(x)
                v_proj = self.router_v(x)
                if r_need_phi:
                    h_r_phi, attn_phi = self._compute_attn_summary(
                        rq, rk, v_proj, valid_mask, spk_idx,
                        self.raw_w_spk, self.raw_w_dist, use_bias=True, bias_spk_idx=bias_spk_idx,
                    )
                if r_need_zero:
                    h_r_zero, attn_zero = self._compute_attn_summary(
                        rq, rk, v_proj, valid_mask, spk_idx,
                        self.raw_w_spk, self.raw_w_dist, use_bias=False, bias_spk_idx=bias_spk_idx,
                    )
            h_e_phi = h_e_zero = None
            if e_need_phi or e_need_zero:
                eq = self.expert_q(x)
                ek = self.expert_k(x)
                ev = self.expert_v(x)
                if e_need_phi:
                    h_e_phi, _ = self._compute_attn_summary(
                        eq, ek, ev, valid_mask, spk_idx,
                        self.expert_raw_w_spk, self.expert_raw_w_dist, use_bias=True, bias_spk_idx=bias_spk_idx,
                    )
                if e_need_zero:
                    h_e_zero, _ = self._compute_attn_summary(
                        eq, ek, ev, valid_mask, spk_idx,
                        self.expert_raw_w_spk, self.expert_raw_w_dist, use_bias=False, bias_spk_idx=bias_spk_idx,
                    )
        else:
            need_phi = r_need_phi or e_need_phi
            need_zero = r_need_zero or e_need_zero
            if need_phi or need_zero:
                rq = self.router_q(x)
                rk = self.router_k(x)
                v_proj = self.router_v(x)
                if need_phi:
                    h_r_phi, attn_phi = self._compute_attn_summary(
                        rq, rk, v_proj, valid_mask, spk_idx,
                        self.raw_w_spk, self.raw_w_dist, use_bias=True, bias_spk_idx=bias_spk_idx,
                    )
                if need_zero:
                    h_r_zero, attn_zero = self._compute_attn_summary(
                        rq, rk, v_proj, valid_mask, spk_idx,
                        self.raw_w_spk, self.raw_w_dist, use_bias=False, bias_spk_idx=bias_spk_idx,
                    )
            h_e_phi = h_r_phi
            h_e_zero = h_r_zero

        self.last_x = x.detach()
        self.last_attn_phi = attn_phi.detach() if attn_phi is not None else None
        self.last_attn_zero = attn_zero.detach() if attn_zero is not None else None
        self.last_h_phi = h_r_phi.detach() if h_r_phi is not None else None
        self.last_h_zero = h_r_zero.detach() if h_r_zero is not None else None
        self.last_v = v_proj.detach() if v_proj is not None else None

        h_r = self._select_summary(r_kind, h_r_phi, h_r_zero, valid_mask)
        h_e = self._select_summary(e_kind, h_e_phi, h_e_zero, valid_mask)

        if self._override_perturb_h is not None:
            if h_r is not None:
                h_r = h_r + self._override_perturb_h
            if h_e is not None:
                h_e = h_e + self._override_perturb_h

        valid_float = valid_mask.unsqueeze(-1).to(x.dtype)
        valid_count = valid_float.sum().clamp_min(1.0)

        if self.is_dense_single or self.is_dense_two:
            if self.shared_pre_ln:
                u_e = self.pre_ln_x(ex) + (self.pre_ln_h(h_e) if h_e is not None else 0.0)
            else:
                u_e = self.conditioner(ex, h_e) if (self.conditioner is not None and h_e is not None) else ex
            if self.is_dense_single:
                out = self.dense_ffn(u_e, shortcut=ex)
                zero = x.new_tensor(0.0)
                return out, zero, zero, zero
            direct_out = 0.5 * self.dense_direct(u_e, shortcut=ex)
            shared_out = 0.5 * self.dense_bottleneck(u_e, shortcut=ex)
            if self.use_bottleneck and self.vib_mu is not None:
                mu = self.vib_mu(shared_out)
                logvar = torch.clamp(self.vib_logvar(shared_out), min=-15.0, max=self.logvar_max)
                if self.training and not self.determ_bottleneck:
                    z_shared = mu + torch.randn_like(logvar) * torch.exp(0.5 * logvar)
                else:
                    z_shared = mu
                vib_terms = (1.0 + logvar - mu.pow(2) - torch.exp(logvar)) * valid_float
                vib_loss = -0.5 * torch.sum(vib_terms) / valid_count
                mi_loss = self.ortho_loss(z_shared[valid_mask], direct_out[valid_mask])
                out = direct_out + (z_shared if self.bottleneck_in_path else shared_out)
            else:
                out = direct_out + shared_out
                vib_loss = x.new_tensor(0.0)
                mi_loss = x.new_tensor(0.0)
            return out, x.new_tensor(0.0), vib_loss, mi_loss

        if self.shared_pre_ln:
            r_in = self.pre_ln_x(x) + (self.pre_ln_h(h_r) if h_r is not None else 0.0)
        else:
            r_in = x + h_r if h_r is not None else x
        gate_logits = self.router_out(self.router_ln(r_in))
        expert_weights = self._apply_topk(gate_logits)
        expert_weights = expert_weights * valid_float
        self.last_expert_weights = expert_weights.detach()

        if self.sg_balance and h_r is not None:
            if self.shared_pre_ln:
                r_bal_in = self.pre_ln_x(x) + self.pre_ln_h(h_r.detach())
            else:
                r_bal_in = x + h_r.detach()
            bal_weights = self._apply_topk(self.router_out(self.router_ln(r_bal_in))) * valid_float
        else:
            bal_weights = expert_weights
        importance = bal_weights.sum(dim=(0, 1)) / valid_count
        moe_balance_loss = (self.num_experts * importance.square().sum() - 1.0) * valid_mask.any()

        if self.shared_pre_ln:
            u_e = self.pre_ln_x(ex) + (self.pre_ln_h(h_e) if h_e is not None else 0.0)
        elif self.conditioner is not None and h_e is not None:
            u_e = self.conditioner(ex, h_e)
        else:
            u_e = ex
        shortcut = (ex + h_e) if (self.expert_cond == 'shortcut' and h_e is not None) else ex

        specific_out = torch.zeros_like(ex)
        shared_out = torch.zeros_like(ex)
        if self.ungrouped and 0 < self.top_k < self.num_experts:
            flat_weights = expert_weights.flatten(0, 1)
            flat_u = u_e.flatten(0, 1)
            flat_x = ex.flatten(0, 1)
            flat_shortcut = shortcut.flatten(0, 1)
            flat_h = h_e.flatten(0, 1) if h_e is not None else None
            out = torch.zeros_like(flat_x)
            for i, expert in enumerate(self.experts):
                rows = flat_weights[:, i].nonzero(as_tuple=True)[0]
                if rows.numel() == 0:
                    continue
                if self.expert_cond == 'parallel':
                    values = expert(flat_x[rows], flat_h[rows] if flat_h is not None else None)
                else:
                    values = expert(flat_u[rows], shortcut=flat_shortcut[rows])
                out = out.index_add(0, rows, values * flat_weights[rows, i, None])
            zero = x.new_zeros(())
            return out.reshape_as(ex), moe_balance_loss, zero, zero

        for i, expert in enumerate(self.experts):
            if self.expert_cond == 'parallel':
                e_out = expert(ex, h_e)
            else:
                e_out = expert(u_e, shortcut=shortcut)
            weighted_e_out = expert_weights[:, :, i].unsqueeze(-1) * e_out
            if self.ungrouped or i < self.num_specific:
                specific_out = specific_out + weighted_e_out
            else:
                shared_out = shared_out + weighted_e_out

        if self.ungrouped or not self.use_bottleneck or self.vib_mu is None:
            out = specific_out + shared_out
            vib_loss = x.new_tensor(0.0)
            mi_loss = x.new_tensor(0.0)
            self.last_shared_pre_bottleneck = shared_out.detach()
            self.last_shared_post_bottleneck = shared_out.detach()
        else:
            mu = self.vib_mu(shared_out)
            logvar = torch.clamp(self.vib_logvar(shared_out), min=-15.0, max=self.logvar_max)
            if self.training and not self.determ_bottleneck:
                z_shared = mu + torch.randn_like(logvar) * torch.exp(0.5 * logvar)
            else:
                z_shared = mu
            self.last_shared_pre_bottleneck = shared_out.detach()
            self.last_shared_post_bottleneck = z_shared.detach()
            out = specific_out + (z_shared if self.bottleneck_in_path else shared_out)
            vib_terms = (1.0 + logvar - mu.pow(2) - torch.exp(logvar)) * valid_float
            vib_loss = -0.5 * torch.sum(vib_terms) / valid_count
            mi_loss = self.ortho_loss(z_shared[valid_mask], specific_out[valid_mask])

        return out, moe_balance_loss, vib_loss, mi_loss


class CrossModalAttention(nn.Module):
    """Stage-1 multi-head cross-modal attention (Eq. 1) with optional relational bias (K=4, K=6) and head ablation."""

    def __init__(
        self,
        head_count,
        model_dim,
        dropout=0.1,
        causal_mask=False,
        stage1_bias=False,
        stage1_summary='phi',
        zero_diag=False,
        fixed_bias=False,
        permute_speakers=False,
        active_heads=None,
    ):
        assert model_dim % head_count == 0
        super().__init__()
        self.dim_per_head = model_dim // head_count
        self.model_dim = model_dim
        self.total_head_count = head_count
        self.head_count = head_count if active_heads is None else int(active_heads)
        self.causal_mask = causal_mask
        self.stage1_bias = stage1_bias
        self.stage1_summary = stage1_summary
        self.zero_diag = zero_diag
        self.permute_speakers = permute_speakers
        self._override_stage1_summary = None
        self._override_head_mask = None

        inner_dim = self.head_count * self.dim_per_head
        if inner_dim > 0:
            self.linear_k = nn.Linear(model_dim, inner_dim)
            self.linear_v = nn.Linear(model_dim, inner_dim)
            self.linear_q = nn.Linear(model_dim, inner_dim)
            self.linear = nn.Linear(inner_dim, model_dim)
        else:
            self.linear_k = self.linear_v = self.linear_q = self.linear = None
        self.softmax = nn.Softmax(dim=-1)

        if stage1_bias:
            init_dist = math.log(math.expm1(0.1))
            init_spk = math.log(math.expm1(1.0))
            if fixed_bias:
                self.register_buffer('raw_w_dist', torch.tensor(init_dist))
                self.register_buffer('raw_w_spk', torch.tensor(init_spk))
            else:
                self.raw_w_dist = nn.Parameter(torch.tensor(init_dist))
                self.raw_w_spk = nn.Parameter(torch.tensor(init_spk))

    def set_stage1_override(self, stage1_summary=None):
        self._override_stage1_summary = stage1_summary

    def set_head_override(self, head_mask=None):
        self._override_head_mask = head_mask

    def forward(self, key, value, query, mask=None, spk_idx=None, bias_spk_idx=None, same_turn=False):
        if self.head_count == 0 or self.linear is None:
            return query.new_zeros(query.shape)
        if same_turn:
            return self.linear(self.linear_v(value))
        batch_size = key.size(0)
        seq_len = key.size(1)
        dim_per_head = self.dim_per_head
        head_count = self.head_count

        key = self.linear_k(key).view(batch_size, -1, head_count, dim_per_head).transpose(1, 2)
        value = self.linear_v(value).view(batch_size, -1, head_count, dim_per_head).transpose(1, 2)
        query = self.linear_q(query).view(batch_size, -1, head_count, dim_per_head).transpose(1, 2)

        query = query / math.sqrt(dim_per_head)
        scores = torch.matmul(query, key.transpose(2, 3))

        s1_mode = self._override_stage1_summary if self._override_stage1_summary is not None else self.stage1_summary
        if self.stage1_bias and s1_mode == 'phi' and spk_idx is not None:
            valid_mask = ~mask.squeeze(1) if mask is not None else None
            phi = compute_topology_bias(
                spk_idx,
                F.softplus(self.raw_w_spk),
                F.softplus(self.raw_w_dist),
                bias_mode='both',
                zero_diag=self.zero_diag,
                permute_speakers=self.permute_speakers,
                valid_mask=valid_mask,
                bias_spk_idx=bias_spk_idx,
            )
            scores = scores + phi.unsqueeze(1)

        if mask is not None:
            attn_mask = mask.unsqueeze(1).expand_as(scores)
            if self.causal_mask:
                causal = build_causal_mask(seq_len, scores.device).view(1, 1, seq_len, seq_len)
                attn_mask = attn_mask | causal
            scores = scores.masked_fill(attn_mask, -1e10)
        elif self.causal_mask:
            causal = build_causal_mask(seq_len, scores.device).view(1, 1, seq_len, seq_len)
            scores = scores.masked_fill(causal, -1e10)

        attn = self.softmax(scores)
        attended = torch.matmul(attn, value)
        if self._override_head_mask is not None:
            hmask = torch.as_tensor(self._override_head_mask, device=attended.device, dtype=attended.dtype)
            attended = attended * hmask.view(1, head_count, 1, 1)
        context = attended.transpose(1, 2).contiguous().view(
            batch_size, -1, head_count * dim_per_head
        )
        return self.linear(context)


class PositionalEncoding(nn.Module):
    def __init__(self, dim, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float) * -(math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(position.float() * div_term)
        pe[:, 1::2] = torch.cos(position.float() * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x, speaker_emb):
        return x + self.pe[:, :x.size(1)] + speaker_emb


class MoEEncoderLayer(nn.Module):
    def __init__(self, d_model, heads, d_ff, num_experts, dropout, **moe_kwargs):
        super().__init__()
        causal_mask = moe_kwargs.get('causal_mask', False)
        stage1_bias = moe_kwargs.pop('stage1_bias', False)
        stage1_summary = moe_kwargs.pop('stage1_summary', 'phi')
        self.context_free_experts = moe_kwargs.pop('context_free_experts', False)
        self.same_turn_experts = moe_kwargs.pop('same_turn_experts', False)
        self.self_attn = CrossModalAttention(
            heads,
            d_model,
            dropout=dropout,
            causal_mask=causal_mask,
            stage1_bias=stage1_bias,
            stage1_summary=stage1_summary,
            zero_diag=moe_kwargs.get('zero_diag', False),
            fixed_bias=moe_kwargs.get('fixed_bias', False),
            permute_speakers=moe_kwargs.get('permute_speakers', False),
        )
        self.moe_layer = RelationalMoELayer(d_model, d_ff, num_experts, dropout, **moe_kwargs)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, layer_idx, inputs_a, inputs_b, mask, spk_idx, bias_spk_idx=None):
        valid_mask = ~mask
        if layer_idx != 0:
            inputs_b = self.layer_norm(inputs_b)
        mask_2d = mask.unsqueeze(1)
        context = self.self_attn(
            inputs_a, inputs_a, inputs_b, mask=mask_2d, spk_idx=spk_idx, bias_spk_idx=bias_spk_idx
        )
        out = self.dropout(context) + inputs_b
        expert_x = inputs_b if self.context_free_experts else None
        if self.same_turn_experts:
            local = self.self_attn(inputs_a, inputs_a, inputs_b, same_turn=True)
            expert_x = inputs_b + self.dropout(local)
        return self.moe_layer(out, spk_idx, valid_mask, bias_spk_idx=bias_spk_idx, expert_x=expert_x)


class MoEEncoder(nn.Module):
    def __init__(self, d_model, d_ff, heads, layers, num_experts=8, dropout=0.1, **moe_kwargs):
        super().__init__()
        self.d_model = d_model
        self.layers = layers
        self.pos_emb = PositionalEncoding(d_model)
        self.moe_inter = nn.ModuleList(
            [MoEEncoderLayer(d_model, heads, d_ff, num_experts, dropout, **dict(moe_kwargs)) for _ in range(layers)]
        )

    def forward(self, x_a, x_b, mask, speaker_emb, spk_idx, bias_spk_idx=None):
        t_balance = t_vib = t_mi = x_b.new_tensor(0.0)
        self_attention = x_a is x_b
        x_b = self.pos_emb(x_b, speaker_emb)
        if not self_attention:
            x_a = self.pos_emb(x_a, speaker_emb)
        for i, layer in enumerate(self.moe_inter):
            source = x_b if self_attention else x_a
            x_b, bal, vib, mi = layer(i, source, x_b, mask.eq(0), spk_idx, bias_spk_idx=bias_spk_idx)
            t_balance = t_balance + bal
            t_vib = t_vib + vib
            t_mi = t_mi + mi
        return x_b, t_balance, t_vib, t_mi


class UnimodalGatedFusion(nn.Module):
    """Per-branch sigmoid gate (Eq. 12) with optional relational bias for K=6 (Appendix D.3)."""

    def __init__(
        self,
        hidden_size,
        dataset,
        gate_bias_mode='none',
        gate_summary=None,
        zero_diag=False,
        fixed_bias=False,
        permute_speakers=False,
        causal_mask=False,
    ):
        super().__init__()
        self.fc = nn.Linear(hidden_size, hidden_size, bias=False)

        self.gate_bias_mode = gate_bias_mode
        if gate_summary is not None:
            self.gate_summary = gate_summary
        elif gate_bias_mode == 'phi':
            self.gate_summary = 'phi'
        elif gate_bias_mode == 'zero':
            self.gate_summary = 'zero'
        else:
            self.gate_summary = 'drop'
        self.zero_diag = zero_diag
        self.fixed_bias = fixed_bias
        self.permute_speakers = permute_speakers
        self.causal_mask = causal_mask
        self._override_gate_summary = None

        if gate_bias_mode != 'none':
            self.bias_q = nn.Linear(hidden_size, hidden_size)
            self.bias_k = nn.Linear(hidden_size, hidden_size)
            self.bias_v = nn.Linear(hidden_size, hidden_size)
            self.bias_out = nn.Linear(hidden_size, hidden_size, bias=False)
            nn.init.zeros_(self.bias_out.weight)
            init_dist = math.log(math.expm1(0.1))
            init_spk = math.log(math.expm1(1.0))
            if fixed_bias:
                self.register_buffer('raw_w_dist', torch.tensor(init_dist))
                self.register_buffer('raw_w_spk', torch.tensor(init_spk))
            else:
                self.raw_w_dist = nn.Parameter(torch.tensor(init_dist))
                self.raw_w_spk = nn.Parameter(torch.tensor(init_spk))

    def set_gate_override(self, gate_summary=None):
        self._override_gate_summary = gate_summary

    def _compute_gate_bias(self, branch_tensor, spk_idx, valid_mask, use_bias, bias_spk_idx=None):
        bsz, seq_len, dim = branch_tensor.shape
        q = self.bias_q(branch_tensor)
        k = self.bias_k(branch_tensor)
        v = self.bias_v(branch_tensor)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(dim)
        if use_bias and spk_idx is not None:
            phi = compute_topology_bias(
                spk_idx,
                F.softplus(self.raw_w_spk),
                F.softplus(self.raw_w_dist),
                bias_mode='both',
                zero_diag=self.zero_diag,
                permute_speakers=self.permute_speakers,
                valid_mask=valid_mask,
                bias_spk_idx=bias_spk_idx,
            )
            scores = scores + phi
        key_mask = ~valid_mask.unsqueeze(1).expand(bsz, seq_len, seq_len)
        if self.causal_mask:
            key_mask = key_mask | build_causal_mask(seq_len, q.device).unsqueeze(0)
        all_masked = key_mask.all(dim=-1, keepdim=True)
        if all_masked.any():
            eye = torch.eye(seq_len, device=q.device, dtype=torch.bool).unsqueeze(0)
            key_mask = torch.where(all_masked, ~eye, key_mask)
        scores = scores.masked_fill(key_mask, -1e10)
        attn = F.softmax(scores, dim=-1)
        return self.bias_out(torch.matmul(attn, v))

    def forward(self, a, spk_idx=None, valid_mask=None, bias_spk_idx=None):
        gate_logits = self.fc(a)
        mode = self._override_gate_summary if self._override_gate_summary is not None else self.gate_summary
        if self.gate_bias_mode != 'none' and mode in ('phi', 'zero') and valid_mask is not None:
            use_bias = mode == 'phi'
            gate_logits = gate_logits + self._compute_gate_bias(
                a, spk_idx, valid_mask, use_bias=use_bias, bias_spk_idx=bias_spk_idx
            )
        return torch.sigmoid(gate_logits) * a


class MultimodalGatedFusion(nn.Module):
    """Coordinate-wise view fusion (Eq. 12) with optional relational bias for K=4, K=6 (Appendix D.3)."""

    def __init__(
        self,
        hidden_size,
        fusion_bias_mode='none',
        fusion_summary=None,
        zero_diag=False,
        fixed_bias=False,
        permute_speakers=False,
        causal_mask=False,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.fc = nn.Linear(hidden_size, hidden_size, bias=False)
        self.softmax = nn.Softmax(dim=-2)
        self.fusion_bias_mode = fusion_bias_mode
        if fusion_summary is not None:
            self.fusion_summary = fusion_summary
        elif fusion_bias_mode == 'phi':
            self.fusion_summary = 'phi'
        elif fusion_bias_mode == 'zero':
            self.fusion_summary = 'zero'
        else:
            self.fusion_summary = 'drop'
        self.zero_diag = zero_diag
        self.fixed_bias = fixed_bias
        self.permute_speakers = permute_speakers
        self.causal_mask = causal_mask
        self._override_fusion_summary = None

        if fusion_bias_mode != 'none':
            self.bias_q = nn.Linear(hidden_size, hidden_size)
            self.bias_k = nn.Linear(hidden_size, hidden_size)
            self.bias_v = nn.Linear(hidden_size, hidden_size)
            self.bias_out = nn.Linear(hidden_size, hidden_size, bias=False)
            nn.init.zeros_(self.bias_out.weight)
            init_dist = math.log(math.expm1(0.1))
            init_spk = math.log(math.expm1(1.0))
            if fixed_bias:
                self.register_buffer('raw_w_dist', torch.tensor(init_dist))
                self.register_buffer('raw_w_spk', torch.tensor(init_spk))
            else:
                self.raw_w_dist = nn.Parameter(torch.tensor(init_dist))
                self.raw_w_spk = nn.Parameter(torch.tensor(init_spk))

    def set_fusion_override(self, fusion_summary=None):
        self._override_fusion_summary = fusion_summary

    def _compute_fusion_bias(self, view_tensor, spk_idx, valid_mask, use_bias, bias_spk_idx=None):
        bsz, seq_len, dim = view_tensor.shape
        q = self.bias_q(view_tensor)
        k = self.bias_k(view_tensor)
        v = self.bias_v(view_tensor)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(dim)
        if use_bias and spk_idx is not None:
            phi = compute_topology_bias(
                spk_idx,
                F.softplus(self.raw_w_spk),
                F.softplus(self.raw_w_dist),
                bias_mode='both',
                zero_diag=self.zero_diag,
                permute_speakers=self.permute_speakers,
                valid_mask=valid_mask,
                bias_spk_idx=bias_spk_idx,
            )
            scores = scores + phi
        key_mask = ~valid_mask.unsqueeze(1).expand(bsz, seq_len, seq_len)
        if self.causal_mask:
            key_mask = key_mask | build_causal_mask(seq_len, q.device).unsqueeze(0)
        all_masked = key_mask.all(dim=-1, keepdim=True)
        if all_masked.any():
            eye = torch.eye(seq_len, device=q.device, dtype=torch.bool).unsqueeze(0)
            key_mask = torch.where(all_masked, ~eye, key_mask)
        scores = scores.masked_fill(key_mask, -1e10)
        attn = F.softmax(scores, dim=-1)
        return self.bias_out(torch.matmul(attn, v))

    def forward(self, a, b, c, spk_idx=None, valid_mask=None, bias_spk_idx=None):
        utters = torch.cat([a.unsqueeze(-2), b.unsqueeze(-2), c.unsqueeze(-2)], dim=-2)
        utters_fc = torch.cat(
            [self.fc(a).unsqueeze(-2), self.fc(b).unsqueeze(-2), self.fc(c).unsqueeze(-2)],
            dim=-2,
        )
        mode = self._override_fusion_summary if self._override_fusion_summary is not None else self.fusion_summary
        if self.fusion_bias_mode != 'none' and mode in ('phi', 'zero') and valid_mask is not None:
            use_bias = mode == 'phi'
            shift_a = self._compute_fusion_bias(a, spk_idx, valid_mask, use_bias, bias_spk_idx=bias_spk_idx)
            shift_b = self._compute_fusion_bias(b, spk_idx, valid_mask, use_bias, bias_spk_idx=bias_spk_idx)
            shift_c = self._compute_fusion_bias(c, spk_idx, valid_mask, use_bias, bias_spk_idx=bias_spk_idx)
            utters_fc = utters_fc + torch.cat(
                [shift_a.unsqueeze(-2), shift_b.unsqueeze(-2), shift_c.unsqueeze(-2)],
                dim=-2,
            )
        utters_softmax = self.softmax(utters_fc)
        return torch.sum(utters_softmax * utters, dim=-2, keepdim=False)


class TAMEDModel(nn.Module):
    """TAMED: Topology-Aware Mixture of Experts for Dialogue (Section 3 & Appendix A.1)."""

    _version = 2

    def __init__(
        self,
        dataset,
        temp,
        d_text,
        d_visual,
        d_audio,
        n_heads,
        n_classes,
        hidden_dim,
        n_speakers,
        dropout,
        num_experts=8,
        evidence_temp=1.0,
        bottleneck_in_path=True,
        center_evidence=True,
        placement='gate',
        expert_cond='dynamic',
        bias_mode='both',
        zero_diag=False,
        fixed_bias=False,
        permute_speakers=False,
        stage1_bias=False,
        stage1_summary='phi',
        stage1_text_summary=None,
        stage1_av_summary=None,
        norm_policy='default',
        sg_balance=False,
        causal_mask=False,
        variant='tamed',
        logvar_max=10.0,
        determ_bottleneck=False,
        no_bottleneck=False,
        top_k=0,
        router_summary=None,
        expert_summary=None,
        freeze_attn=False,
        context_free_experts=False,
        same_turn_experts=False,
        separate_stage2=False,
        fusion_bias_mode='none',
        fusion_summary=None,
        branch_gate_bias_mode='none',
        branch_gate_summary=None,
        dense_single_width=1167,
        dense_two_width=518,
        text_encoder=None,
        placebo_scale=1.0,
        pathway_dropout=0.0,
    ):
        super().__init__()
        self.temp = temp
        self.n_classes = n_classes
        self.n_speakers = n_speakers
        self.evidence_temp = evidence_temp
        self.center_evidence = center_evidence
        self.variant = variant
        self.placement = placement
        self.text_encoder = text_encoder

        use_bottleneck = not (no_bottleneck or variant in ('plain_moe', 'plain_moe_sup'))
        ungrouped = variant in ('plain_moe', 'plain_moe_sup')

        self.speaker_embeddings = nn.Embedding(n_speakers + 1, hidden_dim, padding_idx=n_speakers)
        self.textf_input = nn.Conv1d(d_text, hidden_dim, kernel_size=1, padding=0, bias=False)
        self.acouf_input = nn.Conv1d(d_audio, hidden_dim, kernel_size=1, padding=0, bias=False)
        self.visuf_input = nn.Conv1d(d_visual, hidden_dim, kernel_size=1, padding=0, bias=False)

        base_moe_kwargs = dict(
            bottleneck_in_path=bottleneck_in_path,
            placement=placement,
            expert_cond=expert_cond,
            bias_mode=bias_mode,
            zero_diag=zero_diag,
            fixed_bias=fixed_bias,
            permute_speakers=permute_speakers,
            stage1_bias=stage1_bias,
            norm_policy=norm_policy,
            sg_balance=sg_balance,
            causal_mask=causal_mask,
            context_free_experts=context_free_experts,
            same_turn_experts=same_turn_experts,
            separate_stage2=separate_stage2,
            logvar_max=logvar_max,
            determ_bottleneck=determ_bottleneck,
            use_bottleneck=use_bottleneck,
            ungrouped=ungrouped,
            top_k=top_k,
            router_summary=router_summary,
            expert_summary=expert_summary,
            variant=variant,
            dense_single_width=dense_single_width,
            dense_two_width=dense_two_width,
            placebo_scale=placebo_scale,
            pathway_dropout=pathway_dropout,
        )

        text_s1_summary = stage1_text_summary if stage1_text_summary is not None else stage1_summary
        av_s1_summary = stage1_av_summary if stage1_av_summary is not None else stage1_summary
        text_moe_kwargs = dict(base_moe_kwargs, stage1_summary=text_s1_summary)
        av_moe_kwargs = dict(base_moe_kwargs, stage1_summary=av_s1_summary)

        encoder_args = (hidden_dim, hidden_dim, n_heads, 1, num_experts, dropout)
        self.t_t = MoEEncoder(*encoder_args, **text_moe_kwargs)
        self.a_t = MoEEncoder(*encoder_args, **text_moe_kwargs)
        self.v_t = MoEEncoder(*encoder_args, **text_moe_kwargs)
        self.a_a = MoEEncoder(*encoder_args, **av_moe_kwargs)
        self.t_a = MoEEncoder(*encoder_args, **av_moe_kwargs)
        self.v_a = MoEEncoder(*encoder_args, **av_moe_kwargs)
        self.v_v = MoEEncoder(*encoder_args, **av_moe_kwargs)
        self.t_v = MoEEncoder(*encoder_args, **av_moe_kwargs)
        self.a_v = MoEEncoder(*encoder_args, **av_moe_kwargs)

        self.text_branches = [self.t_t, self.a_t, self.v_t]
        self.av_branches = [self.a_a, self.t_a, self.v_a, self.v_v, self.t_v, self.a_v]
        self.branches = self.text_branches + self.av_branches

        if freeze_attn:
            self.freeze_attention_stages()

        gate_kwargs = dict(
            gate_bias_mode=branch_gate_bias_mode,
            gate_summary=branch_gate_summary,
            zero_diag=zero_diag,
            fixed_bias=fixed_bias,
            permute_speakers=permute_speakers,
            causal_mask=causal_mask,
        )
        self.t_t_gate = UnimodalGatedFusion(hidden_dim, dataset, **gate_kwargs)
        self.a_t_gate = UnimodalGatedFusion(hidden_dim, dataset, **gate_kwargs)
        self.v_t_gate = UnimodalGatedFusion(hidden_dim, dataset, **gate_kwargs)
        self.a_a_gate = UnimodalGatedFusion(hidden_dim, dataset, **gate_kwargs)
        self.t_a_gate = UnimodalGatedFusion(hidden_dim, dataset, **gate_kwargs)
        self.v_a_gate = UnimodalGatedFusion(hidden_dim, dataset, **gate_kwargs)
        self.v_v_gate = UnimodalGatedFusion(hidden_dim, dataset, **gate_kwargs)
        self.t_v_gate = UnimodalGatedFusion(hidden_dim, dataset, **gate_kwargs)
        self.a_v_gate = UnimodalGatedFusion(hidden_dim, dataset, **gate_kwargs)
        self.branch_gates = [
            self.t_t_gate, self.a_t_gate, self.v_t_gate,
            self.a_a_gate, self.t_a_gate, self.v_a_gate,
            self.v_v_gate, self.t_v_gate, self.a_v_gate,
        ]

        self.features_reduce_t = nn.Linear(3 * hidden_dim, hidden_dim)
        self.features_reduce_a = nn.Linear(3 * hidden_dim, hidden_dim)
        self.features_reduce_v = nn.Linear(3 * hidden_dim, hidden_dim)
        self.last_gate = MultimodalGatedFusion(
            hidden_dim,
            fusion_bias_mode=fusion_bias_mode,
            fusion_summary=fusion_summary,
            zero_diag=zero_diag,
            fixed_bias=fixed_bias,
            permute_speakers=permute_speakers,
            causal_mask=causal_mask,
        )

        self.t_output_layer = nn.Sequential(nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, n_classes))
        self.a_output_layer = nn.Sequential(nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, n_classes))
        self.v_output_layer = nn.Sequential(nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, n_classes))
        self.all_output_layer = nn.Linear(hidden_dim, n_classes)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if local_metadata.get('version', 1) < 2:
            # Older checkpoints concatenated the self branch first for audio and video.
            for view, source_order in (('a', (1, 0, 2)), ('v', (1, 2, 0))):
                key = f'{prefix}features_reduce_{view}.weight'
                if key in state_dict:
                    blocks = state_dict[key].chunk(3, dim=1)
                    state_dict[key] = torch.cat([blocks[i] for i in source_order], dim=1)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def freeze_attention_stages(self):
        for mod in (self.textf_input, self.acouf_input, self.visuf_input, self.speaker_embeddings):
            for p in mod.parameters():
                p.requires_grad = False
        for br in self.branches:
            for layer in br.moe_inter:
                for p in layer.self_attn.parameters():
                    p.requires_grad = False
                for name in ('router_q', 'router_k', 'router_v', 'expert_q', 'expert_k', 'expert_v'):
                    sub = getattr(layer.moe_layer, name, None)
                    if sub is not None:
                        for p in sub.parameters():
                            p.requires_grad = False
                for pname in ('raw_w_dist', 'raw_w_spk', 'expert_raw_w_dist', 'expert_raw_w_spk'):
                    param = getattr(layer.moe_layer, pname, None)
                    if isinstance(param, nn.Parameter):
                        param.requires_grad = False
        self.attention_frozen = True
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if getattr(self, 'attention_frozen', False):
            for branch in self.branches:
                for layer in branch.moe_inter:
                    layer.dropout.eval()
        return self

    def set_ablation_override(
        self,
        stage1_summary=None,
        stage1_text_summary=None,
        stage1_av_summary=None,
        fusion_summary=None,
        branch_gate_summary=None,
        **kwargs,
    ):
        t_s1 = stage1_text_summary if stage1_text_summary is not None else stage1_summary
        av_s1 = stage1_av_summary if stage1_av_summary is not None else stage1_summary
        for br in self.text_branches:
            for layer in br.moe_inter:
                layer.self_attn.set_stage1_override(t_s1)
                layer.moe_layer.set_ablation_override(**kwargs)
        for br in self.av_branches:
            for layer in br.moe_inter:
                layer.self_attn.set_stage1_override(av_s1)
                layer.moe_layer.set_ablation_override(**kwargs)
        for gate in self.branch_gates:
            gate.set_gate_override(branch_gate_summary)
        self.last_gate.set_fusion_override(fusion_summary)

    def clear_ablation_override(self):
        for br in self.branches:
            for layer in br.moe_inter:
                layer.self_attn.set_stage1_override(None)
                layer.moe_layer.clear_ablation_override()
        for gate in self.branch_gates:
            gate.set_gate_override(None)
        self.last_gate.set_fusion_override(None)

    def iter_moe_layers(self):
        for br in self.branches:
            for layer in br.moe_inter:
                yield layer.moe_layer

    def forward(self, textf, visuf, acouf, u_mask, qmask, dia_len, bias_spk_idx=None, raw_sentences=None):
        if self.text_encoder is not None and raw_sentences is not None:
            textf = self.text_encoder(raw_sentences, dia_len, device=u_mask.device)

        spk_idx = torch.argmax(qmask, -1)
        pad = self.n_speakers
        for i, length in enumerate(dia_len):
            spk_idx[i, length:] = pad
        spk_embeddings = self.speaker_embeddings(spk_idx)

        textf = self.textf_input(textf.permute(1, 2, 0)).transpose(1, 2)
        acouf = self.acouf_input(acouf.permute(1, 2, 0)).transpose(1, 2)
        visuf = self.visuf_input(visuf.permute(1, 2, 0)).transpose(1, 2)

        def run_encoder(enc, x_a, x_b):
            return enc(x_a, x_b, u_mask, spk_embeddings, spk_idx, bias_spk_idx=bias_spk_idx)

        t_t_out, bal1, vib1, mi1 = run_encoder(self.t_t, textf, textf)
        a_t_out, bal2, vib2, mi2 = run_encoder(self.a_t, acouf, textf)
        v_t_out, bal3, vib3, mi3 = run_encoder(self.v_t, visuf, textf)
        a_a_out, bal4, vib4, mi4 = run_encoder(self.a_a, acouf, acouf)
        t_a_out, bal5, vib5, mi5 = run_encoder(self.t_a, textf, acouf)
        v_a_out, bal6, vib6, mi6 = run_encoder(self.v_a, visuf, acouf)
        v_v_out, bal7, vib7, mi7 = run_encoder(self.v_v, visuf, visuf)
        t_v_out, bal8, vib8, mi8 = run_encoder(self.t_v, textf, visuf)
        a_v_out, bal9, vib9, mi9 = run_encoder(self.a_v, acouf, visuf)

        total_balance = bal1 + bal2 + bal3 + bal4 + bal5 + bal6 + bal7 + bal8 + bal9
        total_vib = vib1 + vib2 + vib3 + vib4 + vib5 + vib6 + vib7 + vib8 + vib9
        total_mi = mi1 + mi2 + mi3 + mi4 + mi5 + mi6 + mi7 + mi8 + mi9

        valid_mask = ~u_mask.eq(0)
        t_t_out = self.t_t_gate(t_t_out, spk_idx=spk_idx, valid_mask=valid_mask, bias_spk_idx=bias_spk_idx)
        a_t_out = self.a_t_gate(a_t_out, spk_idx=spk_idx, valid_mask=valid_mask, bias_spk_idx=bias_spk_idx)
        v_t_out = self.v_t_gate(v_t_out, spk_idx=spk_idx, valid_mask=valid_mask, bias_spk_idx=bias_spk_idx)
        a_a_out = self.a_a_gate(a_a_out, spk_idx=spk_idx, valid_mask=valid_mask, bias_spk_idx=bias_spk_idx)
        t_a_out = self.t_a_gate(t_a_out, spk_idx=spk_idx, valid_mask=valid_mask, bias_spk_idx=bias_spk_idx)
        v_a_out = self.v_a_gate(v_a_out, spk_idx=spk_idx, valid_mask=valid_mask, bias_spk_idx=bias_spk_idx)
        v_v_out = self.v_v_gate(v_v_out, spk_idx=spk_idx, valid_mask=valid_mask, bias_spk_idx=bias_spk_idx)
        t_v_out = self.t_v_gate(t_v_out, spk_idx=spk_idx, valid_mask=valid_mask, bias_spk_idx=bias_spk_idx)
        a_v_out = self.a_v_gate(a_v_out, spk_idx=spk_idx, valid_mask=valid_mask, bias_spk_idx=bias_spk_idx)

        t_transformer_out = self.features_reduce_t(torch.cat([t_t_out, a_t_out, v_t_out], dim=-1))
        a_transformer_out = self.features_reduce_a(torch.cat([t_a_out, a_a_out, v_a_out], dim=-1))
        v_transformer_out = self.features_reduce_v(torch.cat([t_v_out, a_v_out, v_v_out], dim=-1))

        all_transformer_out = self.last_gate(
            t_transformer_out,
            a_transformer_out,
            v_transformer_out,
            spk_idx=spk_idx,
            valid_mask=valid_mask,
            bias_spk_idx=bias_spk_idx,
        )

        t_final_out = self.t_output_layer(t_transformer_out)
        a_final_out = self.a_output_layer(a_transformer_out)
        v_final_out = self.v_output_layer(v_transformer_out)
        all_final_out = self.all_output_layer(all_transformer_out)

        t_log_prob = F.log_softmax(t_final_out, 2)
        a_log_prob = F.log_softmax(a_final_out, 2)
        v_log_prob = F.log_softmax(v_final_out, 2)
        all_log_prob = F.log_softmax(all_final_out, 2)
        all_prob = F.softmax(all_final_out, 2)

        kl_t_log_prob = F.log_softmax(t_final_out / self.temp, 2)
        kl_a_log_prob = F.log_softmax(a_final_out / self.temp, 2)
        kl_v_log_prob = F.log_softmax(v_final_out / self.temp, 2)
        kl_all_prob = F.softmax(all_final_out / self.temp, 2)

        t_alpha = compute_dirichlet_alpha(t_final_out, self.evidence_temp, centered=self.center_evidence)
        a_alpha = compute_dirichlet_alpha(a_final_out, self.evidence_temp, centered=self.center_evidence)
        v_alpha = compute_dirichlet_alpha(v_final_out, self.evidence_temp, centered=self.center_evidence)

        uncertainty_scale = self.n_classes * (1.0 + math.log(2.0))
        t_u = torch.clamp(uncertainty_scale / torch.sum(t_alpha, dim=-1, keepdim=True), max=1.0)
        a_u = torch.clamp(uncertainty_scale / torch.sum(a_alpha, dim=-1, keepdim=True), max=1.0)
        v_u = torch.clamp(uncertainty_scale / torch.sum(v_alpha, dim=-1, keepdim=True), max=1.0)

        return (
            t_log_prob, a_log_prob, v_log_prob, all_log_prob, all_prob,
            kl_t_log_prob, kl_a_log_prob, kl_v_log_prob, kl_all_prob,
            t_u, a_u, v_u, t_alpha, a_alpha, v_alpha,
            total_balance, total_vib, total_mi,
        )


class DialogueActTransformer(nn.Module):
    """Plain Transformer encoder for dialogue acts (bias), sentence roles / NER (context routes),
    skip-connection removals, and attention-head removals (Tables 4, 14, and 20)."""

    def __init__(self, d_text, d_model, heads, n_classes, n_speakers, dropout, bias_modes,
                 residual_routes=False, ffn_width=None, pathway_kind=None, n_layers=None):
        super().__init__()
        if pathway_kind is None:
            pathway_kind = 'residual' if residual_routes else 'bias'
        if pathway_kind not in ('bias', 'residual', 'skip', 'head'):
            raise ValueError(f'Unknown pathway_kind: {pathway_kind!r}')
        self.pathway_kind = pathway_kind
        self.layer_modes = tuple(bias_modes)
        self._layer_override = None
        num_layers = (n_layers or heads) if pathway_kind == 'head' else len(self.layer_modes)
        self.n_layers = num_layers

        self.in_proj = nn.Linear(d_text, d_model)
        self.speakers = nn.Embedding(n_speakers + 1, d_model, padding_idx=n_speakers) if pathway_kind == 'bias' else None
        self.route_weights = nn.Parameter(torch.ones(num_layers)) if pathway_kind == 'residual' else None
        self.positions = PositionalEncoding(d_model)

        if pathway_kind == 'head':
            if len(self.layer_modes) != heads:
                raise ValueError(f'Attention-head removal requires {heads} mode flags, got {len(self.layer_modes)}')
            n_active_heads = sum(1 for m in self.layer_modes if m == 'phi')
            self.stages = nn.ModuleList([
                CrossModalAttention(heads, d_model, stage1_bias=False, active_heads=n_active_heads)
                for _ in range(num_layers)
            ])
        else:
            self.stages = nn.ModuleList([
                CrossModalAttention(
                    heads, d_model, stage1_bias=(pathway_kind == 'bias'),
                    stage1_summary=self.layer_modes[i] if pathway_kind == 'bias' else 'phi',
                )
                for i in range(num_layers)
            ])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.ffns = nn.ModuleList([
            PositionwiseFeedForward(d_model, ffn_width or d_model, dropout) for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, n_classes)

    def iter_moe_layers(self):
        return iter(())

    def set_ablation_override(self, layer_biases=None, **kwargs):
        self._layer_override = tuple(layer_biases) if layer_biases is not None else None
        if self.pathway_kind == 'bias':
            for layer, mode in zip(self.stages, layer_biases or (None,) * len(self.stages)):
                layer.set_stage1_override(mode)
        elif self.pathway_kind == 'head':
            head_mask = [1.0 if m == 'phi' else 0.0 for m in layer_biases] if layer_biases is not None else None
            for layer in self.stages:
                layer.set_head_override(head_mask)

    def clear_ablation_override(self):
        self.set_ablation_override()

    def forward(self, textf, visuf, acouf, u_mask, qmask, dia_len, bias_spk_idx=None, raw_sentences=None):
        padding = u_mask.eq(0)
        speaker_ids = None
        speaker_embeddings = 0
        if self.speakers is not None:
            speaker_ids = qmask.argmax(dim=-1).masked_fill(padding, self.speakers.padding_idx)
            speaker_embeddings = self.speakers(speaker_ids)
        x = self.positions(self.in_proj(textf.transpose(0, 1)), speaker_embeddings)
        modes = self.layer_modes if self._layer_override is None else self._layer_override
        if self.route_weights is not None:
            valid = (~padding).unsqueeze(-1)
            preceding_count = (valid.cumsum(dim=1) - valid.long()).clamp_min(1)
        for i, (layer, norm, ffn) in enumerate(zip(self.stages, self.norms, self.ffns)):
            if self.route_weights is not None and modes[i] == 'phi':
                states = x.masked_fill(~valid, 0)
                preceding_mean = (states.cumsum(dim=1) - states) / preceding_count
                x = x + self.route_weights[i] * preceding_mean
            q = norm(x)
            attn_out = self.dropout(
                layer(q, q, q, mask=padding.unsqueeze(1), spk_idx=speaker_ids, bias_spk_idx=bias_spk_idx)
            )
            if self.pathway_kind == 'skip' and modes[i] == 'zero':
                x = attn_out
            else:
                x = x + attn_out
            x = ffn(x)
        logits = self.classifier(x)
        zero = logits.new_zeros(())
        return logits, F.log_softmax(logits, dim=-1), logits.softmax(dim=-1), zero, zero, zero


class SingleStreamMoE(nn.Module):
    """Single-stream Transformer / BiGRU / sparse top-2 MoE and matched dense head (Section 3.1 & Appendix C.3)."""

    def __init__(
        self,
        backbone,
        d_text,
        d_visual,
        d_audio,
        n_heads,
        n_classes,
        hidden_dim=256,
        n_speakers=2,
        dropout=0.5,
        num_experts=8,
        placement='gate',
        expert_cond='dynamic',
        bias_mode='both',
        zero_diag=False,
        fixed_bias=False,
        permute_speakers=False,
        norm_policy='default',
        sg_balance=False,
        causal_mask=False,
        freeze_attn=False,
        router_summary=None,
        expert_summary=None,
        top_k=0,
        context_free_experts=False,
        separate_stage2=False,
        variant='tamed',
        dense_single_width=None,
        text_encoder=None,
        expert_width=None,
        placebo_scale=1.0,
        pathway_dropout=0.0,
    ):
        super().__init__()
        self.backbone = backbone
        self.n_classes = n_classes
        self.n_speakers = n_speakers
        self.hidden_dim = hidden_dim
        self.context_free_experts = context_free_experts
        self.variant = variant
        self.text_encoder = text_encoder

        self.speaker_embeddings = nn.Embedding(n_speakers + 1, hidden_dim, padding_idx=n_speakers)
        if backbone == 'single_text':
            self.in_proj = nn.Linear(d_text, hidden_dim)
        else:
            width, remainder = divmod(hidden_dim, 3)
            self.in_proj = nn.ModuleList([
                nn.Linear(raw_dim, width + int(i < remainder))
                for i, raw_dim in enumerate((d_text, d_audio, d_visual))
            ])
        self.pos_emb = PositionalEncoding(hidden_dim)

        if backbone in ('bigru', 'bigru_skip'):
            self.stage1_gru = nn.GRU(
                hidden_dim, hidden_dim // 2, num_layers=2,
                batch_first=True, bidirectional=True, dropout=dropout,
            )
            self.stage1_attn = None
        else:
            self.stage1_gru = None
            self.stage1_attn = CrossModalAttention(
                n_heads, hidden_dim, dropout=dropout, causal_mask=causal_mask
            )
        self.stage1_drop = nn.Dropout(dropout)

        expert_width = hidden_dim if expert_width is None else expert_width
        if dense_single_width is None and variant == 'dense_single':
            # Match parameter budget of N ungrouped experts + router (Appendix B.1).
            expert_params = num_experts * ((2 * hidden_dim + 1) * expert_width + 3 * hidden_dim)
            router_params = hidden_dim * num_experts + num_experts
            dense_single_width = matched_dense_width(expert_params + router_params, hidden_dim)

        self.moe_layer = RelationalMoELayer(
            hidden_dim,
            expert_width,
            num_experts,
            dropout=dropout,
            placement=placement,
            expert_cond=expert_cond,
            bias_mode=bias_mode,
            zero_diag=zero_diag,
            fixed_bias=fixed_bias,
            permute_speakers=permute_speakers,
            norm_policy=norm_policy,
            sg_balance=sg_balance,
            causal_mask=causal_mask,
            use_bottleneck=False,
            ungrouped=True,
            top_k=top_k,
            router_summary=router_summary,
            expert_summary=expert_summary,
            variant='dense_single' if variant == 'dense_single' else 'tamed',
            dense_single_width=dense_single_width or 1167,
            separate_stage2=separate_stage2,
            placebo_scale=placebo_scale,
            pathway_dropout=pathway_dropout,
        )
        self.classifier = nn.Linear(hidden_dim, n_classes)

        if freeze_attn:
            self.freeze_attention_stages()

    def freeze_attention_stages(self):
        for mod in (self.in_proj, self.speaker_embeddings):
            for p in mod.parameters():
                p.requires_grad = False
        if self.stage1_attn is not None:
            for p in self.stage1_attn.parameters():
                p.requires_grad = False
        if self.stage1_gru is not None:
            for p in self.stage1_gru.parameters():
                p.requires_grad = False
        for name in ('router_q', 'router_k', 'router_v', 'expert_q', 'expert_k', 'expert_v'):
            sub = getattr(self.moe_layer, name, None)
            if sub is not None:
                for p in sub.parameters():
                    p.requires_grad = False
        for pname in ('raw_w_dist', 'raw_w_spk', 'expert_raw_w_dist', 'expert_raw_w_spk'):
            param = getattr(self.moe_layer, pname, None)
            if isinstance(param, nn.Parameter):
                param.requires_grad = False
        self.attention_frozen = True
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if getattr(self, 'attention_frozen', False):
            self.stage1_drop.eval()
            if self.stage1_gru is not None:
                self.stage1_gru.eval()
        return self

    def set_ablation_override(
        self,
        stage1_summary=None,
        stage1_text_summary=None,
        stage1_av_summary=None,
        fusion_summary=None,
        branch_gate_summary=None,
        **kwargs,
    ):
        self.moe_layer.set_ablation_override(**kwargs)

    def clear_ablation_override(self):
        self.moe_layer.clear_ablation_override()

    def iter_moe_layers(self):
        yield self.moe_layer

    def forward(self, textf, visuf, acouf, u_mask, qmask, dia_len, bias_spk_idx=None, raw_sentences=None):
        if self.text_encoder is not None and raw_sentences is not None:
            textf = self.text_encoder(raw_sentences, dia_len, device=u_mask.device)

        textf = textf.transpose(0, 1)
        visuf = visuf.transpose(0, 1)
        acouf = acouf.transpose(0, 1)

        spk_idx = torch.argmax(qmask, -1)
        for i, length in enumerate(dia_len):
            spk_idx[i, length:] = self.n_speakers
        spk_emb = self.speaker_embeddings(spk_idx)

        if self.backbone == 'single_text':
            projected = self.in_proj(textf)
        else:
            projected = torch.cat([layer(features) for layer, features in zip(self.in_proj, (textf, acouf, visuf))], dim=-1)
        u = self.pos_emb(projected, spk_emb)
        if self.stage1_gru is not None:
            packed = nn.utils.rnn.pack_padded_sequence(u, dia_len, batch_first=True, enforce_sorted=False)
            encoded, _ = self.stage1_gru(packed)
            h1, _ = nn.utils.rnn.pad_packed_sequence(encoded, batch_first=True, total_length=u.size(1))
            x = (u + self.stage1_drop(h1)) if self.backbone == 'bigru_skip' else self.stage1_drop(h1)
        else:
            pad_mask = u_mask.eq(0).unsqueeze(1)
            x = u + self.stage1_drop(self.stage1_attn(u, u, u, mask=pad_mask))

        valid_mask = ~u_mask.eq(0)
        expert_x = u if self.context_free_experts else None
        z, bal, vib, mi = self.moe_layer(x, spk_idx, valid_mask, bias_spk_idx=bias_spk_idx, expert_x=expert_x)
        logits = self.classifier(z)
        log_prob = F.log_softmax(logits, dim=-1)
        prob = F.softmax(logits, dim=-1)
        return logits, log_prob, prob, bal, vib, mi
