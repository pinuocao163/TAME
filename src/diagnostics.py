import time
import numpy as np
import torch

from .metrics import branch_stability_bound


def _non_bias_param_shapes(model):
    """Record parameter shapes except for the scalar relational bias scales."""
    scalar_bias_suffixes = ('raw_w_spk', 'raw_w_dist', 'expert_raw_w_spk', 'expert_raw_w_dist')
    return {
        name: param.shape for name, param in model.named_parameters()
        if not (name.rsplit('.', 1)[-1] in scalar_bias_suffixes and param.numel() == 1)
    }


def inspect_structural_check(model_intact, retrained_models=None, removal_kind='bias'):
    """Executable pre-training computational-graph structural check (Section 4.4 & Table 10a).

    Checks two architecture-level conditions strictly before training or inspecting any scores:
      1. keeps_param_count: every retrained single-pathway removal model preserves the intact
         non-scalar-bias parameter count (catches e.g. dynamic whole-summary removal, where GATE
         drops the 0.30M conditioner.gate parameters relative to dynamic JOINT).
      2. shared_upstream_source: router and experts in every RelationalMoELayer share the same
         upstream Stage-2 summary attention module (not separate_stage2 / expert_q is None).
         For K >= 4 models, router and experts continue to share the Stage-2 summary tensor h,
         while added pathways are parameter-preserving bias removals on existing attention/gate layers.
    """
    intact_total = int(sum(p.numel() for p in model_intact.parameters()))
    intact_shapes = _non_bias_param_shapes(model_intact)
    intact_non_bias = sum(shape.numel() for shape in intact_shapes.values())

    # 1. Parameter-count preservation across retrained removal variants
    param_deltas = {}
    keeps_param_count = True
    if retrained_models:
        for pname, mod in retrained_models.items():
            candidate_shapes = _non_bias_param_shapes(mod)
            cand_non_bias = sum(shape.numel() for shape in candidate_shapes.values())
            delta = cand_non_bias - intact_non_bias
            param_deltas[pname] = int(delta)
            if candidate_shapes != intact_shapes:
                keeps_param_count = False
    elif removal_kind == 'whole':
        # Infer from intact model alone: dynamic/non-additive expert conditioners are dropped in GATE.
        for layer in model_intact.iter_moe_layers():
            if layer.conditioner is not None and layer.expert_cond != 'additive':
                cond_params = sum(p.numel() for p in layer.conditioner.parameters())
                if cond_params > 0:
                    keeps_param_count = False
                    param_deltas['experts'] = param_deltas.get('experts', 0) - int(cond_params)

    # 2. Upstream Stage-2 summary sharing between router and experts
    moe_layers = list(model_intact.iter_moe_layers())
    separate_layers = [
        idx for idx, layer in enumerate(moe_layers)
        if len(layer.summary_sources()) > 1
    ]
    shared_upstream_source = len(separate_layers) == 0

    reasons = []
    if not keeps_param_count:
        reasons.append('parameters')
    if not shared_upstream_source:
        reasons.append('source')
    structural_pass = len(reasons) == 0

    return {
        'removal_kind': removal_kind,
        'structural_pass': structural_pass,
        'structural_check': 'pass' if structural_pass else '+'.join(reasons),
        'keeps_param_count': keeps_param_count,
        'shared_upstream_source': shared_upstream_source,
        'intact_total_params': intact_total,
        'intact_non_bias_params': intact_non_bias,
        'retrained_param_deltas': param_deltas,
        'n_moe_layers': len(moe_layers),
        'separate_stage2_layer_indices': separate_layers,
    }


def profile_model(model, sample_inputs, n_warmup=5, n_passes=50, device='cpu'):
    model = model.to(device).eval()
    inputs = [x.to(device) if isinstance(x, torch.Tensor) else x for x in sample_inputs]
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    is_cuda = str(device).startswith('cuda') and torch.cuda.is_available()
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for _ in range(n_warmup):
            model(*inputs)
        if is_cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(n_passes):
            model(*inputs)
        if is_cuda:
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(n_passes, 1)

    peak_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if is_cuda else 0.0
    return {
        'total_params': int(total_params),
        'trainable_params': int(trainable_params),
        'latency_ms_per_dialogue': round(float(elapsed_ms), 3),
        'peak_allocated_gb': round(float(peak_gb), 5),
        'device': str(device),
    }


def perturbation_stability_check(model, sample_inputs, donor_delta_h, layer_idx=0):
    """Verify fixed-weight GATE stability bound ||z(h') - z(h)||_2 <= D_x tanh(varrho/4) (Appendix A.2)."""
    model.eval()
    layer = list(model.iter_moe_layers())[layer_idx]

    with torch.no_grad():
        clean_out = model(*sample_inputs)
        clean_prob = clean_out[4] if len(clean_out) > 6 else clean_out[2]
        clean_pred = clean_prob.argmax(dim=-1)
        h_phi = layer.last_h_phi
        x_state = layer.last_x

        if h_phi is None or x_state is None:
            return {'flip_rate': 0.0, 'median_drift_ratio': 0.0, 'max_drift_ratio': 0.0, 'valid_turns': 0}

        dh = donor_delta_h.to(h_phi.device)
        dh_norm = dh.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        h_norm = h_phi.norm(dim=-1, keepdim=True)
        scaled_dh = h_norm * (dh / dh_norm)

        umask = sample_inputs[3].bool()
        drift_ratios = []
        if (
            layer.placement == 'gate'
            and layer.router_out is not None
            and layer.top_k == 0
            and layer.norm_policy in ('default', 'neither_ln')
        ):
            w_g = layer.router_out.weight.detach().t().cpu().numpy()
            w_clean = layer._apply_topk(layer.router_out(layer.router_ln(x_state + h_phi)))
            w_pert = layer._apply_topk(layer.router_out(layer.router_ln(x_state + h_phi + scaled_dh)))
            v_stack = torch.stack([exp(x_state, shortcut=x_state) for exp in layer.experts], dim=2)
            if not layer.ungrouped and layer.vib_mu is not None:
                proj = layer.vib_mu.weight.detach().t()
                d_split = layer.num_specific
                v_contrib = torch.cat(
                    [v_stack[:, :, :d_split, :], torch.matmul(v_stack[:, :, d_split:, :], proj)],
                    dim=2,
                )
            else:
                v_contrib = v_stack
            z_clean = (w_clean.unsqueeze(-1) * v_contrib).sum(dim=2)
            z_pert = (w_pert.unsqueeze(-1) * v_contrib).sum(dim=2)
            drifts = (z_pert - z_clean).norm(dim=-1).cpu().numpy()
            dh_np = scaled_dh.cpu().numpy()
            v_np = v_contrib.cpu().numpy()
            for b in range(umask.size(0)):
                for i in range(umask.size(1)):
                    if umask[b, i]:
                        bound = branch_stability_bound(v_np[b, i], w_g, dh_np[b, i])
                        if bound > 1e-12:
                            drift_ratios.append(float(drifts[b, i] / bound))

        layer.set_ablation_override(perturb_h=scaled_dh)
        pert_out = model(*sample_inputs)
        pert_prob = pert_out[4] if len(pert_out) > 6 else pert_out[2]
        pert_pred = pert_prob.argmax(dim=-1)
        layer.clear_ablation_override()

        flips = (clean_pred != pert_pred) & umask
        flip_rate = float(flips.float().sum().item() / umask.float().sum().clamp_min(1.0).item())
        return {
            'flip_rate': flip_rate,
            'median_drift_ratio': float(np.median(drift_ratios)) if drift_ratios else None,
            'max_drift_ratio': float(np.max(drift_ratios)) if drift_ratios else None,
            'valid_turns': int(umask.sum().item()),
        }


perturbation_flip_rate = perturbation_stability_check
