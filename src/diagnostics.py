import time
import numpy as np
import torch

from .metrics import branch_stability_bound, find_matched_older_key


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


def perturbation_flip_rate(model, sample_inputs, donor_delta_h, layer_idx=0):
    model.eval()
    layer = list(model.iter_moe_layers())[layer_idx]

    with torch.no_grad():
        clean_out = model(*sample_inputs)
        clean_prob = clean_out[4] if len(clean_out) > 6 else clean_out[2]
        clean_pred = clean_prob.argmax(dim=-1)
        h_phi = layer.last_h_phi
        x_state = layer.last_x

        if h_phi is None or x_state is None:
            return {'flip_rate': 0.0, 'median_drift_ratio': 0.0, 'valid_turns': 0}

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
            h_clean_s = layer.h_scale * h_phi
            h_pert_s = layer.h_scale * (h_phi + scaled_dh)
            w_clean = layer._apply_topk(layer.router_out(layer.router_ln(x_state + h_clean_s)))
            w_pert = layer._apply_topk(layer.router_out(layer.router_ln(x_state + h_pert_s)))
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
            dh_s_np = (layer.h_scale * scaled_dh).cpu().numpy()
            v_np = v_contrib.cpu().numpy()
            for b in range(umask.size(0)):
                for i in range(umask.size(1)):
                    if umask[b, i]:
                        bound = branch_stability_bound(v_np[b, i], w_g, dh_s_np[b, i])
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
            'valid_turns': int(umask.sum().item()),
        }


def build_prev_and_older_key_masks(attn_phi, speakers, lengths):
    bsz, seq_len, _ = attn_phi.shape
    prev_idx = torch.full((bsz, seq_len), -1, dtype=torch.long)
    older_idx = torch.full((bsz, seq_len), -1, dtype=torch.long)
    matched_count = 0
    transition_count = 0
    for b in range(bsz):
        n = int(lengths[b])
        spk = speakers[b][:n]
        for i in range(1, n):
            if spk[i] != spk[i - 1]:
                transition_count += 1
                prev_idx[b, i] = i - 1
                j = find_matched_older_key(attn_phi[b, i, :n].cpu().numpy(), spk, i)
                if j is not None:
                    older_idx[b, i] = j
                    matched_count += 1
    return prev_idx, older_idx, {'transitions': transition_count, 'matched_older': matched_count}
