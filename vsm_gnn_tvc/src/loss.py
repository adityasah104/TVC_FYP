import torch
import torch.nn as nn
import torch.nn.functional as F


def focal_loss(logits, targets, gamma=2.0, alpha=None):
    """
    Focal Loss for imbalanced mode classification.
    Downweights easy examples (well-classified hard mode)
    and focuses on hard examples (soft mode near boundary).
    """
    ce_loss = F.cross_entropy(logits, targets, weight=alpha, reduction='none')
    pt = torch.exp(-ce_loss)
    focal = (1 - pt) ** gamma * ce_loss
    return focal.mean()


def power_flow_residual_loss(vm_pred, va_pred, shunt_pred_soft,
                              shunt_indices, data):
    """
    Physics-informed power flow residual loss.
    Inputs are clamped before trig operations to prevent NaN explosion
    during early training when voltage predictions are far from valid range.
    """
    edge_index = data.edge_index
    edge_attr = data.edge_attr

    src = edge_index[0]
    dst = edge_index[1]

    # Edge parameters: [g, b, b_sh, tap, shift, S_ij, log|S|, sign_S]
    g_ij = edge_attr[:, 0]
    b_ij = edge_attr[:, 1]

    # Clamp to physically plausible range before trig ops
    # Vm: [0.5, 1.5] pu (generous, catches random init)
    # Va: [-pi, pi] rad
    vm_safe = vm_pred.clamp(0.5, 1.5)
    va_safe = va_pred.clamp(-3.14159, 3.14159)

    vm_i = vm_safe[src]
    vm_j = vm_safe[dst]
    va_diff = (va_safe[src] - va_safe[dst]).clamp(-3.14159, 3.14159)

    cos_diff = torch.cos(va_diff)
    sin_diff = torch.sin(va_diff)

    p_flow = vm_i * vm_j * (g_ij * cos_diff + b_ij * sin_diff)
    q_flow = vm_i * vm_j * (g_ij * sin_diff - b_ij * cos_diff)

    # Replace any remaining NaN/Inf with 0
    p_flow = torch.nan_to_num(p_flow, nan=0.0, posinf=0.0, neginf=0.0)
    q_flow = torch.nan_to_num(q_flow, nan=0.0, posinf=0.0, neginf=0.0)

    n_bus = vm_pred.size(0)
    p_inj = torch.zeros(n_bus, device=vm_pred.device)
    q_inj = torch.zeros(n_bus, device=vm_pred.device)
    p_inj.scatter_add_(0, dst, p_flow)
    q_inj.scatter_add_(0, dst, q_flow)

    # Add shunt reactive injection
    if shunt_pred_soft is not None and len(shunt_indices) > 0:
        SHUNT_STEP_SIZE = 0.05
        q_shunt = shunt_pred_soft.clamp(0, 10) * SHUNT_STEP_SIZE
        q_inj.scatter_add_(0, shunt_indices, q_shunt)

    # Load demand: node features [2]=Pd, [3]=Qd
    pd = data.x[:, 2]
    qd = data.x[:, 3]

    # Exclude slack bus (index 0) — it absorbs imbalance
    delta_p = (p_inj - pd)[1:]
    delta_q = (q_inj - qd)[1:]

    residual = (delta_p ** 2 + delta_q ** 2).mean()

    # Final guard
    residual = torch.nan_to_num(residual, nan=0.0, posinf=1.0, neginf=1.0)
            

    return residual


class JointTVCLoss(nn.Module):
    """
    Joint loss combining all three heads with physics coupling.

    L_total = L_A + alpha * (L_B_vm + L_B_va)
              + beta * L_C + gamma * L_PF_joint

    gamma uses a linear warm-up over gamma_warmup_epochs epochs so the
    untrained voltage head does not produce NaN PF residuals that corrupt
    the entire loss from epoch 1.
    """

    def __init__(self, alpha=1.0, beta=0.5, gamma=0.1,
                 gamma_warmup_epochs=20):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma_max = gamma
        self.gamma_warmup_epochs = gamma_warmup_epochs
        self.current_epoch = 0
        self._effective_gamma = 0.0

    def set_epoch(self, epoch):
        """Call at the start of each epoch from the training loop."""
        self.current_epoch = epoch
        if epoch <= self.gamma_warmup_epochs:
            self._effective_gamma = self.gamma_max * (
                epoch / self.gamma_warmup_epochs)
        else:
            self._effective_gamma = self.gamma_max

    def forward(self, outputs, data):
        device = data.x.device
        losses = {}

        # ---- Head A: mode classification ----
        mode_logits = outputs['mode_logits']
        y_mode = data.y_mode
        if y_mode.dim() == 0:
            y_mode = y_mode.unsqueeze(0)

        n_hard = (y_mode == 0).sum().float() + 1e-6
        n_soft = (y_mode == 1).sum().float() + 1e-6
        total = n_hard + n_soft
        weights = torch.tensor([total / (2 * n_hard),
                                 total / (2 * n_soft)],
                                device=device)
        losses['L_A'] = focal_loss(mode_logits, y_mode,
                                    gamma=2.0, alpha=weights)

        # ---- Head B: voltage warm-start ----
        vm_pred = outputs['vm_pred']
        va_pred = outputs['va_pred']
        y_vm = data.y_vm
        y_va = data.y_va
        losses['L_B_vm'] = F.mse_loss(vm_pred, y_vm)
        losses['L_B_va'] = F.mse_loss(va_pred, y_va)

        if torch.isnan(losses['L_B_vm']):
            losses['L_B_vm'] = torch.tensor(0.0, device=device,
                                             requires_grad=True)
        if torch.isnan(losses['L_B_va']):
            losses['L_B_va'] = torch.tensor(0.0, device=device,
                                             requires_grad=True)

        # ---- Head C: shunt classification ----
        shunt_logits = outputs['shunt_logits']
        shunt_indices = outputs['shunt_indices']

        if len(shunt_indices) > 0 and data.y_shunt is not None:
            y_shunt = data.y_shunt
            if isinstance(y_shunt, torch.Tensor) and len(y_shunt) > 0:
                n_s = min(shunt_logits.size(0), y_shunt.size(0))
                max_steps = shunt_logits.size(1) - 1
                y_shunt_clipped = y_shunt[:n_s].clamp(0, max_steps)
                losses['L_C'] = F.cross_entropy(
                    shunt_logits[:n_s], y_shunt_clipped)
            else:
                losses['L_C'] = torch.tensor(0.0, device=device)
        else:
            losses['L_C'] = torch.tensor(0.0, device=device)

        # ---- Joint PF residual loss (with gamma warm-up) ----
        shunt_soft = outputs['shunt_pred_soft']
        if self._effective_gamma > 0.0:
            losses['L_PF'] = power_flow_residual_loss(
                vm_pred, va_pred,
                shunt_soft if (shunt_soft is not None and
                               len(shunt_indices) > 0) else None,
                shunt_indices, data
            )
        else:
            losses['L_PF'] = torch.tensor(0.0, device=device)

        # ---- Weighted total ----
        total_loss = (
            losses['L_A']
            + self.alpha * (losses['L_B_vm'] + losses['L_B_va'])
            + self.beta  * losses['L_C']
            + self._effective_gamma * losses['L_PF']
        )

        # Final safety: if still NaN fall back to L_A only
        if torch.isnan(total_loss):
            total_loss = losses['L_A']

        losses['total'] = total_loss
        return total_loss, losses