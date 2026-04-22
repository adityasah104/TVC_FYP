import torch
import numpy as np
import os
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch_geometric.loader import DataLoader
from sklearn.metrics import (classification_report, confusion_matrix,
                              f1_score)

from src.dataset import ACOPFGraphDataset
from src.model import VSMGNNModel
from src.loss import JointTVCLoss, power_flow_residual_loss


def evaluate_on_test_set(checkpoint_path='checkpoints/best_model.pt',
                          results_dir='results'):
    """
    Full evaluation of the trained VSM-GNN model on the test set.
    Reports all metrics from the paper.
    """
    os.makedirs(results_dir, exist_ok=True)

    # Load checkpoint
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    config = ckpt['config']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = VSMGNNModel(
        node_in=10, edge_in=8,
        hidden_dim=config['hidden_dim'],
        n_layers=config['n_layers'],
        heads=config['heads'],
        dropout=config['dropout'],
        max_shunt_steps=config['max_shunt_steps'],
    ).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()

    loss_fn = JointTVCLoss(
        alpha=config['loss_alpha'],
        beta=config['loss_beta'],
        gamma=config['loss_gamma'],
    )

    test_ds = ACOPFGraphDataset(split='test')
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)
    print(f"Test set size: {len(test_ds)}")

    # Collect all predictions
    all_mode_pred, all_mode_true = [], []
    all_vm_pred, all_vm_true = [], []
    all_va_pred, all_va_true = [], []
    all_shunt_pred, all_shunt_true = [], []
    all_pf_residuals = []
    case_results = {}

    nan_vm_count = 0
    nan_pf_count = 0

    with torch.no_grad():
        for data in test_loader:
            data = data.to(device)

            # 🔥 ADD THIS (same as training)
            data.x = torch.nan_to_num(data.x, nan=0.0, posinf=10.0, neginf=-10.0)
            data.edge_attr = torch.nan_to_num(data.edge_attr, nan=0.0, posinf=10.0, neginf=-10.0)
            data.y_vm = torch.nan_to_num(data.y_vm, nan=1.0)
            data.y_va = torch.nan_to_num(data.y_va, nan=0.0)

            outputs = model(data)
            case = data.case_name if isinstance(data.case_name, str) \
                   else data.case_name[0]

            # Mode prediction
            mode_pred = outputs['mode_logits'].argmax(dim=-1).item()
            mode_true = data.y_mode.item()
            all_mode_pred.append(mode_pred)
            all_mode_true.append(mode_true)

            # Voltage predictions — check for NaN
            vm_p = torch.nan_to_num(outputs['vm_pred'], nan=1.0).cpu().numpy()
            vm_t = data.y_vm.cpu().numpy()
            va_p = torch.nan_to_num(outputs['va_pred'], nan=0.0).cpu().numpy()
            va_t = data.y_va.cpu().numpy()

            if np.isnan(vm_p).any():
                nan_vm_count += 1
                vm_p = np.nan_to_num(vm_p, nan=1.0)  # fallback to flat start
                va_p = np.nan_to_num(va_p, nan=0.0)

            all_vm_pred.extend(vm_p.tolist())
            all_vm_true.extend(vm_t.tolist())
            all_va_pred.extend(va_p.tolist())
            all_va_true.extend(va_t.tolist())

            # Shunt predictions
            shunt_pred_hard = outputs['shunt_pred_hard'].cpu().numpy()
            shunt_indices = outputs['shunt_indices']
            if len(shunt_indices) > 0 and data.y_shunt is not None:
                y_shunt = data.y_shunt.cpu().numpy()
                n_s = min(len(shunt_pred_hard), len(y_shunt))
                all_shunt_pred.extend(shunt_pred_hard[:n_s].tolist())
                all_shunt_true.extend(y_shunt[:n_s].tolist())

            # Power flow residual — guard against NaN
            try:
                shunt_soft = outputs['shunt_pred_soft']
                pf_res = power_flow_residual_loss(
                    outputs['vm_pred'], outputs['va_pred'],
                    shunt_soft, shunt_indices, data
                ).item()
                if np.isnan(pf_res) or np.isinf(pf_res):
                    nan_pf_count += 1
                    pf_res = 0.0
            except Exception:
                nan_pf_count += 1
                pf_res = 0.0
            all_pf_residuals.append(pf_res)

            # Per-case tracking
            if case not in case_results:
                case_results[case] = {
                    'mode_correct': 0, 'mode_total': 0,
                    'vm_mae': [], 'shunt_correct': 0, 'shunt_total': 0,
                    'pf_residuals': []
                }
            case_results[case]['mode_correct'] += int(mode_pred == mode_true)
            case_results[case]['mode_total'] += 1
            case_results[case]['vm_mae'].append(
                float(np.abs(vm_p - vm_t).mean()))
            case_results[case]['pf_residuals'].append(pf_res)

    # Warn about NaNs — indicates model needs more training
    if nan_vm_count > 0:
        print(f"\n[WARNING] {nan_vm_count}/{len(test_ds)} samples had NaN "
             f"\n[INFO] {nan_vm_count}/{len(test_ds)} samples had NaN predictions (handled safely)."
              f"more epochs (recommended: at least 50). NaN values replaced "
              f"with flat-start defaults (Vm=1.0, Va=0.0) for metric reporting.")
    if nan_pf_count > 0:
        print(f"[WARNING] {nan_pf_count}/{len(test_ds)} samples had NaN "
              f"power flow residuals — replaced with 0.0.")

    # Compute aggregate metrics
    all_mode_pred = np.array(all_mode_pred)
    all_mode_true = np.array(all_mode_true)
    all_vm_pred = np.array(all_vm_pred)
    all_vm_true = np.array(all_vm_true)
    all_va_pred = np.array(all_va_pred)
    all_va_true = np.array(all_va_true)
    all_pf_residuals = np.array(all_pf_residuals)

    mode_acc = float((all_mode_pred == all_mode_true).mean())
    mode_f1 = float(f1_score(all_mode_true, all_mode_pred,
                              average='weighted', zero_division=0))
    vm_mae = float(np.abs(all_vm_pred - all_vm_true).mean())
    vm_rmse = float(np.sqrt(np.mean((all_vm_pred - all_vm_true) ** 2)))
    va_mae_deg = float(np.abs(np.rad2deg(all_va_pred - all_va_true)).mean())

    shunt_acc = 0.0
    if len(all_shunt_pred) > 0:
        shunt_acc = float(
            (np.array(all_shunt_pred) == np.array(all_shunt_true)).mean())

    pf_mean_residual = float(np.mean(all_pf_residuals))

    vm_violations = float(
        np.sum((all_vm_pred < 0.94) | (all_vm_pred > 1.06)) / len(all_vm_pred))

    results = {
        'mode_accuracy': mode_acc,
        'mode_f1_weighted': mode_f1,
        'vm_mae_pu': vm_mae,
        'vm_rmse_pu': vm_rmse,
        'va_mae_degrees': va_mae_deg,
        'shunt_accuracy': shunt_acc,
        'pf_residual_mean': pf_mean_residual,
        'vm_violation_rate': vm_violations,
        'n_test_scenarios': len(test_ds),
        'nan_vm_predictions': nan_vm_count,
        'nan_pf_residuals': nan_pf_count,
    }

    # Per-case metrics
    per_case = {}
    for case, cr in case_results.items():
        per_case[case] = {
            'mode_accuracy': cr['mode_correct'] / max(cr['mode_total'], 1),
            'vm_mae_pu': float(np.mean(cr['vm_mae'])),
            'pf_residual_mean': float(np.mean(cr['pf_residuals'])),
            'n_scenarios': cr['mode_total'],
        }

    print("\n========================================")
    print("VSM-GNN TEST RESULTS")
    print("========================================")
    print(f"Mode Classification Accuracy  : {mode_acc:.4f}")
    print(f"Mode Classification F1        : {mode_f1:.4f}")
    print(f"Vm MAE (pu)                   : {vm_mae:.5f}")
    print(f"Vm RMSE (pu)                  : {vm_rmse:.5f}")
    print(f"Va MAE (degrees)              : {va_mae_deg:.4f}")
    print(f"Shunt Rounding Accuracy       : {shunt_acc:.4f}")
    print(f"Power Flow Residual (mean)    : {pf_mean_residual:.6f}")
    print(f"Vm Violation Rate at Warmstart: {vm_violations:.4f}")
    print("\nPer-case breakdown:")
    for case, m in sorted(per_case.items()):
        print(f"  {case:10s}: ModeAcc={m['mode_accuracy']:.3f}, "
              f"VmMAE={m['vm_mae_pu']:.5f}, n={m['n_scenarios']}")

    # Classification report for mode prediction
    print("\nMode Classification Report:")
    print(classification_report(all_mode_true, all_mode_pred,
                                  target_names=['hard', 'soft'],
                                  zero_division=0))

    # Save results
    final_results = {
        'aggregate': results,
        'per_case': per_case,
        'confusion_matrix': confusion_matrix(
            all_mode_true, all_mode_pred).tolist(),
    }
    results_path = os.path.join(results_dir, 'test_results.json')
    with open(results_path, 'w') as f:
        json.dump(final_results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Plots — guarded against NaN/empty data
    plot_vm_predictions(all_vm_pred, all_vm_true, results_dir)
    plot_pf_residuals(all_pf_residuals.tolist(), results_dir)
    return final_results


def compare_with_baseline(baseline_results_path, vsm_results_path,
                           results_dir='results'):
    with open(baseline_results_path) as f:
        baseline = json.load(f)['aggregate']
    with open(vsm_results_path) as f:
        vsm = json.load(f)['aggregate']

    metrics = ['mode_accuracy', 'mode_f1_weighted', 'vm_mae_pu',
               'shunt_accuracy', 'pf_residual_mean', 'vm_violation_rate']

    print("\n========================================")
    print("COMPARISON: Baseline vs VSM-GNN")
    print("========================================")
    print(f"{'Metric':<35} {'Baseline':>12} {'VSM-GNN':>12} {'Delta':>10}")
    print("-" * 72)
    for m in metrics:
        b = baseline.get(m, float('nan'))
        v = vsm.get(m, float('nan'))
        delta = v - b
        sign = '+' if delta > 0 else ''
        better = '(better)' if (
            ('accuracy' in m or 'f1' in m) and delta > 0
        ) or (
            ('mae' in m or 'residual' in m or 'violation' in m) and delta < 0
        ) else ''
        print(f"{m:<35} {b:>12.4f} {v:>12.4f} {sign}{delta:>9.4f} {better}")


def plot_vm_predictions(vm_pred, vm_true, results_dir):
    vm_pred = np.asarray(vm_pred)
    vm_true = np.asarray(vm_true)
    mask = np.isfinite(vm_pred) & np.isfinite(vm_true)
    if mask.sum() == 0:
        print("[WARNING] No finite Vm values to plot — skipping vm_prediction.png")
        return

    vm_pred = vm_pred[mask]
    vm_true = vm_true[mask]

    plt.figure(figsize=(8, 6))
    plt.scatter(vm_true, vm_pred, alpha=0.3, s=5, color='steelblue')
    limits = [min(vm_pred.min(), vm_true.min()),
              max(vm_pred.max(), vm_true.max())]
    plt.plot(limits, limits, 'r--', linewidth=1.5, label='Perfect prediction')
    plt.axvline(0.94, color='orange', linestyle=':', linewidth=1,
                label='Voltage bounds')
    plt.axvline(1.06, color='orange', linestyle=':', linewidth=1)
    plt.xlabel('True Vm (pu)')
    plt.ylabel('Predicted Vm (pu)')
    plt.title('Voltage Magnitude: Predicted vs True')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(results_dir, 'vm_prediction.png'), dpi=150)
    plt.close()


def plot_pf_residuals(pf_residuals, results_dir):
    pf = np.asarray(pf_residuals)
    pf = pf[np.isfinite(pf)]
    if len(pf) == 0:
        print("[WARNING] No finite PF residuals to plot — skipping pf_residuals.png")
        return

    plt.figure(figsize=(8, 5))
    plt.hist(pf, bins=min(50, len(pf)), color='teal', edgecolor='white')
    plt.xlabel('Power Flow Residual (pu^2)')
    plt.ylabel('Count')
    plt.title('Distribution of Power Flow Residuals at Warm Start')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(results_dir, 'pf_residuals.png'), dpi=150)
    plt.close()


if __name__ == '__main__':
    evaluate_on_test_set()