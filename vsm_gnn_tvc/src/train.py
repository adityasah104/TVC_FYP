import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
import os
import json
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.dataset import ACOPFGraphDataset
from src.model import VSMGNNModel
from src.loss import JointTVCLoss

HYPERPARAMS = {
    'hidden_dim': 256,
    'n_layers': 6,
    'heads': 4,
    'dropout': 0.1,
    'max_shunt_steps': 5,
    'lr': 1e-3,
    'weight_decay': 1e-5,
    'batch_size': 16,
    'n_epochs': 200,
    'patience': 25,
    'loss_alpha': 1.0,
    'loss_beta': 0.5,
    'loss_gamma': 0.01,
    'gamma_warmup_epochs': 20,   # PF loss ramps in linearly over first 20 epochs
    'grad_clip': 1.0,
    'checkpoint_dir': 'checkpoints',
    'results_dir': 'results',
}


def train_one_epoch(model, loader, optimizer, loss_fn, device, grad_clip):
    model.train()
    total_loss = 0.0
    all_losses = {'L_A': 0, 'L_B_vm': 0, 'L_B_va': 0, 'L_C': 0, 'L_PF': 0}
    n_batches = 0
    nan_batches = 0

    for data in tqdm(loader, desc='Train', leave=False):
        data = data.to(device)

        # 🔥 CRITICAL FIX (add this)
        data.x = torch.nan_to_num(data.x, nan=0.0, posinf=10.0, neginf=-10.0)
        data.edge_attr = torch.nan_to_num(data.edge_attr, nan=0.0, posinf=10.0, neginf=-10.0)
        data.y_vm = torch.nan_to_num(data.y_vm, nan=1.0)
        data.y_va = torch.nan_to_num(data.y_va, nan=0.0)

        optimizer.zero_grad()

        outputs = model(data)
        loss, losses = loss_fn(outputs, data)

        # stabilize instead of skip
        if torch.isnan(loss) or torch.isinf(loss):
            nan_batches += 1
            loss = torch.nan_to_num(loss, nan=0.0, posinf=10.0, neginf=-10.0)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()

        for k in all_losses:
            if k in losses:
                v = losses[k].item()
                if not (np.isnan(v) or np.isinf(v)):
                    all_losses[k] += v

        n_batches += 1

    if nan_batches > 0:
        print(f"[!] Stabilized {nan_batches} NaN batches")

    avg = total_loss / max(n_batches, 1)
    for k in all_losses:
        all_losses[k] /= max(n_batches, 1)

    return avg, all_losses

def validate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    mode_correct = 0
    mode_total = 0
    vm_errors = []
    shunt_correct = 0
    shunt_total = 0

    with torch.no_grad():
        for data in tqdm(loader, desc='Val', leave=False):
            data = data.to(device)
            outputs = model(data)
            loss, _ = loss_fn(outputs, data)

            loss_val = loss.item()
            if not (np.isnan(loss_val) or np.isinf(loss_val)):
                total_loss += loss_val

            # Mode accuracy
            mode_pred = outputs['mode_logits'].argmax(dim=-1)
            y_mode = data.y_mode
            if y_mode.dim() == 0:
                y_mode = y_mode.unsqueeze(0)
            mode_correct += (mode_pred == y_mode).sum().item()
            mode_total += y_mode.size(0)

            # Vm MAE
            vm_err = (outputs['vm_pred'] - data.y_vm).abs().mean().item()
            if not np.isnan(vm_err):
                vm_errors.append(vm_err)

            # Shunt accuracy
            shunt_pred_hard = outputs['shunt_pred_hard']
            shunt_indices = outputs['shunt_indices']
            if len(shunt_indices) > 0 and data.y_shunt is not None:
                y_shunt = data.y_shunt
                n_s = min(len(shunt_pred_hard), len(y_shunt))
                max_s = outputs['shunt_logits'].size(1) - 1
                y_s = y_shunt[:n_s].clamp(0, max_s)
                shunt_correct += (shunt_pred_hard[:n_s] == y_s).sum().item()
                shunt_total += n_s

    n_batches = len(loader)
    metrics = {
        'val_loss': total_loss / max(n_batches, 1),
        'mode_accuracy': mode_correct / max(mode_total, 1),
        'vm_mae_pu': float(np.mean(vm_errors)) if vm_errors else float('nan'),
        'shunt_accuracy': shunt_correct / max(shunt_total, 1),
    }
    return metrics


def train(config=None):
    if config is None:
        config = HYPERPARAMS

    os.makedirs(config['checkpoint_dir'], exist_ok=True)
    os.makedirs(config['results_dir'], exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    train_ds = ACOPFGraphDataset(split='train')
    val_ds   = ACOPFGraphDataset(split='val')
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=config['batch_size'],
                              shuffle=True, num_workers=2)
    val_loader   = DataLoader(val_ds, batch_size=config['batch_size'],
                              shuffle=False, num_workers=2)

    model = VSMGNNModel(
        node_in=10,
        edge_in=8,
        hidden_dim=config['hidden_dim'],
        n_layers=config['n_layers'],
        heads=config['heads'],
        dropout=config['dropout'],
        max_shunt_steps=config['max_shunt_steps'],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    loss_fn = JointTVCLoss(
        alpha=config['loss_alpha'],
        beta=config['loss_beta'],
        gamma=config['loss_gamma'],
        gamma_warmup_epochs=config.get('gamma_warmup_epochs', 20),
    )
    optimizer = AdamW(model.parameters(),
                      lr=config['lr'],
                      weight_decay=config['weight_decay'])
    scheduler = CosineAnnealingLR(optimizer,
                                  T_max=config['n_epochs'],
                                  eta_min=1e-6)

    best_val_loss = float('inf')
    patience_counter = 0
    history = []
    last_epoch = 1
    
    print("Checking dataset...")

    for data in train_loader:
        if torch.isnan(data.x).any():
            print("NaN in node features")
            break
        if torch.isnan(data.edge_attr).any():
            print("NaN in edge features")
            break
        if torch.isnan(data.y_vm).any():
            print("NaN in y_vm")
            break
        if torch.isnan(data.y_va).any():
            print("NaN in y_va")
            break
    else:
        print("Dataset clean ✅")
        

    for epoch in range(1, config['n_epochs'] + 1):
        last_epoch = epoch

        # Update gamma warm-up schedule in loss function
        loss_fn.set_epoch(epoch)

        train_loss, train_sub = train_one_epoch(
            model, train_loader, optimizer, loss_fn, device,
            config['grad_clip']
        )
        val_metrics = validate(model, val_loader, loss_fn, device)
        scheduler.step()

        eff_gamma = loss_fn._effective_gamma
        log = {
            'epoch': epoch,
            'train_loss': train_loss,
            'train_L_A': train_sub.get('L_A', 0),
            'train_L_B_vm': train_sub.get('L_B_vm', 0),
            'train_L_B_va': train_sub.get('L_B_va', 0),
            'train_L_C': train_sub.get('L_C', 0),
            'train_L_PF': train_sub.get('L_PF', 0),
            **val_metrics,
            'lr': scheduler.get_last_lr()[0],
            'gamma': eff_gamma,
        }
        history.append(log)

        print(f"Epoch {epoch:3d} | "
              f"Train: {train_loss:.4f} | "
              f"Val: {val_metrics['val_loss']:.4f} | "
              f"ModeAcc: {val_metrics['mode_accuracy']:.3f} | "
              f"Vm_MAE: {val_metrics['vm_mae_pu']:.4f} pu | "
              f"ShuntAcc: {val_metrics['shunt_accuracy']:.3f} | "
              f"γ={eff_gamma:.4f}")

        # Save best model
        val_loss = val_metrics['val_loss']
        if not np.isnan(val_loss) and val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'val_loss': best_val_loss,
                'config': config,
            }, os.path.join(config['checkpoint_dir'], 'best_model.pt'))
            print(f"  --> Saved best model (val_loss={best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= config['patience']:
                print(f"Early stopping at epoch {epoch}")
                break

    # Always guarantee a checkpoint exists after training
    final_ckpt_path = os.path.join(config['checkpoint_dir'], 'best_model.pt')
    if not os.path.exists(final_ckpt_path):
        torch.save({
            'epoch': last_epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'val_loss': best_val_loss,
            'config': config,
        }, final_ckpt_path)
        print(f"  --> Saved final model to {final_ckpt_path}")

    history_path = os.path.join(config['results_dir'], 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)

    plot_training_curves(history, config['results_dir'])
    print("Training complete.")
    return model, history


def plot_training_curves(history, results_dir):
    epochs = [h['epoch'] for h in history]
    train_losses = [h['train_loss'] for h in history]
    val_losses = [h['val_loss'] for h in history]
    mode_accs = [h['mode_accuracy'] for h in history]
    vm_maes = [h['vm_mae_pu'] for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(epochs, train_losses, label='Train Loss')
    axes[0].plot(epochs, val_losses, label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, mode_accs, color='green')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Mode Classification Accuracy')
    axes[1].set_ylim([0, 1])
    axes[1].grid(True)

    axes[2].plot(epochs, vm_maes, color='orange')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('MAE (pu)')
    axes[2].set_title('Voltage Prediction MAE')
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'training_curves.png'), dpi=150)
    plt.close()
    print(f"Training curves saved to {results_dir}/training_curves.png")


if __name__ == '__main__':
    train()