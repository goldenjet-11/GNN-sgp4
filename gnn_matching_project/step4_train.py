"""
Step 4: Train the GNN matching model.
"""

import os
import time
import torch
import numpy as np
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from model import TargetMatchingGNN, compute_matching_loss_and_pred

# ── Config ───────────────────────────────────────────────────────────────────
DATA_DIR = 'data/graphs'
NUM_EPOCHS = 80
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
HIDDEN_DIM = 128
NUM_LAYERS = 2
DROPOUT = 0.2
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# ──────────────────────────────────────────────────────────────────────────────


def train_epoch(model, graphs, optimizer, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for graph in graphs:
        x = graph['x'].to(device)
        edge_index = graph['edge_index'].to(device)
        edge_attr = graph['edge_attr'].to(device)
        y = graph['y'].to(device)
        n_obs = graph['n_obs']
        n_targets = graph['n_targets']

        optimizer.zero_grad()

        edge_scores, _ = model(x, edge_index, edge_attr, n_obs)
        loss, pred = compute_matching_loss_and_pred(
            edge_scores, edge_index, y, n_obs, n_targets)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        correct = (pred == y).sum().item()
        total_loss += loss.item() * n_obs
        total_correct += correct
        total_samples += n_obs

    return total_loss / max(total_samples, 1), total_correct / max(total_samples, 1)


@torch.no_grad()
def evaluate(model, graphs, device):
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0.0
    total_samples = 0

    for graph in graphs:
        x = graph['x'].to(device)
        edge_index = graph['edge_index'].to(device)
        edge_attr = graph['edge_attr'].to(device)
        y = graph['y'].to(device)
        n_obs = graph['n_obs']
        n_targets = graph['n_targets']

        edge_scores, _ = model(x, edge_index, edge_attr, n_obs)
        loss, pred = compute_matching_loss_and_pred(
            edge_scores, edge_index, y, n_obs, n_targets)

        all_preds.extend(pred.cpu().numpy().tolist())
        all_labels.extend(y.cpu().numpy().tolist())
        total_loss += loss.item() * n_obs
        total_samples += n_obs

    from sklearn.metrics import precision_score, recall_score, f1_score
    all_preds_np = np.array(all_preds)
    all_labels_np = np.array(all_labels)

    return {
        'loss': total_loss / max(total_samples, 1),
        'accuracy': np.mean(all_preds_np == all_labels_np),
        'precision': precision_score(all_labels_np, all_preds_np,
                                     average='weighted', zero_division=0),
        'recall': recall_score(all_labels_np, all_preds_np,
                               average='weighted', zero_division=0),
        'f1': f1_score(all_labels_np, all_preds_np,
                       average='weighted', zero_division=0),
    }


def main():
    print(f'Device: {DEVICE}')

    # Load
    train_graphs = torch.load(os.path.join(DATA_DIR, 'train_graphs.pt'),
                              weights_only=False)
    val_graphs = torch.load(os.path.join(DATA_DIR, 'val_graphs.pt'),
                            weights_only=False)
    test_graphs = torch.load(os.path.join(DATA_DIR, 'test_graphs.pt'),
                             weights_only=False)

    print(f'Train: {len(train_graphs)}, Val: {len(val_graphs)}, '
          f'Test: {len(test_graphs)}')

    sample = train_graphs[0]
    print(f'Sample: {sample["n_obs"]} obs, {sample["n_targets"]} targets, '
          f'{sample["edge_index"].shape[1]} edges')

    model = TargetMatchingGNN(
        node_feat_dim=7, edge_feat_dim=3,
        hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS, dropout=DROPOUT,
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters())
    print(f'Model: GCN, hidden={HIDDEN_DIM}, layers={NUM_LAYERS}')
    print(f'Params: {n_params:,}')

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE,
                      weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    best_val_f1 = 0.0
    best_state = None

    print(f'\nTraining {NUM_EPOCHS} epochs...')
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_epoch(model, train_graphs, optimizer, DEVICE)
        val_m = evaluate(model, val_graphs, DEVICE)
        scheduler.step()

        if val_m['f1'] > best_val_f1:
            best_val_f1 = val_m['f1']
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1:
            print(f'Epoch {epoch:3d}: '
                  f'Loss={train_loss:.4f} Acc={train_acc:.3f} | '
                  f'V-Acc={val_m["accuracy"]:.3f} '
                  f'P={val_m["precision"]:.3f} '
                  f'R={val_m["recall"]:.3f} '
                  f'F1={val_m["f1"]:.3f}')

    # Test
    model.load_state_dict(best_state)
    t0 = time.time()
    test_m = evaluate(model, test_graphs, DEVICE)
    elapsed = time.time() - t0

    n_test = sum(g['n_obs'] for g in test_graphs)
    avg_ms = (elapsed / n_test) * 1000

    print(f'\n{"="*50}')
    print(f'FINAL TEST RESULTS')
    print(f'{"="*50}')
    print(f'Accuracy:  {test_m["accuracy"]:.4f}')
    print(f'Precision: {test_m["precision"]:.4f}')
    print(f'Recall:    {test_m["recall"]:.4f}')
    print(f'F1-score:  {test_m["f1"]:.4f}')
    print(f'Avg time:  {avg_ms:.2f} ms/obs')

    torch.save({
        'model_state_dict': best_state,
        'test_metrics': test_m,
    }, os.path.join('data', 'trained_model.pt'))

    with open(os.path.join('data', 'results.txt'), 'w') as f:
        f.write(f'Accuracy:  {test_m["accuracy"]:.4f}\n')
        f.write(f'Precision: {test_m["precision"]:.4f}\n')
        f.write(f'Recall:    {test_m["recall"]:.4f}\n')
        f.write(f'F1-score:  {test_m["f1"]:.4f}\n')
        f.write(f'Avg time:  {avg_ms:.2f} ms/obs\n')

    print(f'\nSaved to data/trained_model.pt, data/results.txt')


if __name__ == '__main__':
    main()
