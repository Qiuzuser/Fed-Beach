"""Plot train/val loss curves from CSV logs."""
import os
import sys
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_loss_from_csv(csv_path, out_path=None):
    if not os.path.exists(csv_path):
        return
    if out_path is None:
        out_path = csv_path.replace('.csv', '_loss.png')

    rounds, train_losses, val_losses = [], [], []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            r = int(row['round'])
            tl = float(row['train_loss_mean']) if row['train_loss_mean'] else None
            vl = float(row['val_loss_mean']) if row['val_loss_mean'] else None
            rounds.append(r)
            train_losses.append(tl)
            val_losses.append(vl)

    fig, ax = plt.subplots(figsize=(8, 5))
    if any(v is not None for v in train_losses):
        ax.plot(rounds, train_losses, label='Train Loss', marker='o', markersize=3)
    if any(v is not None for v in val_losses):
        ax.plot(rounds, val_losses, label='Val Loss', marker='s', markersize=3)
    ax.set_xlabel('Round')
    ax.set_ylabel('Loss')
    ax.set_title(os.path.basename(csv_path).replace('.csv', ''))
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f'Saved loss plot: {out_path}')


def plot_all_in_dir(directory):
    for f in sorted(os.listdir(directory)):
        if f.endswith('.csv') and 'loss' not in f:
            csv_path = os.path.join(directory, f)
            plot_loss_from_csv(csv_path)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        target = sys.argv[1]
        if os.path.isdir(target):
            plot_all_in_dir(target)
        else:
            plot_loss_from_csv(target)
    else:
        print("Usage: python plot_loss.py <csv_file_or_directory>")
