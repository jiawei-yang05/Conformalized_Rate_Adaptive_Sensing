import sys
import argparse
from pathlib import Path
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

# Support direct execution as `python src/train.py`.
current_dir = Path(__file__).resolve().parent
sys.path.append(str(current_dir))

from unet import UNet
from dataset_fashion import FashionMNISTConditionedDataset
from conditioning import expected_in_channels, validate_condition_mode
from loss import get_loss_function

def get_device():
    if torch.cuda.is_available(): return torch.device("cuda")
    elif torch.backends.mps.is_available(): return torch.device("mps")
    else: return torch.device("cpu")

def train(args):
    device = get_device()
    print(f"Using device: {device}")
    validate_condition_mode(args.condition_mode)

    exp_dir = Path('experiments') / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    expected_channels = expected_in_channels(args.condition_mode)
    if args.in_channels != expected_channels:
        print(
            f"Adjusting in_channels from {args.in_channels} to {expected_channels} "
            f"for condition_mode={args.condition_mode}"
        )
        args.in_channels = expected_channels

    print("Loading Fashion-MNIST online training data...")
    train_dataset = FashionMNISTConditionedDataset(
        is_train=True,
        root='./data',
        physics_mode=args.physics_mode,
        condition_mode=args.condition_mode,
        min_theta=args.min_theta,
        max_theta=args.max_theta,
        theta_sampling=args.theta_sampling,
        center_fraction=args.center_fraction,
        mri_order=args.mri_order,
        block_size=args.block_size,
    )

    if args.max_images > 0 and args.max_images < len(train_dataset):
        train_dataset = Subset(train_dataset, list(range(args.max_images)))
        print(f"Using subset of training data: {len(train_dataset)} images")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    print(f"Data loaded: {len(train_dataset)} images.")

    print("Initializing Model...")
    model = UNet(
        n_channels_in=args.in_channels,
        n_channels_out=args.out_channels,
        bilinear=True
    ).to(device)

    criterion = get_loss_function(args.loss, device=device)
    print(f"Using Loss Function: {args.loss}")

    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    print(f"Start Training...")

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0

        with tqdm(total=len(train_dataset), desc=f'Epoch {epoch}/{args.epochs}', unit='img') as pbar:
            for batch in train_loader:
                optimizer.zero_grad()

                inputs, targets = batch
                inputs = inputs.to(device)
                targets = targets.to(device)

                preds = model(inputs)
                loss = criterion(preds, targets)
                batch_size = inputs.size(0)
                postfix = {'loss': float(loss.item())}

                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() * batch_size
                pbar.update(batch_size)
                pbar.set_postfix(**postfix)

        avg_loss = epoch_loss / len(train_dataset)
        print(f"End of Epoch {epoch}, Average Loss: {avg_loss:.6f}")

        if epoch % 5 == 0 or epoch == args.epochs:
            save_path = exp_dir / f'checkpoint_epoch{epoch}.pth'
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_loss,
                'config': vars(args)
            }
            torch.save(checkpoint, save_path)
            print(f"Model saved to {save_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_name', type=str, default='fashion_reconstruction')
    parser.add_argument('--condition_mode', type=str, default='none', choices=['none', 'mask', 'mask_theta'])
    parser.add_argument('--physics_mode', type=str, default='mri', choices=['mri', 'dct', 'residual'])
    parser.add_argument('--min_theta', type=float, default=0.03125)
    parser.add_argument('--max_theta', type=float, default=1.0)
    parser.add_argument('--theta_sampling', type=str, default='effective_mri_columns', choices=['uniform', 'effective_mri_columns'])
    parser.add_argument('--center_fraction', type=float, default=0.125)
    parser.add_argument('--mri_order', type=str, default='low_to_high', choices=['random_outer', 'low_to_high'])
    parser.add_argument('--block_size', type=int, default=4)
    parser.add_argument('--max_images', type=int, default=2000, help='If >0, train only on the first max_images samples')

    parser.add_argument('--loss', type=str, default='l1', choices=['l1', 'mse', 'weighted'],
                        help='Training loss function')

    parser.add_argument('--in_channels', type=int, default=1)
    parser.add_argument('--out_channels', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)

    args = parser.parse_args()
    train(args)
