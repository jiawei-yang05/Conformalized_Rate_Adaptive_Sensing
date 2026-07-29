import argparse
import os
import random
import sys

import numpy as np
import torch
from torchvision import datasets, transforms
from torchvision.utils import save_image
from tqdm import tqdm

# Fix the degradation trajectory across repeated runs.
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

# Allow running this file directly from the repository root.
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))
from physics import TrajectoryGenerator

def get_fashion_data(train=True):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((32, 32), antialias=True)
    ])
    return datasets.FashionMNIST(root='./data', train=train, download=True, transform=transform)


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare the Fashion-MNIST reconstruction trajectories.")
    parser.add_argument(
        "--only",
        choices=["all", "train-source", "test-source"],
        default="all",
        help="Which Fashion-MNIST source subset to prepare.",
    )
    parser.add_argument("--train-source-images", type=int, default=2000)
    parser.add_argument("--train-source-start-index", type=int, default=50000)
    parser.add_argument("--test-source-images", type=int, default=10000)
    parser.add_argument("--test-source-start-index", type=int, default=0)
    parser.add_argument(
        "--train-source-output-root",
        type=str,
        default="./data/processed/fashion_train_source",
    )
    parser.add_argument(
        "--test-source-output-root",
        type=str,
        default="./data/processed/fashion_test_source",
    )
    parser.add_argument("--mri_order", type=str, default="low_to_high", choices=["low_to_high"])
    return parser.parse_args()


def prepare_train_source(
    num_images=2000,
    start_index=50000,
    output_root="./data/processed/fashion_train_source",
    mri_order="low_to_high",
):
    print("\n--- Preparing Fashion-MNIST train source ---")
    os.makedirs(os.path.join(output_root, 'target'), exist_ok=True)
    os.makedirs(os.path.join(output_root, 'trajectory'), exist_ok=True)

    dataset = get_fashion_data(train=True)
    indices = range(start_index, start_index + num_images)

    generator = TrajectoryGenerator(32, 32, center_fraction=0.125, mri_order=mri_order)

    for i, db_idx in tqdm(enumerate(indices), total=num_images):
        clean_img, _ = dataset[db_idx]
        trajectory = generator.generate()

        save_image(clean_img, f'{output_root}/target/{i}.png')
        torch.save(trajectory, f'{output_root}/trajectory/{i}.pt')


def prepare_test_source(
    num_images=10000,
    start_index=0,
    output_root="./data/processed/fashion_test_source",
    mri_order="low_to_high",
):
    print("\n--- Preparing Fashion-MNIST test source ---")
    os.makedirs(os.path.join(output_root, 'target'), exist_ok=True)
    os.makedirs(os.path.join(output_root, 'trajectory'), exist_ok=True)

    dataset = get_fashion_data(train=False)

    generator = TrajectoryGenerator(32, 32, center_fraction=0.125, mri_order=mri_order)

    for i, db_idx in tqdm(enumerate(range(start_index, start_index + num_images)), total=num_images):
        clean_img, _ = dataset[db_idx]
        trajectory = generator.generate()

        save_image(clean_img, f'{output_root}/target/{i}.png')
        torch.save(trajectory, f'{output_root}/trajectory/{i}.pt')

if __name__ == "__main__":
    args = parse_args()

    if args.only in {"all", "train-source"}:
        prepare_train_source(
            num_images=args.train_source_images,
            start_index=args.train_source_start_index,
            output_root=args.train_source_output_root,
            mri_order=args.mri_order,
        )
    if args.only in {"all", "test-source"}:
        prepare_test_source(
            num_images=args.test_source_images,
            start_index=args.test_source_start_index,
            output_root=args.test_source_output_root,
            mri_order=args.mri_order,
        )

    print("\nFashion-MNIST data preparation complete.")
