import torch
import numpy as np
from torchvision import datasets, transforms
import sys
import os

# Support direct imports when running src/train.py as a script.
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
from physics import TrajectoryGenerator, build_sampling_mask, simulate_undersampling
from conditioning import build_conditioned_input


class PhysicsDegradation:
    def __init__(self, mode='mri', min_theta=0.2, max_theta=0.5, **kwargs):
        self.mode = mode
        self.min_theta = min_theta
        self.max_theta = max_theta
        self.theta_sampling = kwargs.get('theta_sampling', 'uniform')
        self.kwargs = kwargs
        self.generator = TrajectoryGenerator(32, 32, mode=mode, **kwargs)

    def sample_theta(self):
        if self.theta_sampling == 'effective_mri_columns':
            min_keep = max(1, int(np.ceil(self.generator.w * self.min_theta)))
            max_keep = min(self.generator.w, int(np.floor(self.generator.w * self.max_theta)))
            if min_keep > max_keep:
                raise ValueError(
                    "No effective MRI columns are available for "
                    f"ThetaRange=({self.min_theta}, {self.max_theta})."
                )
            keep = int(np.random.randint(min_keep, max_keep + 1))
            return float(keep / self.generator.w)
        if self.theta_sampling != 'uniform':
            raise ValueError(f"Unknown theta_sampling: {self.theta_sampling}")
        return float(np.random.uniform(self.min_theta, self.max_theta))

    def __call__(self, img_tensor, return_metadata=False):
        theta = self.sample_theta()
        trajectory = self.generator.generate()
        bad_img = simulate_undersampling(img_tensor, trajectory, theta, mode=self.mode, **self.kwargs)
        bad_img = torch.clamp(bad_img, 0., 1.)
        if return_metadata:
            return bad_img, theta, trajectory
        return bad_img

class FashionMNISTDecompressionDataset(torch.utils.data.Dataset):
    def __init__(self, is_train=True, root='./data', physics_mode='mri', **physics_kwargs):
        self.root = root
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((32, 32), antialias=True),
        ])

        self.data_source = datasets.FashionMNIST(
            root=self.root,
            train=is_train,
            download=True,
            transform=self.transform
        )

        self.degrader = PhysicsDegradation(
            mode=physics_mode,
            min_theta=0.2,
            max_theta=0.5,
            **physics_kwargs
        )
        print(f"Fashion-MNIST dataset initialized: mode={physics_mode}, train={is_train}")

    def __len__(self):
        return len(self.data_source)

    def __getitem__(self, idx):
        clean_img, _ = self.data_source[idx]
        bad_img = self.degrader(clean_img)
        return bad_img, clean_img


class FashionMNISTConditionedDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        is_train=True,
        root='./data',
        physics_mode='mri',
        condition_mode='mask_theta',
        min_theta=0.04,
        max_theta=1.0,
        **physics_kwargs,
    ):
        self.root = root
        self.condition_mode = condition_mode
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((32, 32), antialias=True),
        ])
        self.data_source = datasets.FashionMNIST(
            root=self.root,
            train=is_train,
            download=True,
            transform=self.transform,
        )
        self.degrader = PhysicsDegradation(
            mode=physics_mode,
            min_theta=min_theta,
            max_theta=max_theta,
            **physics_kwargs,
        )
        print(
            "Fashion-MNIST conditioned dataset initialized: "
            f"Mode={physics_mode}, Condition={condition_mode}, Train={is_train}, "
            f"ThetaRange=({min_theta:.2f}, {max_theta:.2f}), "
            f"MRIOrder={self.degrader.kwargs.get('mri_order', 'random_outer')}, "
            f"ThetaSampling={self.degrader.theta_sampling}"
        )

    def __len__(self):
        return len(self.data_source)

    def __getitem__(self, idx):
        clean_img, _ = self.data_source[idx]
        bad_img, theta, trajectory = self.degrader(clean_img, return_metadata=True)
        sampling_mask = build_sampling_mask(clean_img, trajectory, theta, mode=self.degrader.mode, **self.degrader.kwargs)
        conditioned_input = build_conditioned_input(
            degraded_img=bad_img,
            sampling_mask=sampling_mask,
            theta=theta,
            condition_mode=self.condition_mode,
        )
        return conditioned_input, clean_img


class FashionMNISTMonotonePairDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        is_train=True,
        root='./data',
        physics_mode='mri',
        min_theta=0.2,
        max_theta=0.9,
        theta_min_gap=0.15,
        **physics_kwargs,
    ):
        self.root = root
        self.min_theta = float(min_theta)
        self.max_theta = float(max_theta)
        self.theta_min_gap = float(theta_min_gap)
        if self.theta_min_gap >= (self.max_theta - self.min_theta):
            raise ValueError("theta_min_gap must be smaller than max_theta - min_theta")

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((32, 32), antialias=True),
        ])
        self.data_source = datasets.FashionMNIST(
            root=self.root,
            train=is_train,
            download=True,
            transform=self.transform,
        )
        self.degrader = PhysicsDegradation(
            mode=physics_mode,
            min_theta=min_theta,
            max_theta=max_theta,
            **physics_kwargs,
        )
        print(
            "Fashion-MNIST monotone-pair dataset initialized: "
            f"Mode={physics_mode}, Train={is_train}, "
            f"ThetaRange=({min_theta:.2f}, {max_theta:.2f}), Gap>={theta_min_gap:.2f}, "
            f"MRIOrder={self.degrader.kwargs.get('mri_order', 'random_outer')}, "
            f"ThetaSampling={self.degrader.theta_sampling}"
        )

    def __len__(self):
        return len(self.data_source)

    def _sample_ordered_thetas(self):
        theta_low_max = self.max_theta - self.theta_min_gap
        theta_low = float(np.random.uniform(self.min_theta, theta_low_max))
        theta_high = float(np.random.uniform(theta_low + self.theta_min_gap, self.max_theta))
        return theta_low, theta_high

    def __getitem__(self, idx):
        clean_img, _ = self.data_source[idx]
        trajectory = self.degrader.generator.generate()
        theta_low, theta_high = self._sample_ordered_thetas()

        bad_low = simulate_undersampling(clean_img, trajectory, theta_low, mode=self.degrader.mode, **self.degrader.kwargs)
        bad_high = simulate_undersampling(clean_img, trajectory, theta_high, mode=self.degrader.mode, **self.degrader.kwargs)

        bad_low = torch.clamp(bad_low, 0.0, 1.0)
        bad_high = torch.clamp(bad_high, 0.0, 1.0)

        return (
            bad_low,
            bad_high,
            clean_img,
            torch.tensor(theta_low, dtype=torch.float32),
            torch.tensor(theta_high, dtype=torch.float32),
        )
