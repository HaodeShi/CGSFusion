# -*- coding: utf-8 -*-
"""
Publication release (code only) for the test-deformation generation used in
Section 4.3.4 and Table 5 of

    "Confidence-Guided Joint Spatial-Frequency Network for Infrared and Visible
     Image Registration and Fusion" (Sensors, 2026)

This script generates synthetic misalignment for infrared-visible image pairs.
For each pair it samples one affine part (rotation about the image centre plus
translation) and one elastic part (uniform random field smoothed with a
Gaussian kernel), sums them into a dense displacement field, and produces

    ir_warp(p) = ir( grid(p) + disp(p) ),   grid = normalized coordinates in [-1, 1]

with bilinear sampling, which is the same convention as the displacement field
predicted by the dense matcher of the paper.  The displacement field itself is
saved, so the end-point error (EPE) can be computed pixel by pixel.

Deformation groups (see Table 5 of the paper):

    Group     Rotation limit    Translation fraction    Elastic amplitude
    Test1     5  deg            0.04                    1.0
    Test2     7  deg            0.05                    1.5
    Test3     9  deg            0.06                    2.0
    Test4     12 deg            0.10                    2.5
    Test5     15 deg            0.20                    3.0   (extra stress level)
    Test6     20 deg            0.30                    4.0   (extra stress level)

Groups 1-4 are the four levels reported in Table 5 and Figure 12.  Groups 5 and 6
are kept for completeness; they are outside the range reported in the paper.
All groups use sigma = 15 px for the elastic field and share the same images.

Only the deformation generation is released.  The network architecture, the loss
functions and the training code are not included.

Requirements: numpy, torch, kornia, Pillow.
"""

import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import kornia.filters as KF
import kornia.utils as KU
from PIL import Image

# Deformation groups.  Groups 1-4 correspond to Table 5 of the paper.
GROUPS = {
    'Test1': {'angle_deg': 5.0, 'trans_ratio': 0.04, 'elastic_amp': 1.0, 'sigma': 15.0},
    'Test2': {'angle_deg': 7.0, 'trans_ratio': 0.05, 'elastic_amp': 1.5, 'sigma': 15.0},
    'Test3': {'angle_deg': 9.0, 'trans_ratio': 0.06, 'elastic_amp': 2.0, 'sigma': 15.0},
    'Test4': {'angle_deg': 12.0, 'trans_ratio': 0.10, 'elastic_amp': 2.5, 'sigma': 15.0},
    'Test5': {'angle_deg': 15.0, 'trans_ratio': 0.20, 'elastic_amp': 3.0, 'sigma': 15.0},
    'Test6': {'angle_deg': 20.0, 'trans_ratio': 0.30, 'elastic_amp': 4.0, 'sigma': 15.0},
}


def parse_args():
    parser = argparse.ArgumentParser(description='Generate the test pairs of the deformation groups')
    parser.add_argument('--src', type=str, default=os.path.join('dataset', 'train', 'RoadScene'),
                        help='source dataset root (must contain ir/ and vi/)')
    parser.add_argument('--dst', type=str, default=os.path.join('dataset', 'Test_XR'),
                        help='output root (Test1 ... Test6)')
    parser.add_argument('--num_pairs', type=int, default=20, help='number of image pairs per group')
    parser.add_argument('--seed', type=int, default=2026, help='random seed, fixes the sampled pairs')
    return parser.parse_args()


def build_affine_disp(h, w, angle_deg, tx, ty):
    """Affine displacement: rotation about the image centre plus translation (pixels)."""
    ys, xs = torch.meshgrid(
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        indexing='ij')

    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    theta = torch.deg2rad(torch.tensor(angle_deg, dtype=torch.float32))
    cos_t, sin_t = torch.cos(theta), torch.sin(theta)

    # inverse sampling: for every output pixel, the source position it reads from
    x_src = cos_t * (xs - cx) + sin_t * (ys - cy) + cx + tx
    y_src = -sin_t * (xs - cx) + cos_t * (ys - cy) + cy + ty

    # pixel coordinates -> normalized coordinates, matching kornia.create_meshgrid
    x_norm = 2.0 * x_src / (w - 1) - 1.0
    y_norm = 2.0 * y_src / (h - 1) - 1.0
    flow = torch.stack([x_norm, y_norm], dim=-1).unsqueeze(0)

    grid = KU.create_meshgrid(h, w).to(torch.float32)
    return grid, flow - grid


def build_elastic_disp(h, w, amp, sigma, blur_times=6):
    """Elastic displacement: uniform field in [-amp, amp], smoothed by a Gaussian of sigma px."""
    disp = (torch.rand(1, 2, h, w) * 2.0 - 1.0) * amp
    ksize = ((3 * int(sigma)) // 2) * 2 + 1
    kernel_size = (ksize, ksize)
    for _ in range(blur_times):
        disp = KF.gaussian_blur2d(disp, kernel_size=kernel_size, sigma=(sigma, sigma))
    return disp.permute(0, 2, 3, 1)


def tensor_to_uint8(tensor):
    """[0,1] float tensor -> uint8 array, used to store PNG without extra loss."""
    array = tensor.squeeze().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
    return array.numpy()


def generate(args):
    torch.set_grad_enabled(False)

    src_ir_dir = os.path.join(args.src, 'ir')
    src_vi_dir = os.path.join(args.src, 'vi')

    ir_names = sorted(os.listdir(src_ir_dir))
    vi_names = sorted(os.listdir(src_vi_dir))
    names = sorted(set(ir_names) & set(vi_names))
    if len(names) < args.num_pairs:
        raise RuntimeError(f'only {len(names)} pairs available, fewer than {args.num_pairs}')

    # the same pairs are shared by all groups, so that the levels are comparable
    rng = random.Random(args.seed)
    selected = sorted(rng.sample(names, args.num_pairs))

    for group_name, cfg in GROUPS.items():
        group_dir = os.path.join(args.dst, group_name)
        dirs = {key: os.path.join(group_dir, key) for key in ('vi', 'ir', 'ir_warp', 'flow')}
        for path in dirs.values():
            os.makedirs(path, exist_ok=True)

        records = []
        print(f'\n===== {group_name}: rotation +-{cfg["angle_deg"]} deg, '
              f'translation +-{cfg["trans_ratio"]} x size, elastic +-{cfg["elastic_amp"]} '
              f'(sigma={cfg["sigma"]} px) =====')

        for index, name in enumerate(selected):
            stem = os.path.splitext(name)[0]
            vi_array = np.array(Image.open(os.path.join(src_vi_dir, name)).convert('RGB'))
            ir_array = np.array(Image.open(os.path.join(src_ir_dir, name)).convert('L'))
            if vi_array.shape[:2] != ir_array.shape[:2]:
                raise RuntimeError(f'{name}: vi and ir differ in size')

            h, w = ir_array.shape[:2]
            ir_tensor = torch.from_numpy(ir_array.astype(np.float32) / 255.0).view(1, 1, h, w)

            # sample the affine parameters: angle and translation (fraction of width/height)
            angle = rng.uniform(-cfg['angle_deg'], cfg['angle_deg'])
            tx = rng.uniform(-cfg['trans_ratio'], cfg['trans_ratio']) * w
            ty = rng.uniform(-cfg['trans_ratio'], cfg['trans_ratio']) * h

            grid, affine_disp = build_affine_disp(h, w, angle, tx, ty)
            elastic_disp = build_elastic_disp(h, w, cfg['elastic_amp'], cfg['sigma'])

            disp = affine_disp + elastic_disp
            flow = grid + disp
            ir_warp = F.grid_sample(ir_tensor, flow, mode='bilinear',
                                    padding_mode='zeros', align_corners=False)

            Image.fromarray(vi_array).save(os.path.join(dirs['vi'], stem + '.png'))
            Image.fromarray(ir_array).save(os.path.join(dirs['ir'], stem + '.png'))
            Image.fromarray(tensor_to_uint8(ir_warp)).save(os.path.join(dirs['ir_warp'], stem + '.png'))

            # ground-truth displacement field: [H, W, 2] float32, normalized coordinates
            np.save(os.path.join(dirs['flow'], stem + '.npy'),
                    disp.squeeze(0).numpy().astype(np.float32))

            records.append({
                'name': stem + '.png',
                'angle_deg': round(float(angle), 4),
                'tx_px': round(float(tx), 4),
                'ty_px': round(float(ty), 4),
                'trans_ratio': cfg['trans_ratio'],
                'elastic_amp': cfg['elastic_amp'],
                'sigma_px': cfg['sigma'],
                'height': int(h),
                'width': int(w),
            })

            if (index + 1) % 5 == 0:
                print(f'  done {index + 1}/{len(selected)} pairs')

        with open(os.path.join(group_dir, 'params.json'), 'w', encoding='utf-8') as file:
            json.dump({
                'group': group_name,
                'config': cfg,
                'seed': args.seed,
                'num_pairs': len(selected),
                'items': records,
            }, file, ensure_ascii=False, indent=2)

    print('\nall groups generated:', args.dst)


if __name__ == '__main__':
    generate(parse_args())
