# Test-Deformation Generation (Code Release)

Code release accompanying **"Confidence-Guided Joint Spatial-Frequency Network for Infrared and
Visible Image Registration and Fusion"** (Sensors, 2026).

This release contains **only the code that generates the synthetic misalignment** used in the
robustness experiment of Section 4.3.4 and Table 5 of the paper.
---

## 1. What the code does

For every infrared-visible pair the script samples one deformation, formed by the sum of two parts:

| Part | Description | Parameters |
|---|---|---|
| Affine | rotation about the image centre + translation | rotation limit (deg), translation fraction of the image width / height |
| Elastic | uniform random field smoothed by a Gaussian kernel, applied 6 times | elastic amplitude (relative, dimensionless), sigma = 15 px |

The two parts are summed into a dense displacement field `disp` and the infrared image is resampled with

```
ir_warp(p) = ir( grid(p) + disp(p) ),    grid = normalized coordinates in [-1, 1]
```

using bilinear interpolation. This is the same convention as the displacement field predicted by the
dense matcher of the paper, so `disp` can be compared with the prediction pixel by pixel to obtain the
end-point error (EPE).

The translation of each pair is sampled **independently** for the horizontal and the vertical
direction, using the given fraction of its width and height, respectively. All images are processed at
their **native resolution**, without resizing.

## 2. Deformation groups

| Group | Rotation limit (deg) | Translation fraction | Elastic amplitude | Reported in the paper |
|---|---|---|---|---|
| `Test1` | 5 | 0.04 | 1.0 | Table 5, Figure 12 |
| `Test2` | 7 | 0.05 | 1.5 | Table 5, Figure 12 |
| `Test3` | 9 | 0.06 | 2.0 | Table 5, Figure 12 |
| `Test4` | 12 | 0.10 | 2.5 | Table 5, Figure 12 |
| `Test5` | 15 | 0.20 | 3.0 | not reported (extra stress level) |
| `Test6` | 20 | 0.30 | 4.0 | not reported (extra stress level) |

`Test1`-`Test4` are the four levels of Table 5. `Test5` and `Test6` are kept in the script for
completeness; they lie outside the range reported in the paper. The elastic field always uses
sigma = 15 px, and all groups share the same images.

## 3. Files

| File | Purpose |
|---|---|
| `generate_test_deformation.py` | generates the deformed pairs, the ground-truth displacement field and `params.json` |
| `verify_against_paper.py` | checks the parameters against Table 5 and reproduces the pixel limits quoted in Section 4.3.4 |
| `README.md` | this file |

Environment: `numpy`, `torch`, `kornia`, `Pillow`.

## 4. Usage

```bash
# generate all groups from a dataset that contains ir/ and vi/
python generate_test_deformation.py \
    --src  /path/to/dataset/train/RoadScene \
    --dst  /path/to/dataset/Test_XR \
    --num_pairs 20 \
    --seed 2026
```

`--num_pairs 20` and `--seed 2026` reproduce the setting of the paper: 20 pairs, drawn once and then
reused by all groups, so that 80 deformed samples are produced from 20 distinct originals.

Output layout:

```
Test_XR/
  Test1/
    vi/         visible images (lossless PNG)
    ir/         original infrared images (lossless PNG)
    ir_warp/    deformed infrared images (lossless PNG)
    flow/       ground-truth displacement field, .npy, float32, [H, W, 2], normalized coordinates
    params.json the parameters actually sampled for every pair
```

`params.json` records, for each pair, the sampled angle, the translation in pixels, the group
configuration, and the image size, so that any single sample can be reproduced exactly.

## 5. Computing the end-point error

```python
import numpy as np

disp = np.load('Test1/flow/0001.npy')      # [H, W, 2], normalized coordinates
h, w = disp.shape[:2]
disp_px = disp * np.array([(w - 1) / 2.0, (h - 1) / 2.0])
epe = np.sqrt((disp_px ** 2).sum(-1)).mean()   # mean EPE in pixels
```

The end-point error reported in Table 5 is the mean of this quantity over all pixels and all pairs.
The value before registration is obtained from the ground-truth field itself; the value after
registration is obtained by comparing the predicted field with the ground-truth field in the same way.

## 6. Consistency with the paper

`verify_against_paper.py` performs two checks:

1. **Parameters.** The four groups are compared with the values printed in Table 5 — all twelve
   values match.
2. **Pixel limits.** For Group 1 the maximum possible shift of every pair is recomputed from
   `params.json` (`0.04 x width` and `0.04 x height`). The result is

   ```
   horizontal limit: 18.0 - 23.8 px   (paper: 18.0 - 23.8 px)
   vertical   limit:  8.9 - 15.9 px   (paper:  8.9 - 15.9 px)
   ```

   which reproduces the ranges quoted in Section 4.3.4.

Run it with:

```bash
python verify_against_paper.py --dataset /path/to/dataset/Test_XR
```

The second check is skipped automatically if `params.json` is not available.

---

## 中文说明

本目录只公布**测试形变的生成代码**，对应论文 4.3.4 节与表 5。

- `generate_test_deformation.py`：按六组参数（表 5 用到的是前四组）生成形变后的红外图像、真值位移场与 `params.json`。
- `verify_against_paper.py`：核对代码参数与表 5 是否一致，并复算 4.3.4 节给出的像素范围。

形变参数（与表 5 完全一致）：

| 组 | 旋转上限（度） | 平移比例 | 弹性幅度 |
|---|---|---|---|
| Test1 | 5 | 0.04 | 1.0 |
| Test2 | 7 | 0.05 | 1.5 |
| Test3 | 9 | 0.06 | 2.0 |
| Test4 | 12 | 0.10 | 2.5 |

平移按图像宽、高分别独立采样，所有图像均在**原始分辨率**下处理，弹性场的高斯核 sigma = 15 像素。

运行方式：

```bash
python generate_test_deformation.py --src <含 ir/ 与 vi/ 的数据集> --dst <输出目录> --num_pairs 20 --seed 2026
```

验证方式：

```bash
python verify_against_paper.py --dataset <输出目录>
```

当前验证结果：12 个参数全部一致；第一组的像素上限复算为水平 18.0–23.8 像素、垂直 8.9–15.9 像素，与正文所述完全一致。
