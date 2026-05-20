# Pix2Pix Cityscapes Demo

This demo runs inference with trained Pix2Pix models for the Cityscapes image-to-image translation task. The input image is always expected to be a paired Cityscapes sample: real image on the left, label map on the right.

## Requirements

- Python 3.10 or newer
- A trained checkpoint in `models/`
- The demo script: `infer.py`

Install Git LFS so you can download the models from the repository

```powershell
git lfs install
```

Install the required Python packages:

```powershell
pip install torch torchvision pillow
```

## Available Models

List the checkpoints detected by the demo:

```powershell
python infer.py --list-models
```

Available model names:

- `baseline`
- `augmented`
- `lsgan_smoothl1`

## Run Inference

Run inference on a paired Cityscapes sample:

```powershell
python infer.py cityscapes/image_187.jpg --model baseline --output outputs/inference_baseline_sample.png
```

The default output is a comparison image:

- label map
- generated image
- real target
