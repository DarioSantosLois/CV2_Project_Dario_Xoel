# Pix2Pix Cityscapes Demo

This demo runs inference with trained Pix2Pix models for the Cityscapes image-to-image translation task. The input image is always expected to be a paired Cityscapes sample: real image on the left, label map on the right.

## Requirements

- Python 3.10 or newer
- A trained checkpoint in `models/`
- The demo script: `infer.py`

Install Git LFS before running `git pull` so the model files are downloaded
correctly from the repository:

```powershell
git lfs install
```

If you already ran `git pull` before installing Git LFS, install it and then
download the LFS-managed model files:

```powershell
git lfs install
git lfs pull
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
