from argparse import ArgumentParser
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as TF


IMG_SIZE = 256

MODEL_REGISTRY = {
    "baseline": {
        "checkpoint": Path("models/pix2pix_baseline.pt"),
        "description": "Task 1 baseline: UNet + PatchGAN, BCE + L1",
    },
    "augmented": {
        "checkpoint": Path("models/pix2pix_augmented.pt"),
        "description": "Task 2: paired data augmentation",
    },
    "lsgan_smoothl1": {
        "checkpoint": Path("models/pix2pix_loss_lsgan_smoothl1.pt"),
        "description": "Task 2 loss experiment: LSGAN + SmoothL1",
    },
}


class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels, normalize=True):
        super().__init__()
        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=not normalize,
            )
        ]
        if normalize:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=False):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout(0.5))
        self.block = nn.Sequential(*layers)

    def forward(self, x, skip):
        x = self.block(x)
        return torch.cat([x, skip], dim=1)


class UNetGenerator(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()
        self.down1 = DownBlock(in_channels, 64, normalize=False)
        self.down2 = DownBlock(64, 128)
        self.down3 = DownBlock(128, 256)
        self.down4 = DownBlock(256, 512)
        self.down5 = DownBlock(512, 512)
        self.down6 = DownBlock(512, 512)
        self.down7 = DownBlock(512, 512)
        self.down8 = DownBlock(512, 512, normalize=False)

        self.up1 = UpBlock(512, 512, dropout=True)
        self.up2 = UpBlock(1024, 512, dropout=True)
        self.up3 = UpBlock(1024, 512, dropout=True)
        self.up4 = UpBlock(1024, 512)
        self.up5 = UpBlock(1024, 256)
        self.up6 = UpBlock(512, 128)
        self.up7 = UpBlock(256, 64)
        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        d8 = self.down8(d7)

        u1 = self.up1(d8, d7)
        u2 = self.up2(u1, d6)
        u3 = self.up3(u2, d5)
        u4 = self.up4(u3, d4)
        u5 = self.up5(u4, d3)
        u6 = self.up6(u5, d2)
        u7 = self.up7(u6, d1)
        return self.final(u7)


def load_checkpoint(checkpoint_path, device):
    try:
        return torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(checkpoint_path, map_location=device)


def load_paired_image(image_path):
    image = Image.open(image_path).convert("RGB")

    width, height = image.size
    if width % 2 != 0:
        raise ValueError(f"Paired image must have an even width: {image_path}")
    label = image.crop((width // 2, 0, width, height))
    target = image.crop((0, 0, width // 2, height))

    label = TF.resize(
        label,
        [IMG_SIZE, IMG_SIZE],
        interpolation=transforms.InterpolationMode.NEAREST,
    )
    target = TF.resize(
        target,
        [IMG_SIZE, IMG_SIZE],
        interpolation=transforms.InterpolationMode.BICUBIC,
    )
    return label, target


def to_model_tensor(image, device):
    tensor = TF.to_tensor(image)
    tensor = transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))(tensor)
    return tensor.unsqueeze(0).to(device)


def tensor_to_image(tensor):
    tensor = tensor.squeeze(0).detach().cpu()
    tensor = (tensor * 0.5 + 0.5).clamp(0, 1)
    return TF.to_pil_image(tensor)


def save_comparison(label, generated, target, output_path):
    images = [label, generated, target]
    canvas = Image.new("RGB", (IMG_SIZE * len(images), IMG_SIZE), color=(255, 255, 255))
    for index, image in enumerate(images):
        canvas.paste(image.resize((IMG_SIZE, IMG_SIZE)), (index * IMG_SIZE, 0))
    canvas.save(output_path)


def list_models():
    print("Available models:")
    for name, info in MODEL_REGISTRY.items():
        status = "found" if info["checkpoint"].exists() else "missing checkpoint"
        print(f"- {name:20s} [{status}] {info['description']}")


def parse_args():
    parser = ArgumentParser(
        description="Run Pix2Pix inference on a paired Cityscapes sample."
    )
    parser.add_argument(
        "image",
        nargs="?",
        type=Path,
        help="Input paired image path. Expected format: real image on the left, label map on the right.",
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_REGISTRY),
        default="baseline",
        help="Trained model to use.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/inference_result.png"),
        help="Path for the generated comparison PNG.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Show available model names and exit.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.list_models:
        list_models()
        return

    if args.image is None:
        raise SystemExit("Please provide an input image path or use --list-models.")

    model_info = MODEL_REGISTRY[args.model]
    checkpoint_path = model_info["checkpoint"]
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint for model '{args.model}' was not found: {checkpoint_path}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = UNetGenerator().to(device)
    checkpoint = load_checkpoint(checkpoint_path, device)
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()

    label, target = load_paired_image(args.image)
    with torch.no_grad():
        generated = generator(to_model_tensor(label, device))
    generated_image = tensor_to_image(generated)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_comparison(label, generated_image, target, args.output)

    print(f"Model: {args.model}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Input: {args.image}")
    print(f"Output saved to: {args.output}")

if __name__ == "__main__":
    main()
