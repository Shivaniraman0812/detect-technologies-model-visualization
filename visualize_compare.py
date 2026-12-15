import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageChops, ImageOps
from torchvision.models import ViT_B_16_Weights, vit_b_16
from torchvision.transforms import functional as F

def patch_scores(tokens, gradients, grid):
    """Calculate Grad-CAM using patch tokens from one image."""
    patches = tokens[0, 1:]                          # Skip the class token.
    channel_weights = gradients[0, 1:].mean(dim=0)   # Average over patches.
    scores = (patches * channel_weights).sum(dim=1).relu().reshape(grid, grid)
    scores = scores - scores.min()
    peak = scores.max()
    return scores / peak if peak > 0 else torch.zeros_like(scores)

def explain(model, batch):
    """Find the patches supporting the model's top prediction."""
    activations = []

    def record(_layer, _inputs, output):
        activations.append(output)

    layer = model.encoder.layers[-1].ln_1  # Just before the last self-attention.
    hook = layer.register_forward_hook(record)
    try:
        with torch.enable_grad():
            logits = model(batch.detach().requires_grad_(True))
            target = logits[0].argmax()
            gradient, = torch.autograd.grad(logits[0, target], activations[0])
    finally:
        hook.remove()

    grid = batch.shape[-1] // model.patch_size
    scores = patch_scores(activations[0].detach(), gradient.detach(), grid)
    return logits.detach(), scores.detach()

def make_overlay(image, weights, scores):
    """Place the heatmap back onto the part of the original photo the model saw."""
    preset = weights.transforms()
    size = F.resize(image, preset.resize_size, interpolation=preset.interpolation).size
    side = preset.crop_size[0]
    left = round((size[0] - side) / 2)
    top = round((size[1] - side) / 2)
    box = (left, top, left + side, top + side)

    alpha = F.to_pil_image((scores.cpu() * 200).round().to(torch.uint8))
    canvas = Image.new("L", size, 0)
    canvas.paste(alpha.resize((side, side), Image.Resampling.BILINEAR), box)
    alpha = canvas.resize(image.size, Image.Resampling.BILINEAR)

    # Restrict the tint to the visible crop, including after interpolation.
    visible = Image.new("L", size, 0)
    visible.paste(255, box)
    alpha = ImageChops.multiply(alpha, visible.resize(image.size, Image.Resampling.NEAREST))
    orange = Image.new("RGB", image.size, (255, 105, 0))
    return Image.composite(orange, image.convert("RGB"), alpha)

@torch.inference_mode()
def check_occlusion(model, batch, scores, index):
    """Cover equally sized groups and measure the same class score each time."""
    if scores.max() == scores.min():
        return {"status": "skipped", "reason": "The heatmap is constant."}
    order = scores.flatten().argsort(stable=True)
    count = min(20, order.numel() // 2)
    baseline = model(batch)[0, index].item()
    result = {"status": "completed", "patches_per_group": count, "baseline_logit": baseline}
    for name, indices in (("highest", order[-count:]), ("lowest", order[:count])):
        mask = torch.zeros_like(scores, dtype=torch.bool)
        mask.view(-1)[indices] = True
        pixels = mask.repeat_interleave(model.patch_size, 0).repeat_interleave(model.patch_size, 1)
        # Zero in normalized RGB is the mean color used for preprocessing.
        masked = batch.masked_fill(pixels, 0)
        logit = model(masked)[0, index].item()
        result[name] = {"masked_logit": logit, "drop": baseline - logit}
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sample = Path(__file__).parent / "examples" / "grace_hopper.jpg"
    parser.add_argument("--image", type=Path, default=sample)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--validate", action="store_true", help="Compare high and low patches")
    args = parser.parse_args()
    overlay_path = args.output_dir / "overlay.png"
    report_path = args.output_dir / "validation.json"
    if args.image.resolve() in (overlay_path.resolve(), report_path.resolve()):
        parser.error("Use a different --output-dir to preserve the input file.")
    try:
        with Image.open(args.image) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError) as error:
        parser.error(f"Could not read {args.image}: {error}")

    torch.set_num_threads(min(4, torch.get_num_threads()))
    weights = ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1
    batch = weights.transforms()(image).unsqueeze(0)
    print("Loading pretrained ViT-B/16. The first run downloads its weights.", flush=True)
    model = vit_b_16(weights=weights).eval()
    logits, scores = explain(model, batch)
    index = logits[0].argmax().item()
    label = weights.meta["categories"][index]
    probability = logits.softmax(dim=1)[0, index].item()
    print(f"Prediction: {label} ({probability:.2%})")

    report = {
        "image": args.image.name,
        "weights": str(weights),
        "predicted_class": {"index": index, "label": label, "probability": probability},
        "patch_grid_rows_cols": list(scores.shape),
        "occlusion": {"status": "skipped", "reason": "Run with --validate to compare patches."},
    }
    if args.validate:
        report["occlusion"] = check_occlusion(model, batch, scores, index)
        check = report["occlusion"]
        if check["status"] == "completed":
            for name in ("highest", "lowest"):
                print(f"Mask {check['patches_per_group']} {name} patches: score drop {check[name]['drop']:.3f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    make_overlay(image, weights, scores).save(overlay_path)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {overlay_path} and {report_path}")


if __name__ == "__main__":
    main()