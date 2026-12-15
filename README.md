# Visualizing a Vision Transformer prediction

**Prepared By Shivani Raman · Final-year college project**

All model, visualization and validation code is in [visualize.py](visualize.py).

This project uses PyTorch and a pretrained Vision Transformer (ViT-B/16) to classify a photo and highlight regions that support the winning class. On the bundled portrait of Grace Hopper, it predicts **military uniform (66.59%)**. The brightest orange highlight crosses the decorated band of her cap. The map also gives some weight to the flag behind her.

| Original photograph | Class-specific Grad-CAM overlay |
| --- | --- |
| ![Original U.S. Navy portrait of Grace Hopper](examples/grace_hopper.jpg) | ![Orange highlights on the band of the cap and part of the flag](outputs/overlay.png) |

## Run it

New to Python? Follow the [VS Code and GitHub walkthrough](WALKTHROUGH.md). With Python 3.11 or 3.12 installed, open a terminal in the folder containing this README.

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe visualize.py --validate
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**macOS (Apple silicon) or Linux**

```bash
python3.11 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python visualize.py --validate
./.venv/bin/python -m unittest discover -s tests -v
```

On Linux, append `--index-url https://download.pytorch.org/whl/cpu` to the pip install command for a smaller CPU-only installation. If you installed Python 3.12, replace `-3.11` with `-3.12` on Windows or `python3.11` with `python3.12` elsewhere. The first run downloads about 330 MiB of pretrained weights and caches them. Inference runs on CPU. The script writes the full-resolution PNG and a JSON report to `outputs/`. To try your own photo, add `--image "your photo.jpg" --output-dir my-results` to the visualization command.

## How the heatmap works

1. **Preprocess.** Load TorchVision’s explicit ImageNet-1K V1 weights, resize the RGB image’s short side to 256, take the central 224 × 224 crop, and apply the checkpoint’s normalization. Each 16 × 16 patch becomes one token. The 196 patch tokens form a 14 × 14 grid. A separate class token supplies the classifier’s final image representation. [Model and preprocessing](https://docs.pytorch.org/vision/0.23/models/generated/torchvision.models.vit_b_16.html)
2. **Target the class score.** Run the model in evaluation mode. Retain the normalized token activations immediately before the final self-attention operation (`model.encoder.layers[-1].ln_1`). At this layer, patch information can still reach the class token. The classification head reads only the class token after the last block, so hooking that block’s output would yield zero gradients for its patch tokens.
3. **Calculate Grad-CAM directly in PyTorch.** Differentiate the predicted class’s raw score with respect to the captured activations. Discard the class token, average the gradients across the 196 patches to get one weight per feature channel, and take a weighted sum of channels at each patch. Keep positive scores with ReLU and rescale the map to 0–1 per image. A constant map produces an untinted image. [Original Grad-CAM paper](https://openaccess.thecvf.com/content_ICCV_2017/papers/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.pdf)
4. **Draw on the original.** Reshape the 196 scores to their grid, bilinearly interpolate them, and reverse the resize and crop coordinates. Stronger orange means greater relative positive support. Unseen margins retain the original pixels. The smooth overlay has an underlying resolution of 14 × 14 patches.

## Validation

The five offline tests cover a hand-calculated Grad-CAM example, a flat map, class-dependent gradients with unchanged prediction scores, overlay alignment on portrait and landscape images, and equal-size patch masking with the original class held fixed.

The sample run used the pretrained classifier on the bundled photo and replaced 20 out of 196 patches at a time with the ImageNet mean color. The validation function measures the **same original class** after each change. A logit is the raw model score before converting it to a probability.

| Input to the model | Military uniform logit | Drop from original |
| --- | ---: | ---: |
| Original model crop | 8.950 | — |
| Cover the 20 highest-ranked patches | 4.153 | 4.798 |
| Cover the 20 lowest-ranked patches | 8.408 | 0.542 |

The larger drop for the highlighted patches supports the ranking on this photograph. Masking changes the input and Grad-CAM is a local approximation. Other images can give a different ordering. [Full run values](outputs/validation.json)

**Image credit.** Official portrait of Commodore Grace M. Hopper, James S. Davis, U.S. Navy, January 20, 1984. The bundled JPEG is the Matplotlib sample copy. The photograph is in the public domain in the United States. [Photo record](https://commons.wikimedia.org/wiki/File:Grace_Hopper.jpg)
