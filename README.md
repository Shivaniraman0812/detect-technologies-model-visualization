
# Visualizing a Vision Transformer Prediction

**Prepared by Shivani Raman | Final-year B.E. Computer Science and Engineering With a specialization in AI**

## Overview

This project explores how a Vision Transformer (ViT) makes image classification predictions and which image regions contribute to its predicted class.

It uses PyTorch and a pretrained ViT-B/16 model to classify an input image and generate a class-specific patch relevance visualization.

For the bundled portrait of Grace Hopper, the model predicts **military uniform with 66.59% confidence**.

The visualization highlights regions that contribute to the selected prediction. In this example, the strongest highlighted region appears around the decorated band of her cap, with additional relevance assigned to parts of the flag in the background.

The goal was not just to display a prediction, but to make the model's decision easier to inspect visually.

## Example Visualization

| Original photograph | Class-specific patch relevance overlay |
|---|---|
| ![Original U.S. Navy portrait of Grace Hopper](examples/grace_hopper.jpg) | ![Patch relevance overlay](outputs/overlay.png) |

## Approach

### 1. Vision Transformer

The project uses a pretrained Vision Transformer (ViT-B/16).

The input image is divided into patches, which are processed by the transformer to produce a classification prediction.

For a 224 × 224 input image with a patch size of 16 × 16, the image is represented by a 14 × 14 grid, giving 196 image patches.

### 2. Patch Relevance Visualization

A custom gradient-based approach is used to estimate the relevance of image patches for the predicted class.

The implementation:
- Loads the pretrained ViT-B/16 model.
- Performs image classification.
- Selects the predicted class.
- Uses gradient information to estimate patch-level relevance.
- Maps the relevance values back to the image.
- Generates an overlay to make important regions easier to inspect.

The visualization is implemented directly using PyTorch rather than relying on an existing Grad-CAM or model interpretability library.

### 3. Validation

The project includes validation checks to examine whether the highlighted regions are meaningfully related to the model's prediction.

An occlusion-based check compares the prediction score before and after masking selected image regions.

For the bundled example, the recorded baseline score was 8.9504, while the highest-relevance masked region produced a score drop of 4.7977.

This provides a useful sanity check for the visualization, although it does not establish that the explanation is universally faithful.

## Project Structure

```text
detect-technologies-model-visualization/
│
├── examples/
│   └── grace_hopper.jpg
│
├── outputs/
│   └── overlay.png
│
├── tests/
│
├── visualize.py
├── visualize_compare.py
├── requirements.txt
├── README.md
├── WALKTHROUGH.md
└── .gitignore
```

The main model visualization and validation logic is implemented in `visualize.py`.

The comparison workflow is available in `visualize_compare.py`, with automated tests in the `tests/` directory.

## Installation and Setup

### Requirements

- Python 3.11 or 3.12
- pip
- PyTorch
- Torchvision
- Internet connection for downloading pretrained model weights when required

Clone the repository:

```bash
git clone https://github.com/Shivaniraman0812/detect-technologies-model-visualization.git

cd detect-technologies-model-visualization
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For a detailed beginner-friendly setup, refer to [WALKTHROUGH.md](WALKTHROUGH.md).

## Running the Visualization

Run the main visualization script:

```bash
python visualize.py
```

The script performs image classification and generates the corresponding visualization.

The generated output is saved in the `outputs/` directory.

To run validation:

```bash
python visualize.py --validate
```

The validation results are saved as a JSON file alongside the generated visualization outputs.

## Running Tests

Run the automated tests using:

```bash
python -m unittest discover -s tests -v
```

The latest recorded local test run completed successfully:

```text
Ran 5 tests
OK
```

## Design Decisions

A pretrained ViT-B/16 model was selected to explore patch-based image representations and understand how transformer-based image classification can be inspected.

The visualization method was implemented using PyTorch gradients and patch-level relevance rather than depending on a ready-made interpretability library.

The occlusion-based validation was included as an additional check to examine whether masking highly relevant regions affects the prediction score.

## Limitations

- The visualization is an approximation of model relevance, not a complete explanation of the model's internal reasoning.
- Highlighted regions do not necessarily represent objects or meaningful semantic boundaries.
- Occlusion results can depend on the masking method and selected image regions.
- The current validation uses a limited number of example images.
- Results from one image should not be treated as evidence of general explanation quality.

## Future Improvements

With more development time, I would focus on:

1. Testing the visualization on a larger and more diverse image set.
2. Comparing patch relevance with other explainability approaches.
3. Improving the consistency and interpretability of relevance maps.
4. Evaluating explanations using more systematic faithfulness tests.
5. Studying how different transformer layers contribute to the final prediction.

## Conclusion

This project helped me understand how Vision Transformers process images and how gradient-based methods can be used to inspect their predictions.

Implementing the visualization directly with PyTorch also provided practical experience with transformer architectures, gradient computation, image patches and model validation.

## Repository

[GitHub – Detect Technologies Model Visualization](https://github.com/Shivaniraman0812/detect-technologies-model-visualization)
