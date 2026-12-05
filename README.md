# DSC180A Quarter 1 Project: What does a network keep when it must reconstruct its input?

We train two networks on rotated MNIST and compare their hidden layers:

- **Two-headed network**: predicts the digit and the rotation angle.
- **Hydra**: the same network plus a decoder that reconstructs the input image.

We then apply methods used on neural recordings (tuning curves, PCA, RSA, CKA and information measures) to see what Hydra gives up and what it keeps, focusing on digit, angle and drawing style (within-digit ink).

All of the analysis is in a single notebook, `project.ipynb`.

## 1. Data

No manual download is needed. The notebook downloads MNIST through `torchvision` the first time it runs and stores it in a `data/` folder:

```python
datasets.MNIST('data', train=True, download=True)
datasets.MNIST('data', train=False, download=True)
```

The rotated images are generated on the fly: each image is rotated by a random angle between 0° and 360°. The test set uses fixed seeds, so both networks see the same rotated test images.

Tested with Python 3.9. The required packages are listed in `requirements.txt`.

Using conda:

```bash
conda create -n dsc180a python=3.9
conda activate dsc180a
pip install -r requirements.txt
```

A GPU is not required; everything runs on CPU.

## 2. Reproducing the results

1. Clone the repository:
   ```bash
   git clone https://github.com/hanselp99/DSC180A-Quarter_1_Project.git
   cd DSC180A-Quarter_1_Project
   ```
2. Install the dependencies (see section 1).
3. Start Jupyter and open the notebook:
   ```bash
   jupyter notebook project.ipynb
   ```
4. Run all cells from top to bottom (**Kernel → Restart & Run All**).

Training both networks (20 epochs each) takes roughly 5–15 minutes on a laptop CPU. Seeds are fixed (`torch`, `numpy` and `random` set to 0), so results should match ours closely. Small differences can appear across machines and library versions.

Figures and summary tables are saved to the `figures/` folder.

## 3. Notebook outline

| Section | What it does |
|---|---|
| The Neural Network | Builds, trains and evaluates both networks (digit and angle accuracy, reconstruction quality) |
| Tuning | How single units respond to digit, angle and within-digit ink |
| Dimensionality Reduction | PCA, participation ratio, and where ink sits among the principal components |
| Representational Similarity Analysis and CKA | Compares each layer's geometry to digit, angle, pixel and ink models, and compares the two networks |
| Information loss across layers | How much digit, angle and ink information each stage of Hydra keeps |
