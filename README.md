# High Fidelity Image Inpainting with Denoising Diffusion Probabilistic Models

A from-scratch PyTorch implementation of a Denoising Diffusion Probabilistic Model (DDPM)
for unconditional image generation and mask-based image inpainting via the RePaint
algorithm — with no additional training required for inpainting beyond the base
generative model. The architecture and training pipeline are dataset-agnostic; this
repository demonstrates the approach on **CelebA** (faces, 64×64) as a worked example.

This is **Phase 1** of a larger project. Phase 2 extends this into a purpose-trained,
mask- and attribute-conditioned inpainting model with classifier-free guidance.

---

## Project Goals

This project develops a generative model for high-fidelity image inpainting. A diffusion
model is trained to fill in missing or masked regions of an image, producing completions
that are semantically consistent with the surrounding content - plausible, visually
realistic results for everything from small occlusions to large missing regions. The
same architecture and training pipeline apply regardless of image domain; faces (via
CelebA) are used here as a concrete, visually evaluable demonstration.

**Learning outcomes targeted:**
- Implementing and training deep convolutional architectures (U-Net, residual blocks,
  self-attention) on a real, non-trivial image dataset
- Building a working understanding of denoising diffusion probabilistic models from the
  ground up - not just using a library, but implementing the forward process, reverse
  process, and training objective directly
- Learning how to condition a generative model on known pixels to perform realistic,
  boundary-consistent image completion

---

## Background: How DDPMs Work

A Denoising Diffusion Probabilistic Model learns to generate data by reversing a
gradual noising process.

### The forward process

Starting from a real image $x_0$, the forward process incrementally adds small amounts
of Gaussian noise over $T$ discrete steps, until $x_T$ is indistinguishable from pure
noise:

$$q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(x_t;\ \sqrt{1-\beta_t}\,x_{t-1},\ \beta_t I\right)$$

where $\beta_1, \dots, \beta_T$ is a fixed noise schedule. Critically, this process has a
closed-form shortcut — you can jump directly from $x_0$ to any $x_t$ in one step, without
simulating every intermediate step:

$$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)$$

where $\bar\alpha_t = \prod_{s=1}^{t}(1-\beta_s)$. This closed form is what makes DDPM
training computationally tractable — each training step only requires sampling one
random timestep and one noise draw per image, not a full simulated trajectory.

### The reverse process

Generation works by learning to invert this process: starting from pure noise
$x_T \sim \mathcal{N}(0, I)$, a neural network is used to walk backward, step by step,
toward a realistic image. Rather than predicting the clean image directly, the network
$\epsilon_\theta(x_t, t)$ is trained to predict the **noise component** that was added at
each step. The reverse step's mean is then recovered algebraically:

$$\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t, t)\right)$$

with variance fixed to the true posterior variance
$\tilde\beta_t = \beta_t \cdot \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}$, following
Ho et al. (2020), who found that fixing the variance this way performs comparably to
learning it.

### The training objective

The full variational bound simplifies, in practice, to a simple noise-prediction
mean-squared error:

$$\mathcal{L}_{\text{simple}} = \mathbb{E}_{t,\,x_0,\,\epsilon}\left[\ \lVert \epsilon - \epsilon_\theta(x_t, t) \rVert^2\ \right]$$

This is the entire training signal: at every step, sample a random timestep, noise the
image, ask the network to predict that noise, and minimize the squared error. No
adversarial loss, no discriminator, no mode-collapse failure modes of GANs — just direct
regression against a known target.

### Why DDPM over GANs or VAEs for this task

GANs are notoriously unstable to train and prone to mode collapse, especially on tasks
requiring diverse, high-fidelity completions of arbitrary missing regions. VAEs train
stably but tend to produce blurrier outputs, since their objective optimizes a lower
bound on likelihood under a simplifying Gaussian posterior assumption. DDPMs sit in a
sweet spot: stable, likelihood-based training (no adversarial dynamics) with sample
quality that, in practice, matches or exceeds GANs on image fidelity - at the cost of
slower sampling, since generation requires many sequential network evaluations rather
than one forward pass.

---

## Background: The RePaint Algorithm

RePaint (Lugmayr et al., *RePaint: Inpainting using Denoising Diffusion Probabilistic
Models*, CVPR 2022) is the key insight that makes inpainting possible **without training
a separate inpainting-specific model**. Given an unconditionally-trained DDPM, RePaint
performs inpainting purely at inference time, by modifying the sampling procedure:

1. At every reverse step $t$, split the image into a known region (defined by a binary
   mask) and an unknown region (the hole to be filled).
2. For the **known** region, instead of trusting the model's prediction, resample
   directly from the true forward process: $x_t^{\text{known}} = \sqrt{\bar\alpha_t}\,x_0
   + \sqrt{1-\bar\alpha_t}\,\epsilon$, using the real pixel values. This guarantees the
   known region is always anchored to ground truth at every noise level.
3. For the **unknown** region, let the model generate freely via a normal reverse step.
4. Combine the two regions according to the mask, and proceed to the next step.
5. **Resampling**: repeat steps 2–4 several times per timestep, alternately re-corrupting
   the combined image slightly forward and re-denoising it. This gives the model multiple
   opportunities to harmonize the boundary between known and generated content, which is
   essential — without sufficient resampling, the known/unknown boundary remains
   incoherent and the generated region collapses toward a flat, low-variance compromise
   rather than plausible texture.

The elegance of this approach is that it requires **zero additional training or
architecture changes** — any unconditionally-trained DDPM can be turned into an
inpainting model purely through this inference-time procedure, because the forward
process used to "anchor" the known region is the exact same forward process the model
was already trained against.

---

## Implementation

### Dataset

The pipeline accepts any image dataset; only the data loader and resolution need to
match. This implementation is demonstrated on CelebA — roughly 200,000 celebrity
face images — center-cropped and resized to **64×64**, normalized to $[-1, 1]$ to match
the zero-centered noise distribution assumed by the forward process. Random horizontal
flipping is applied as a free data augmentation. Swapping in a different dataset requires
only changing the data loader; the model, training loop, and inpainting procedure are
unchanged.

### Architecture

A U-Net predicts $\epsilon_\theta(x_t, t)$:

- **4 resolution levels**, with channel widths scaling as the spatial resolution shrinks
  (96 → 192 → 192 → 384 channels), each level containing 2 residual blocks
- **Residual blocks**: GroupNorm → SiLU → Conv, with the timestep embedding injected
  into every block via a linear projection added after the first convolution
- **Self-attention** at the 16×16 and 8×8 resolutions only — full attention's quadratic
  cost in the number of spatial positions makes it prohibitively expensive at 64×64 or
  32×32, but cheap and valuable at coarser resolutions where the network needs to relate
  distant regions of the image (e.g., for faces specifically, ensuring both eyes remain
  mutually consistent)
- **Timestep conditioning** via sinusoidal positional embeddings (the same scheme used
  for positional encoding in the original Transformer architecture), projected through a
  small MLP and added into every residual block — this is how a single shared timestep
  signal influences computation at every depth of the network
- **Skip connections** between corresponding encoder/decoder resolutions, the defining
  feature of U-Net architectures, allowing the decoder to recover fine spatial detail
  lost during downsampling

### Training

- **Noise schedule**: linear, $\beta \in [10^{-4}, 0.02]$ over $T=1000$ steps, following
  the original DDPM paper
- **Objective**: simplified noise-prediction MSE loss, as derived above
- **Optimizer**: AdamW, learning rate $2\times10^{-4}$, with gradient norm clipping for
  stability
- **Mixed precision (FP16)** training for throughput on consumer/free-tier GPU hardware
  (trained on a single Kaggle T4)
- **Exponential moving average (EMA)** of model weights, maintained as a fully
  independent shadow model throughout training and used exclusively for sampling —
  smoothing out step-to-step optimization noise, which produces consistently better
  sample quality than sampling from the raw training weights directly

### Inpainting

RePaint, as described above, applied directly on top of the trained EMA model with
randomly generated free-form masks (irregular connected strokes, rather than fixed
rectangular regions) to demonstrate robustness to arbitrary hole shapes and positions.

---


## Results

The following results are from training on the CelebA example dataset described above.
After 35 epochs:

- **Unconditional generation** produces recognizable, structurally coherent 64×64 images
  with correct anatomy, varied skin tones, hairstyles, and expressions.
- **RePaint inpainting** on real CelebA images, using random free-form masks covering
  significant regions (eyes, nose, mouth), produces completions that are consistent in
  lighting, skin tone, and expression with the surrounding known pixels — despite the
  underlying model never having been trained on a masking or inpainting objective.


---

## Pretrained Weights

Trained EMA weights are hosted on Hugging Face Hub rather than committed directly to
this repository, since model checkpoints exceed GitHub's recommended file size limits.

### Download and use

```python
from huggingface_hub import hf_hub_download
import torch

weights_path = hf_hub_download(
    repo_id="tahamm786222/ddpm-face-inpainting",
    filename="ema_weights.pt"
)

model = UNet()  
model.load_state_dict(torch.load(weights_path, map_location="cpu"))
model.eval()
```

The weights alone aren't sufficient to generate images — you also need the diffusion
schedule and sampling loop (`generate()` for unconditional generation,
`repaint_inpaint()` for inpainting), both defined in the main notebook in this
repository.



This was developed and trained on Kaggle, using the
[CelebA Kaggle dataset](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset) as
input.

## What's Next — Phase 2

Phase 1's inpainting relies entirely on RePaint's inference-time trick applied to an
unconditional model. Phase 2 extends this into a **purpose-trained** inpainting model:

- **Mask-conditioned U-Net**: a 7-channel input (noisy image + masked image + binary
  mask) so the network directly learns what consistent inpainting looks like, rather
  than having it imposed at inference time
- **Attribute conditioning**: leveraging CelebA's 40 binary face attributes (Smiling,
  Eyeglasses, Blond_Hair, and so on) to steer the content of the inpainted region
- **Classifier-free guidance**: enabling controllable strength of attribute conditioning
  at inference time, the same mechanism used in modern text-to-image diffusion models

---

## References

- Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models.*
  NeurIPS.
- Nichol, A., & Dhariwal, P. (2021). *Improved Denoising Diffusion Probabilistic Models.*
  ICML.
- Lugmayr, A., Danelljan, M., Romero, A., Yu, F., Timofte, R., & Van Gool, L. (2022).
  *RePaint: Inpainting using Denoising Diffusion Probabilistic Models.* CVPR.
- Liu, Z., Luo, P., Wang, X., & Tang, X. (2015). *Deep Learning Face Attributes in the
  Wild* (CelebA dataset). ICCV.