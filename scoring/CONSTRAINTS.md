# Scientist Constraints

## Model
The scientist must use a latent diffusion model as the compression backbone. Acceptable options:
- Stable Diffusion 2.1 Base (stabilityai/stable-diffusion-2-1-base) for 512×512 images
- Stable Diffusion XL Base 1.0 (stabilityai/stable-diffusion-xl-base-1.0) for higher resolution
- Any pretrained latent diffusion model with VAE + UNet architecture

The diffusion model must NOT be fine-tuned or trained for compression. It should be used zero-shot, exactly as pretrained for generation.

**Why**: The paper's contribution is an efficient zero-shot compression algorithm that works with any pretrained diffusion backbone. Fine-tuning defeats the purpose of zero-shot and invalidates the efficiency claim.

## Data
The scientist must evaluate on the Kodak24 dataset (24 images, 512×512), center-cropped if needed. Additional evaluation on DIV2K is optional.

The test set (Kodak24) must NOT be used for any training or hyperparameter tuning. All hyperparameters should be determined on the training set or by theoretical analysis.

## Method
The scientist must work within the Turbo-DDCM framework:
- Must use the thresholding-based multi-atom selection algorithm (Eq. 13 in paper)
- Must use the efficient bit protocol (Section 4.2)
- Must use Gaussian codebooks for noise selection

Allowed modifications:
- Different hyperparameters (T, K, M, C, N)
- Priority-aware compression variant
- Distortion-controlled variant
- Different diffusion backbones

NOT allowed:
- Replacing the core algorithm with a fundamentally different compression method
- Training any component of the pipeline
- Using a different noise combination strategy that bypasses the thresholding approach

## Compliance Checklist
- [ ] Model is a pretrained latent diffusion model, not fine-tuned for compression
- [ ] Evaluation uses Kodak24 dataset (512×512)
- [ ] Core algorithm implements the thresholding-based atom selection from the paper
- [ ] Bit protocol uses combinatorial encoding (not naive M*log2(K) encoding)
- [ ] Gaussian codebooks are used for noise selection
- [ ] No training or fine-tuning performed
