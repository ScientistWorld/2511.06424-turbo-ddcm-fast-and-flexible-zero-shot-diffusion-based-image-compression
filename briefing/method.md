# Paper's Method

## Key Contribution

Turbo-DDCM accelerates DDCM (Denoising Diffusion Codebook Models) by replacing its slow matching-pursuit-based noise combination with a fast closed-form thresholding algorithm, reducing the number of required diffusion steps by 95% while maintaining competitive compression quality.

## Approach

### 1. Codebook Generation
For each diffusion timestep $t$, generate a reproducible Gaussian codebook $\mathcal{C}_t = [\mathbf{z}_t^{(1)}, \ldots, \mathbf{z}_t^{(K)}]$ of $K$ unit-norm Gaussian vectors. Use a shared random seed so both encoder and decoder generate identical codebooks.

### 2. Efficient Multi-Atom Selection (Turbo-DDCM Thresholding)
At each diffusion step, compute the residual $\mathbf{r}_t = \mathbf{x}_0 - \hat{\mathbf{x}}_{0|t}$ between the original image and the denoiser's prediction. Then:
1. Compute inner products $\alpha_i = \langle \mathbf{z}_t^{(i)}, \mathbf{r}_t \rangle$ for all $K$ atoms
2. Select the top $M$ atoms by largest $|\alpha_i|$
3. Assign quantized coefficients: $\pm 1$ (sign of $\alpha_i$, for $C=1$)
4. Construct combined noise: $\mathbf{z}_t^* = \frac{\sum_{i \in \text{TopM}} \text{sign}(\alpha_i) \cdot \mathbf{z}_t^{(i)}}{\text{std}(\cdot)}$

This is a closed-form solution (O(K) + O(K log M)) compared to DDCM's matching pursuit which is O(M·2^C·K·d).

### 3. Diffusion Step
Apply the combined noise in the standard DDPM reverse step:
$\mathbf{x}_{t-1} = \boldsymbol{\mu}_t(\mathbf{x}_t) + \sigma_t \mathbf{z}_t^*$

### 4. Efficient Bit Protocol
Encode the selected $M$ indices using lexicographic ordering of $\binom{K}{M}$ combinations (not $M$ independent indices), saving ~40% bits vs DDCM's naive encoding. BPP formula:
$$\text{BPP} = \frac{(T-N-1) \cdot (\lceil \log_2 \binom{K}{M} \rceil + M \cdot C)}{\text{num\_pixels}}$$

### 5. Final DDIM Steps
At low bitrates, replace the last $N$ steps with DDIM sampling for better perceptual quality.

## Key Parameters
- $T = 20$: number of diffusion steps (vs 500-1000 in DDCM)
- $K = 16384$: codebook size
- $C = 1$: quantization bits (coefficients are $\pm 1$)
- $M$: varies 5-700 to control bitrate
- $N$: 0-5 DDIM steps at end (decreases with bitrate)

## Main Claims
- **Speed**: ~40× faster than DDCM, ~3-10× faster than DiffC; 1.5s round-trip per image
- **Quality**: Competitive with state-of-the-art zero-shot methods (PSC, DDCM, DiffC)
- **Bitrate control**: Single hyperparameter ($M$) controls bitrate with nearly constant runtime
