# DDIM-GMM: Improved DDIM Sampling with Moment Matching Gaussian Mixtures

This software project accompanies the research paper, [Improved DDIM Sampling with Moment Matching Gaussian Mixtures](https://openreview.net/forum?id=CdSPjfmrQN), published in the Transactions on Machine Learning Research (TMLR).

## Overview

DDIM-GMM extends DDIM by replacing the unimodal Gaussian kernel with a multimodal Gaussian mixture kernel. The mixture parameters are constrained so that the DDIM-GMM forward marginals have the same first and second order moments as the DDPM forward marginals.

## Implementations

This repository provides two implementations of DDIM-GMM:

### 1. Stable Diffusion / Latent Diffusion Implementation

Located in `ddim_gmm_stable_diffusion/`, this is a self-contained implementation compatible with Stable Diffusion and other latent diffusion models.

**Features:**
- Self-contained implementation with minimal dependencies
- Compatible with CompVis Stable Diffusion models
- Support for conditional and unconditional generation
- Variance Upper Bound (VUB) and full covariance computation

See [`ddim_gmm_stable_diffusion/README.md`](ddim_gmm_stable_diffusion/README.md) for detailed installation and usage instructions.

### 2. HuggingFace Diffusers Implementation

Located in `ddim_gmm_diffusers/`, this is a custom scheduler for the HuggingFace Diffusers library.

**Features:**
- Drop-in replacement for DDIMScheduler
- Compatible with all Diffusers pipelines
- Easy integration with existing code
- Tested with various pretrained models

See [`ddim_gmm_diffusers/README.md`](ddim_gmm_diffusers/README.md) for detailed installation and usage instructions.

## Quick Start

### Stable Diffusion Version

```python
from ddim_gmm import DDIMSampler, GMM

# Initialize GMM parameters
gmm_params = GMM(gpu=0)
gmm_params.initialize(
    dim=3 * 64 * 64,
    n_components=16,
    n_steps=50,
    scale=1.0,
    uniform_priors=True,
    orthonormal=True,
    upper_bound_vars=True
)

# Create sampler
sampler = DDIMSampler(model=diffusion_model, gmm=True, gmm_params=gmm_params)
sampler.make_schedule(ddim_num_steps=50, ddim_eta=0.0)

# Sample
samples, _ = sampler.sample(
    steps=50,
    batch_size=4,
    shape=(3, 64, 64),
    eta=0.0
)
```

### Diffusers Version

```python
from diffusers import DDIMScheduler, UNet2DModel
from diffusers.schedulers.scheduling_ddim import GMM

# Initialize GMM
gmm_params = GMM(device='cuda')
gmm_params.initialize(
    dim=3 * 256 * 256,
    n_components=16,
    n_steps=50,
    scale=1.0,
    uniform_priors=True,
    orthonormal=True,
    upper_bound_vars=True
)

# Use with scheduler
scheduler = DDIMScheduler.from_pretrained("google/ddpm-cat-256")
scheduler.set_gmm_params(gmm_params=gmm_params)
scheduler.set_timesteps(50)
```

## Installation

### Requirements

Both implementations require:
```bash
pip install torch numpy tqdm pillow
```

For the Diffusers version, additionally install:
```bash
pip install diffusers
```

See individual implementation directories for detailed installation instructions.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{gabbur2026ddimgmm,
  title={Improved {DDIM} Sampling with Moment Matching {G}aussian Mixtures},
  author={Prasad Gabbur},
  journal={Transactions on Machine Learning Research},
  year={2026},
  url={https://openreview.net/forum?id=CdSPjfmrQN}
}
```

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Acknowledgments

This implementation incorporates code adapted from:
- [Stable Diffusion](https://github.com/CompVis/stable-diffusion) (CreativeML Open RAIL-M License)
- [HuggingFace Diffusers](https://github.com/huggingface/diffusers) (Apache 2.0 License)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines.
