# Environment Setup and Hardware Specifications

**IMPORTANT NOTE:** The environment specifications listed in the "Development Environment" section below correspond to the setup used for **debugging and initial development** of the codebase on a macOS device. This environment is suitable for code development and debugging. For full-scale training and evaluation as reported in the paper, CUDA-enabled GPU servers were used (see "Training Environment" section).

---

## Development Environment (macOS)

**Purpose:** Code development, debugging, and initial prototyping

### Hardware Specifications

**Device:** MacBook Pro (2023)
- **Model:** MacBook Pro 14-inch, M2 Max
- **Model Identifier:** Mac14,5
- **Chip:** Apple M2 Max
  - 12-core CPU (8 performance + 4 efficiency cores)
  - GPU cores integrated in M2 Max chip
- **Memory:** 32 GB unified memory
- **Operating System:** macOS Sequoia 26.1 (Build 25B78)
- **Kernel:** Darwin 25.1.0

**Use Case:** This environment is suitable for:
- Code development and debugging
- Small-scale experiments and prototyping
- Testing model architectures
- Validating configurations

**Limitations:**
- The M2 Max chip provides both CPU and integrated GPU capabilities via Metal Performance Shaders (MPS)
- Some PyTorch operations may not be fully optimized for MPS
- Training times will be significantly longer compared to CUDA GPUs
- **Not recommended for production training** - use CUDA-enabled servers for full-scale experiments

### Software Environment

**Python Version:** 3.13.1

**Key Dependencies:**
- PyTorch 2.6.0 (with torchvision 0.21.0, torchaudio 2.6.0)
- PyTorch Lightning 2.5.0
- GPyTorch 1.14 (for Gaussian Process baselines)
- Hydra Core 1.3.2 (configuration management)
- Weights & Biases 0.19.5 (experiment tracking)

For a complete list of dependencies with exact versions, see `requirements.txt`.

## Training Environment (CUDA-enabled Server)

**Purpose:** Production training and evaluation for paper results

The paper results were produced on a Linux HPC cluster (Texas A&M HPRC, Grace)
with CUDA-enabled NVIDIA GPUs, under **Python 3.11.5** and the same pinned
package versions listed in `requirements.txt`. The toolchain modules loaded at
submission time are shown in the [Linux (HPC Clusters)](#linux-hpc-clusters)
section below; SLURM job templates are provided in `scripts/*/jobs/`.

_Users running experiments should use similar CUDA-enabled hardware for
comparable performance and results._

## Installation Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/peiman-m/SConvCNP.git
cd SConvCNP
```

### 2. Create Virtual Environment

**Using venv:**
```bash
python -m venv venv
source venv/bin/activate  # On macOS/Linux
# venv\Scripts\activate  # On Windows
```

### 3. Install Dependencies

**From requirements.txt:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Manual installation on an HPC cluster (for reference):**
```bash
module purge
module load GCCcore/13.2.0
module load Python/3.11.5
module load WebProxy/0000
module load git/2.42.0

pip install --upgrade pip
pip install torch torchvision torchaudio
pip install HiYaPyCo
pip install hydra-core --upgrade
pip install matplotlib wandb lightning gpytorch einops check_shapes
pip install pandas tqdm tables h5py psutil kagglehub
```
For exact, reproducible versions, prefer `pip install -r requirements.txt`.

## Platform-Specific Notes

### macOS (Apple Silicon)

- **MPS Backend:** PyTorch supports Metal Performance Shaders (MPS) on Apple Silicon
- **Known Issues:** Some matrix operations (e.g., matrix inverse) may not be fully compatible with MPS
- **Recommendation:** Use for development and debugging; use CUDA GPUs for final training

### Linux (HPC Clusters)

- **Module System:** On HPC clusters, load required modules before installation
- **Example (HPRC Grace):**
  ```bash
  module purge
  module load GCCcore/13.2.0
  module load Python/3.11.5
  module load WebProxy/0000
  module load git/2.42.0
  ```
- **SLURM:** Job submission scripts are provided in `scripts/*/jobs/`

---

Last updated: December 14, 2025
