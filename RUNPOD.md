# Runpod

Use a **community RTX A5000 (24 GB)**. It is the lowest-cost Runpod option
with enough VRAM for this small PyTorch tuning job; do not pay for an A100 or
H100 here.

1. Create a Pod with the `runpod/pytorch` CUDA template and 20 GB disk.
2. Clone this repository in the Pod and install the project dependencies:

   ```bash
   git clone https://github.com/Trolleroof/amd-hackathon.git
   cd amd-hackathon
   python3 -m venv --system-site-packages .venv
   .venv/bin/pip install -r requirements.txt
   ```

3. Confirm CUDA and run the real scoring check:

   ```bash
   bash scripts/runpod_score.sh
   ```

The image supplies CUDA PyTorch. The script fails immediately if CUDA is not
visible, then saves the tuned trajectory only after real MuJoCo reports a goal.
