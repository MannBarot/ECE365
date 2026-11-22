# Windows local Method C setup

Environment: ECE534-drone-methodC. Tested on Windows with an NVIDIA RTX 2070
(8 GB), driver 581.95, Python 3.12.16, torch 2.9.1+cu128,
torchvision 0.24.1+cu128, NumPy 2.4.1, and Transformers 5.7.0.
The Conda environment on this computer is at
E:\anaconda3\envs\ECE534-drone-methodC. This machine-specific path is not
part of the portable environment files.

## Install on another Windows computer

From the repository root, with a CUDA-capable NVIDIA driver installed:

~~~powershell
conda env create -f environment.yml
conda run -n ECE534-drone-methodC python -m pip install -r requirements-windows-cu128.lock.txt
~~~

The lock file records the packages installed for the original inference
verification. Its CUDA wheels use the official PyTorch cu128 index. The concise
requirements.txt files list direct inference dependencies. Simulator-only
extras are listed separately in autonomy/tools/requirements-dfsm.txt.

Cache only the three required Depth Anything files at the pinned revision:

~~~powershell
conda run -n ECE534-drone-methodC python -c "import json; from pathlib import Path; from huggingface_hub import snapshot_download; c=json.loads(Path('model_config.json').read_text()); snapshot_download(repo_id=c['depth_model_id'], revision=c['depth_model_revision'], allow_patterns=['config.json','model.safetensors','preprocessor_config.json'])"
~~~

Depth model: depth-anything/Depth-Anything-V2-Small-hf
Revision: 5426e4f0f36572d16453bbda7a8389317b1bef99
The cached weights are kept outside Git. The Method C epoch-59 model.pt SHA256
is 068b6de2329d73fbc5433dc51250013f8a4e98b6c8150b9b41155ff7a38ce850.

## Tests passed on this computer

From the repository root:

~~~powershell
conda run -n ECE534-drone-methodC python -B autonomy\model\smoke_test.py
conda run -n ECE534-drone-methodC python -B autonomy\model\rgb_inference_test.py --samples 30
~~~

For a fresh-process offline check after the model is cached:

~~~powershell
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
conda run -n ECE534-drone-methodC python -B autonomy\model\rgb_inference_test.py --offline --samples 5
~~~

Both smoke-test copies passed. The synthetic RGB test passed with Depth
Anything on CUDA and Method C on CPU. The offline test loaded both models.
After three warmup inferences, 30 full RGB-to-action calls averaged 19.93 ms
with p95 25.61 ms. PyTorch reported 106.2 MiB peak GPU memory allocated and
132.0 MiB peak reserved. These values exclude startup/model download and
camera, telemetry, scheduling, and control I/O.

The RGB image and goal/state in rgb_inference_test.py are explicitly synthetic.
No camera feed, real telemetry, 10 Hz scheduler, serial/PWM path, or drone
hardware interface has been integrated or validated in this setup.
