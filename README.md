# HmAI MAGI-2 for ComfyUI

**Alpha, very experimental.** Expect bugs and changes.

<a href="https://get.runpod.io/comfyui-all-in-one"><img src="https://raw.githubusercontent.com/Hearmeman24/Magi2-ComfyUI-HmAI/main/assets/deploy-on-runpod.png" alt="Deploy on Runpod" height="48"></a>

On Runpod, open port 3000 and install the **MAGI-2 (alpha)** tile. Pick an RTX PRO 6000 with about 256 GB of RAM.

Runs [MAGI-2](https://huggingface.co/sand-ai/MAGI-2), Sand AI's 482B audio-video model, on one 96 GB GPU, with custom kernels and a loader that keeps the experts in RAM.

> **Non-commercial use only.** This pack is modified from MAGI-2 and is released under the [MAGI Model Community License v1.0](LICENSE), including its Acceptable Use Policy. The model files have the same license.

![Leopard clip, 848 x 480, 16 steps, made with this pack](https://raw.githubusercontent.com/Hearmeman24/Magi2-ComfyUI-HmAI/main/assets/leopard.webp)

## Speed

RTX PRO 6000 Blackwell (96 GB), INT4-ConvRot, 848 x 480, 5 s at 12.5 fps, inside ComfyUI:

| | Seconds per step |
| --- | ---: |
| ComfyUI-MAGI2Wrapper + PRO 6000 patch + SageAttention | 13.7 |
| **This pack** | **6.0** |

A full 16-step clip took 104 s with the weights already in RAM and 186 s in a fresh ComfyUI. Sampling peaked at 23 GB of VRAM and kept 219 GiB of weights in RAM (tested in a container with 264 GiB).

## Install

Tested on Linux with Python 3.12, PyTorch 2.11 (CUDA 13.0) and Triton 3.6. Windows is not tested. From the `ComfyUI` folder:

```bash
git clone https://github.com/Hearmeman24/Magi2-ComfyUI-HmAI custom_nodes/Magi2-ComfyUI-HmAI
python -m pip install -r custom_nodes/Magi2-ComfyUI-HmAI/requirements.txt
python custom_nodes/Magi2-ComfyUI-HmAI/download.py
```

`download.py` fetches about 305 GB into `models/magi2` (`--dry-run` shows the sizes).

SageAttention is optional but faster. It needs the CUDA toolkit (`nvcc`); `12.0` is for RTX PRO 6000 and RTX 50 cards:

```bash
git clone https://github.com/thu-ml/SageAttention && cd SageAttention
TORCH_CUDA_ARCH_LIST="12.0" python -m pip install --no-build-isolation --no-deps .
```

Restart ComfyUI and open a workflow from [`example_workflows`](example_workflows): text to video or image to video, both 480p. The first step of a session is slow because the weights are read from disk.

## Tested model files

| File | In `models/magi2/` |
| --- | --- |
| [MAGI-2 INT4-ConvRot](https://huggingface.co/mesmertech/MAGI-2-INT4-ConvRot) | `MAGI-2-INT4-ConvRot/` |
| [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) (BF16 text encoder) | `text_encoder/` |
| [MAGI-2 TurboVAED](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) (video decoder) | `turbo_vae/` |
| [EAR VAE](https://huggingface.co/earlab/EAR_VAE) (audio decoder) | `ear_vae.pyt` |
| [Wan 2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) (first frame, references) | `Wan2.2_VAE.pth` |

## Limits

- **Known problem:** with a first frame or reference images, the last few frames can jump to that image and look burnt. Cut them off for now.
- Only the INT4-ConvRot weights are supported.
- Plan for about 256 GB of RAM or more. What does not fit in RAM or VRAM is read from disk at every step, which is slower (not measured).
- The weights stay in RAM between clips. ComfyUI's **Unload Models** button releases them, and so does turning off `keep_in_ram` in **Load Model**, after each clip.
- Memory settings are automatic. `vram_gb` and `ram_gb` in **Load Model** override them.

## Credits

[Sand AI](https://github.com/SandAI-org/MAGI-2) (MAGI-2), [mesmerlord](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) (the wrapper this backend comes from, and the INT4 weights), [hibalos](https://github.com/hibalos/magi2-single-gpu-bench) (PRO 6000 patch), [SageAttention](https://github.com/thu-ml/SageAttention). Third-party code is listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
