# BIPOD-RTX

**Batch image processor with Object Detection for NVIDIA RTX GPUs**

~60–80 images per second on an RTX 4060M (8GB) with RF-DETR Large + TensorRT.
Storage must be on WSL2's native Linux filesystem (not `/mnt/`) for full speed.

Part of [AI BIPOD](https://github.com/baboeska/bipod) — see the hub for the
OpenVINO, RKNN, and Raspberry Pi variants.

Please see separate readme for bipod-video-rtx.py usage and installation instructions.


Optional resize and tile and both, with custom threshold potential.

## Tiling (For High Resolution / Distant Objects)

If you are processing 1080p security footage or 4K photos, resizing the whole image down to the model's native 704x704 resolution will make distant objects disappear. 

Use `--mode tile` to process the image in native-resolution 704x704 overlapping tiles, and merge the results:

    python bipod-rtx.py -i ~/Pictures -o ~/Pictures_Sorted --mode tile

This drops throughput from ~80 img/s to ~20–40 img/s, but significantly increases the detection range and accuracy for small objects.

Tiling 1000px+ image gives 1.45x+ accuracy, at 4x+ increase in time. May be worth it for security applications.
Default RF-DETR Large model works best on 704x704. Script has line for fine tuning variable for other models ie S, M, XL

Example:

    python bipod-rtx.py -i ~/Pictures -o ~/Pictures_Sorted \
        -m ~/rfdetr_trt_model/rfdetr-large_fp16.trt --conf 0.40
    --mode resize (baseline), --mode tile --tile-threshold 0 (all tiled), --mode both --max-edge 4096


## Performance

| Platform | Model | Mode | Throughput |
|---|---|---|---|
| RTX 4060M (8GB) | RF-DETR Large + TensorRT | Resize | **60–80 img/s** |
| RTX 4060M (8GB) | RF-DETR Large + TensorRT | Tile | ~15-25 img/s |

## Requirements

- NVIDIA GPU with CUDA 12.x support
- WSL2 (Ubuntu/Debian) or native Linux or Python 3.12 Windows Native
- Python 3.10+
- Experimental: NVIDIA TensorRT version currently targets Linux/WSL environments. Advanced users may be able to run it natively on Windows with Python 3.12.
- `nvidia-smi` should show your GPU before you start
  
Python 3.12    RF-DETR 1.12.0   Transformers 5.15.1   pyDeprecate 0.14.0   Torch 2.5.1+cu121   Torchvision 0.20.1+cu121

# Setup

    ./install-bipod-rtx.sh

    source rfdetr-env/bin/activate #Activate VENV (Has to be done in active terminal for program)

    python3 bipod-rtx.py
    
#OR


## System packages

    sudo apt update && sudo apt upgrade -y

    sudo apt install python3-pycuda python3-venv -y

## Python environment

    cd ~

    python3 -m venv rfdetr-env

    source rfdetr-env/bin/activate

    pip install --upgrade pip

## Core dependencies

    pip install tqdm opencv-python av

    pip install "inference-models[trt10]"

    pip install "rfdetr[tensorrt]"
    
    pip install opencv-python-headless

    pip install supervision

    


## Pin torch to CUDA 12.1 (avoids the CUDA 13 segfault)
    pip uninstall -y torch torchvision
    pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121


Verify the stack before continuing:

    python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

    python -c "import tensorrt as trt; trt.Builder(trt.Logger(trt.Logger.WARNING)); print('TRT OK')"

    python -c "import pycuda.autoinit; print('pycuda OK')"

Expected: 2.5.1+cu121 True, TRT OK, pycuda OK.


Build the TensorRT engine (one-time)

The engine is compiled for your specific GPU. Rebuild it if you change GPUs.



    cd ~

    python - <<'EOF'

    from rfdetr import RFDETRLarge

    model = RFDETRLarge()

    engine_path = model.export(format="trt", output_dir="rfdetr_trt_model")

    print("Engine:", engine_path)

    EOF



For a faster (slightly less accurate) model, substitute RFDETRMedium or RFDETRSmall, and edit script model line.


# Usage

## Activate virtual environment; 

    source rfdetr-env/bin/activate

## Preview routing decisions, no files copied
    python bipod-rtx.py -i ~/Pictures -o ~/Pictures_Sorted  --mode both --dry-run

## Actually sort
    python bipod-rtx.py -i ~/Pictures -o ~/Pictures_Sorted  --mode both

## Point at a specific engine
    python bipod-rtx.py -i ~/Pictures -o ~/Pictures_Sorted \
    -m ~/rfdetr_trt_model/rfdetr-medium_fp16.trt  --mode both

## Keep an eye on GPU load if you like in a different terminal

     watch -n 5 nvidia-smi

At the end of a run you get a class summary and a failures.csv log in the
output directory.



##Known pitfalls


Storage location matters enormously. Keep the image library on WSL2's
native filesystem, not a Windows-mounted drive (/mnt/c/, /mnt/d/, etc.).
On a USB drive mounted through Windows, throughput drops 10–16×.

Rebuild the .engine on the machine that will run it. TensorRT engines
are GPU-specific and TensorRT-version-specific.

Pin torch to 2.5.1+cu121. Letting pip resolve inference-models[trt10]
pulls CUDA 13 wheels, which segfault against CUDA 12 system libraries.

RF-DETR expects RGB, not BGR. The script converts with
cv2.cvtColor(img, cv2.COLOR_BGR2RGB) before every predict() call.
Skipping this quietly degrades detection quality.

Dry-run first. Especially on large libraries.

License

Apache 2.0, Do good things, share and share alike.

No guarantee, work in progress.

Made with help from DeepSeek, ChatGPT, Gemma4, Copilot, Gemini, and Google Search AI. :)
