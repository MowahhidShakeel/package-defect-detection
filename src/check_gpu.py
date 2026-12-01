"""
Checks that the GPU is actually being used, for training (PyTorch) and for
the demo window (ONNX Runtime), and says what to install if it is not.

    python -m check_gpu
"""
import sys


def main() -> None:
    ok = True
    try:
        import torch
        print(f"PyTorch {torch.__version__}")
        if torch.cuda.is_available():
            print(f"  GPU in use: {torch.cuda.get_device_name(0)} (CUDA {torch.version.cuda})")
        else:
            ok = False
            build = "a CPU-only build" if torch.version.cuda is None else f"built for CUDA {torch.version.cuda}, but no GPU was found"
            print(f"  NO GPU: this PyTorch is {build}.")
            if torch.version.cuda is None:
                print("  Fix, in this virtual environment:")
                print("      pip uninstall -y torch torchvision")
                print("      then install with the command for Windows / Pip / CUDA from https://pytorch.org/get-started/locally")
                print("  ('pip install torch' on Windows gives the CPU build, and installing other packages can pull it in again.)")
            else:
                print("  Check the NVIDIA driver: run  nvidia-smi  in a terminal.")
    except ImportError:
        ok = False
        print("PyTorch is not installed.")

    try:
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        providers = ort.get_available_providers()
        print(f"ONNX Runtime {ort.__version__} (used by the demo window on this PC)")
        if "CUDAExecutionProvider" in providers:
            print("  GPU provider available: CUDAExecutionProvider")
        else:
            ok = False
            print("  NO GPU: only the CPU package is installed. Fix:")
            print("      pip uninstall -y onnxruntime onnxruntime-gpu")
            print('      pip install "onnxruntime-gpu[cuda,cudnn]"')
    except ImportError:
        print("ONNX Runtime is not installed (only the demo window needs it).")
    print("\nAll good: the GPU will be used." if ok else "\nNot everything will run on the GPU yet; see above.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
