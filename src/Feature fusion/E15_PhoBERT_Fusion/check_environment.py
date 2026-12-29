"""Environment check for E15_PhoBERT_Fusion."""

import sys
import shutil
import torch
import transformers
import sklearn
import pandas
import numpy

from config import DATA_PATH, BEST_PARAMS_PATH, HF_MODEL_ID, ROOT, load_tuned_hparams


def main():
    print("=== E15 ENVIRONMENT CHECK ===")
    print("Python:", sys.version.split()[0])
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"VRAM: {vram_gb:.2f} GB")
    print("Transformers:", transformers.__version__)
    print("Scikit-learn:", sklearn.__version__)
    print("Pandas:", pandas.__version__, "| NumPy:", numpy.__version__)
    print("Dataset exists:", DATA_PATH.exists(), f"({DATA_PATH})")
    print("Tuned hparams:", load_tuned_hparams())
    usage = shutil.disk_usage(ROOT)
    print(f"Disk free: {usage.free / (1024**3):.2f} GB")
    print("HF Model ID:", HF_MODEL_ID)


if __name__ == "__main__":
    main()
