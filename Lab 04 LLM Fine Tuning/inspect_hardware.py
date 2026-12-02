import platform
import torch

print(f"Platform: {platform.platform()}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        print(f"GPU {index}: {props.name}")
        print(f"  Memory: {props.total_memory / (1024**3):.2f} GiB")
else:
    print("No CUDA GPU detected; standard fine-tuning of even small LLMs may be very slow or impractical on CPU.")
