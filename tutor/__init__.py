import os

# onnxruntime reads this once, at import; without it every session uploads usage events.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"

# huggingface_hub reads this once, at import; without it online calls also fetch agent metadata.
os.environ["HF_HUB_OFFLINE"] = "1"
