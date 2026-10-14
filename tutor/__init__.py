import os

# onnxruntime reads this once, at import; without it every session uploads usage events.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
