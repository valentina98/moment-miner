import os

__version__ = "0.1.0"

# The speech model's onnxruntime sends usage events and a device id to
# Microsoft unless this is set before it loads
# (https://github.com/microsoft/onnxruntime/blob/main/docs/Privacy.md).
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
