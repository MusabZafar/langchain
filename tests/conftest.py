"""Offline test defaults. Do not load credentials from developer machines."""

import os

for key in list(os.environ):
    if key.endswith("_API_KEY") or key in {"HF_TOKEN", "ASTRA_DB_APPLICATION_TOKEN"}:
        os.environ.pop(key)
os.environ.update(
    PYTHON_DOTENV_DISABLED="1",
    LANGSMITH_TRACING="false",
    HF_HUB_OFFLINE="1",
    GRADIO_ANALYTICS_ENABLED="False",
    ANONYMIZED_TELEMETRY="False",
)
