# DualWeaver

DualWeaver is an official PyPI package for adapting Hugging Face Time Series Foundation Models (TSFMs) using **Synergistic Feature Weaving**. 

This package allows you to seamlessly integrate the DualWeaver methodology with any open-source pre-trained model based on the `transformers` library to significantly improve forecasting performance while preserving the original pre-trained knowledge.

## Installation

```bash
pip install dualweaver
```

Or install from source:

```bash
git clone https://github.com/yourusername/dualweaver.git
cd dualweaver
pip install -e .
```

## Quick Start

```python
import torch
from transformers import AutoConfig, AutoModelForCausalLM
from dualweaver import DualWeaverConfig, DualWeaverModel

# 1. Load an open-source TSFM from Hugging Face
hf_config = AutoConfig.from_pretrained("thuml/timer-base-seq1024")
hf_model = AutoModelForCausalLM.from_config(hf_config) # or from_pretrained

# 2. Configure DualWeaver
config = DualWeaverConfig(
    adapter="WeaverMLP", # or "WeaverCNN"
    input_channel=1,
    hf_model_type="timer"
)

# 3. Wrap with DualWeaver
model = DualWeaverModel(config, hf_model)

# 4. Train
# model.train()
# batch_x = torch.randn(32, 1, 672) # Batch, Channel, Length
# batch_y = torch.randn(32, 1, 96)
# loss, re_flag = model(batch_x, batch_y)
# loss.backward()

# 5. Inference
# model.eval()
# with torch.no_grad():
#     predictions = model(batch_x)
```

## Citation
If you find this useful or use it in your research, please consider citing the DualWeaver paper.
