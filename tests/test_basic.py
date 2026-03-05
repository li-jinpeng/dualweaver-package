import os
import torch
import torch.nn as nn
from transformers import PreTrainedModel, PretrainedConfig

from dualweaver import DualWeaverConfig, DualWeaverModel

# A dummy HF model for testing since we might not have internet or a real TSFM handy
class DummyConfig(PretrainedConfig):
    model_type = "timer"

class DummyLTM(PreTrainedModel):
    config_class = DummyConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.linear = nn.Linear(96, 96) # Dummy
        
    def forward(self, input_ids, labels=None, **kwargs):
        # input_ids: B L C
        B, L = input_ids.shape
        loss = torch.tensor([[0.5] * 96] * B, requires_grad=True) # shape B*C, P
        return {"loss": loss}
        
    def generate(self, input_ids, max_new_tokens=96, **kwargs):
        B, L = input_ids.shape
        return torch.zeros(B, max_new_tokens)

def test_dualweaver():
    print("Testing DualWeaver initialization...")
    config = DummyConfig()
    hf_model = DummyLTM(config)
    
    dw_config = DualWeaverConfig(
        adapter="WeaverMLP",
        input_channel=2,
        hf_model_type="timer",
        test_pred_len=96
    )
    
    model = DualWeaverModel(dw_config, hf_model)
    
    # Test Forward Training
    print("Testing forward pass (training)...")
    model.train()
    batch_x = torch.randn(8, 672, 2) # B, C, L
    batch_y = torch.randn(8, 96, 2)  # B, C, P
    
    loss = model(batch_x, batch_y)
    print(f"Loss: {loss.item()}")
    
    # Test Forward Inference
    print("Testing forward pass (inference)...")
    model.eval()
    with torch.no_grad():
        preds = model(batch_x)
    print(f"Predictions shape: {preds.shape}")
    assert preds.shape == (8, 96, 2)
    
    # Test Save and Load
    print("Testing save and load...")
    save_dir = "test_save_dw"
    model.save_pretrained(save_dir)
    
    loaded_model = DualWeaverModel.from_pretrained(save_dir, hf_model)
    assert torch.allclose(model.a, loaded_model.a)
    assert torch.allclose(model.b, loaded_model.b)
    print("Save and Load successful!")
    
    import shutil
    shutil.rmtree(save_dir)

if __name__ == "__main__":
    test_dualweaver()
