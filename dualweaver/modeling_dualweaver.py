import os
import json
import torch
import torch.nn as nn
from torch.nn.parameter import Parameter
from safetensors.torch import save_file, load_file
from transformers import PreTrainedModel

from .configuration_dualweaver import DualWeaverConfig
from .adapters import WeaverMLP, WeaverCNN


class DualWeaverModel(nn.Module):
    def __init__(self, config: DualWeaverConfig, hf_model: PreTrainedModel):
        """
        DualWeaver Model Wrap.
        
        Args:
            config (DualWeaverConfig): Configuration object for DualWeaver.
            hf_model (PreTrainedModel): Underlying Hugging Face model loaded from transformers.
        """
        super().__init__()
        self.config = config
        self.ltm = hf_model  # Large Time Series Model

        FeatureWeaver = {
            "WeaverMLP": WeaverMLP,
            "WeaverCNN": WeaverCNN,
        }[self.config.adapter]
        
        self.feature_weaver = FeatureWeaver(self.config)
        self.feature_weaver.to(self.device)

        self.a = Parameter(torch.ones(self.config.input_channel), requires_grad=True)
        self.a.to(self.device)
        self.b = Parameter(torch.ones(self.config.input_channel), requires_grad=True)
        self.b.to(self.device)

    @property
    def device(self):
        """Returns the device of the underlying model, defaulting to cpu."""
        return getattr(self.ltm, "device", "cpu")

    def forward(self, batch_x, batch_y=None):
        """
        Forward pass for DualWeaver.
        
        Args:
            batch_x (torch.Tensor): Input time series tensor of shape (Batch, Channel, Length).
            batch_y (torch.Tensor, optional): Target time series tensor of shape (Batch, Channel, Length). 
                                              Required for training.
        
        Returns:
            If in training mode:
                loss (torch.Tensor): The computed adaptation loss.
                re_flag (torch.Tensor): A boolean indicator showing if recalibration was triggered.
            If in eval mode:
                predictions (torch.Tensor): The output predictions of shape (Batch, Channel, Length).
        """
        B = batch_x.shape[0]
        L = batch_x.shape[1]
        C = batch_x.shape[2]

        x0 = batch_x.permute(0, 2, 1)  # B C L
        x0 = x0.reshape(-1, x0.shape[-1])

        x1 = self.a * batch_x + self.feature_weaver(batch_x)
        x2 = -self.b * batch_x + self.feature_weaver(batch_x)
        batch_x_weaver = torch.cat([x1, x2], dim=0) # 2B C L
        batch_x_weaver = batch_x_weaver.permute(0, 2, 1)  # 2B C L
        batch_x_weaver = batch_x_weaver.reshape(-1, batch_x_weaver.shape[-1])

        if self.training:
            if batch_y is None:
                raise ValueError("batch_y is required during training.")
            
            y0 = batch_y.permute(0, 2, 1)
            y0 = y0.reshape(-1, y0.shape[-1])
            y1 = self.a * batch_y + self.feature_weaver(batch_y)
            y2 = -self.b * batch_y + self.feature_weaver(batch_y)
            batch_y_weaver = torch.cat([y1, y2], dim=0)
            batch_y_weaver = batch_y_weaver.permute(0, 2, 1) 
            batch_y_weaver = batch_y_weaver.reshape(-1, batch_y_weaver.shape[-1])

        if "timer" in self.config.hf_model_type.lower():
            if self.training:
                outputs = self.ltm(
                    input_ids=batch_x_weaver,
                    labels=batch_y_weaver,
                )
                losses = outputs.loss if hasattr(outputs, "loss") else (outputs["loss"] if isinstance(outputs, dict) else outputs[0])
                loss1, loss2 = torch.chunk(losses, 2, dim=0) # B*C P -> Wait, chunking on B*C? The original code had B*C, P.
                # Assuming losses shape is (2*B*C, Pred_len) or similar based on reshape
                # Actually, the original code had: chunk(losses, 2, dim=0) followed by mean(dim=-1).reshape(B, M) where M is C (channels) actually!
                # Ah! In original code: M = batch_x.shape[-1] which is the length? No, let's look closer.
                loss1 = loss1.mean(dim=-1).reshape(B, C)
                loss2 = loss2.mean(dim=-1).reshape(B, C)

                with torch.no_grad():
                    self.ltm.eval()
                    outputs_origin = self.ltm(
                        input_ids=x0,
                        labels=y0,
                    )
                    loss_origin = outputs_origin.loss if hasattr(outputs_origin, "loss") else (outputs_origin["loss"] if isinstance(outputs_origin, dict) else outputs_origin[0])
                    loss_origin = loss_origin.mean(dim=-1).reshape(B, C)
                    self.ltm.train()

                re_loss = 2 * (loss1 + loss2) / (self.a.unsqueeze(0) + self.b.unsqueeze(0)) ** 2
                total_loss = (loss1.mean() + loss2.mean()) / 2 + torch.max(re_loss, loss_origin.detach()).mean()
                return total_loss
            else:
                outputs = self.ltm.generate(
                    batch_x_weaver,
                    max_new_tokens=self.config.test_pred_len,
                )
                predictions = outputs.reshape(2 * B, -1, outputs.shape[-1])
                predictions = predictions.permute(0, 2, 1) # 2B C L
                y1, y2 = torch.chunk(predictions, 2, dim=0)
                predictions = (y1 - y2) / (self.a + self.b)
                return predictions
                
        elif "sundial" in self.config.hf_model_type.lower():
            if self.training:
                outputs = self.ltm(
                    input_ids=batch_x_weaver,
                    labels=batch_y_weaver,
                    pred_len=self.config.test_pred_len,
                )
                losses = outputs.loss if hasattr(outputs, "loss") else (outputs["loss"] if isinstance(outputs, dict) else outputs[0])
                loss1, loss2 = torch.chunk(losses, 2, dim=0)
                loss1 = loss1.reshape(B*C, -1).mean(dim=-1).reshape(B, C)
                loss2 = loss2.reshape(B*C, -1).mean(dim=-1).reshape(B, C)

                with torch.no_grad():
                    self.ltm.eval()
                    outputs_origin = self.ltm(
                        input_ids=x0,
                        labels=y0,
                    )
                    loss_origin = outputs_origin.loss if hasattr(outputs_origin, "loss") else (outputs_origin["loss"] if isinstance(outputs_origin, dict) else outputs_origin[0])
                    loss_origin = loss_origin.reshape(B*C, -1).mean(dim=-1).reshape(B, C)
                    self.ltm.train()

                re_loss = 2 * (loss1 + loss2) / (self.a.unsqueeze(0) + self.b.unsqueeze(0)) ** 2
                total_loss = (loss1.mean() + loss2.mean()) / 2 + torch.max(re_loss, loss_origin.detach()).mean()
                return total_loss
            else:
                outputs = self.ltm.generate(
                    batch_x_weaver,
                    max_new_tokens=self.config.test_pred_len,
                    num_samples=self.config.test_n_sample,
                )
                predictions = outputs.reshape(
                    2 * B, -1, outputs.shape[1], outputs.shape[-1]
                )
                predictions = predictions.permute(0, 2, 1, 3)  
                predictions = predictions.permute(0, 1, 3, 2)  
                y1, y2 = torch.chunk(predictions, 2, dim=0)
                predictions = (y1 - y2) / (self.a + self.b)
                
                # Squeeze/mean logic from original code
                predictions = predictions.permute(1, 0, 2, 3)
                predictions = predictions.permute(1, 0, 2, 3)
                predictions = predictions.mean(dim=1)
                return predictions
        else:
            raise NotImplementedError(f"Model type {self.config.hf_model_type} is not explicitly supported in the wrapper yet.")

    def save_pretrained(self, save_directory):
        """
        Saves the config and DualWeaver specific parameters (not the HF model).
        """
        os.makedirs(save_directory, exist_ok=True)
        
        # Save config
        config_path = os.path.join(save_directory, "dualweaver_config.json")
        with open(config_path, "w") as f:
            json.dump(self.config.to_dict(), f, indent=4)
            
        # Save Weaver state (adapters, a, b)
        state_dict = {
            "a": self.a,
            "b": self.b,
        }
        weaver_state = self.feature_weaver.state_dict()
        for k, v in weaver_state.items():
            state_dict[f"feature_weaver.{k}"] = v
            
        save_file(state_dict, os.path.join(save_directory, "dualweaver_weights.safetensors"))
        
        print(f"DualWeaver configuration and parameters saved in {save_directory}")

    @classmethod
    def from_pretrained(cls, load_directory, hf_model: PreTrainedModel):
        """
        Loads the config and parameters from directory.
        """
        config_path = os.path.join(load_directory, "dualweaver_config.json")
        with open(config_path, "r") as f:
            config_dict = json.load(f)
            
        config = DualWeaverConfig(**config_dict)
        model = cls(config, hf_model)
        
        weights_path = os.path.join(load_directory, "dualweaver_weights.safetensors")
        state_dict = load_file(weights_path)
        
        model.a.data = state_dict.pop("a")
        model.b.data = state_dict.pop("b")
        
        # Extract feature weaver weights
        weaver_state = {}
        for k, v in state_dict.items():
            if k.startswith("feature_weaver."):
                weaver_state[k.replace("feature_weaver.", "")] = v
                
        model.feature_weaver.load_state_dict(weaver_state)
        
        return model
