import torch
import torch.nn as nn
from transformers import AutoTokenizer, MambaForCausalLM
from model.vmamba import VSSM
from mamba_ssm import Mamba



class MambaTextEncoder(nn.Module):
    def __init__(self, model_name="/home/weiguanzhao/mamba/mamba-130m-hf", num_layers=4):
        super().__init__()
        self.num_layers = num_layers
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = MambaForCausalLM.from_pretrained(model_name)

        # backbone 主体
        self.layers = self.model.backbone.layers[:num_layers]
        self.embeddings = self.model.backbone.embeddings  # 改成 embeddings

    # def forward(self, texts, pooling="mean"):
    def forward(self, inputs):
        """
        texts: list[str] 或 str
        pooling: "mean" / "cls" / None
        """
        # if isinstance(texts, str):
        #     texts = [texts]

        # inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)

        # embedding
        hidden_states = self.embeddings(inputs)

        # 前 num_layers 层
        for layer in self.layers:
            hidden_states = layer(hidden_states)  # (batch, seq_len, hidden_dim)

        # print(hidden_states.shape)

        # pooling 得到句向量
        # if pooling == "mean":
        #     mask = inputs["attention_mask"].unsqueeze(-1)
        #     hidden_states = (hidden_states * mask).sum(1) / mask.sum(1)
        # elif pooling == "cls":
        #     hidden_states = hidden_states[:, 0, :]  # 取第一个 token

        return hidden_states  # (batch, seq_len, hidden_dim)



class VMambaTiny(nn.Module):
    def __init__(self,
                 pretrained=True,
                 channel_first=True,
                 weight_path="/home/weiguanzhao/mamba/VMamba/vssm1_tiny_0230s_ckpt_epoch_264.pth",
                 num_classes=1000,
                 **kwargs):
        """
        VMamba Tiny 封装类，继承 nn.Module
        """
        super().__init__()

        self.model = VSSM(
            depths=[2, 2, 8, 2], dims=96, drop_path_rate=0.2,
            patch_size=4, in_chans=3, num_classes=num_classes,
            ssm_d_state=1, ssm_ratio=1.0, ssm_dt_rank="auto", ssm_act_layer="silu",
            ssm_conv=3, ssm_conv_bias=False, ssm_drop_rate=0.0,
            ssm_init="v0", forward_type="v05_noz",
            mlp_ratio=4.0, mlp_act_layer="gelu", mlp_drop_rate=0.0, gmlp=False,
            patch_norm=True, norm_layer=("ln2d" if channel_first else "ln"),
            downsample_version="v3", patchembed_version="v2",
            use_checkpoint=False, posembed=False, imgsize=224,
            **kwargs
        )

        if pretrained and weight_path is not None:
            self.load_weights(weight_path)

    def load_weights(self, weight_path: str):
        """加载预训练权重"""
        state_dict = torch.load(weight_path, map_location="cpu")
        if "model" in state_dict:
            state_dict = state_dict["model"]
        else:
            state_dict = state_dict
        self.model.load_state_dict(state_dict, strict=False)

        return self

    def forward(self, x: torch.Tensor):
        """前向传播"""
        x = self.model.patch_embed(x)
        if self.model.pos_embed is not None:
            pos_embed = self.model.pos_embed.permute(0, 2, 3, 1) if not self.model.channel_first else self.model.pos_embed
            x = x + pos_embed
        for layer in self.model.layers:
            x = layer(x)

        x = x.flatten(2)
        x = x.transpose(1, 2) # [batch, seq_len, hidden_dim]
        return x


class HMSS(nn.Module):
    def __init__(self,
                 dim: int = 768,
                 pretrained=True,
                 channel_first=True,
                 use_cached=False,
                 ):
        super().__init__()
        self.model = Mamba(
            # This module uses roughly 3 * expand * d_model^2 parameters
            d_model=dim,  # Model dimension d_model
            d_state=16,  # SSM state expansion factor
            d_conv=4,  # Local convolution width
            expand=2,  # Block expansion factor
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)



class MambaBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.mamba_text = MambaTextEncoder()
        self.mamba_visual = VMambaTiny()
        self.hmss = HMSS()


    def forward(self, image, text):
        mamba_img_feature = self.mamba_visual(image)
        mamba_text_feature = self.mamba_text(text)

        mamba_cat_features = torch.cat([mamba_img_feature, mamba_text_feature], dim=1)
        mamba_features = self.hmss(mamba_cat_features)
        return mamba_features




