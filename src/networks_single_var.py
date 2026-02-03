# src/networks_single_var.py
"""
单变量版本的网络结构
用于每个气象变量独立训练的场景，输入通道数为1
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.config import CNN_FEATURE_CHANNELS, LATENT_DIM, NUM_BASE_MODELS


# --- Helper: depthwise separable conv (efficient) ---
class SepConv2d(nn.Module):
    """Depthwise separable conv: depthwise conv then 1x1 pointwise conv."""
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=kernel_size, stride=stride,
                            padding=padding, groups=in_ch, bias=bias)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=bias)
        self.bn = nn.BatchNorm2d(out_ch)
    
    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        x = self.bn(x)
        return x


class FeatureExtractorSingleVar(nn.Module):
    """
    单变量版本的特征提取器
    Input expected: (B, 1, H, W), e.g. (B, 1, 721, 1440).
    """
    def __init__(self, out_channels: int):
        super().__init__()
        in_channels = 1  # 单变量，输入通道固定为1
        self.in_channels = in_channels
        
        # 1) Patchify stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, stride=4, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # 2) Efficient downsampling blocks
        self.stage1 = nn.Sequential(
            SepConv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )
        self.stage2 = nn.Sequential(
            SepConv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )
        self.project = nn.Sequential(
            SepConv2d(256, out_channels, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )

        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        """
        x: Input tensor, expected shape (B, 1, H, W).
        returns: flattened vector (B, out_channels)
        """
        # Handle extra dimensions
        if x.dim() > 4:
            x = x.squeeze()
            while x.dim() < 4:
                x = x.unsqueeze(0)

        if x.dim() != 4:
            raise ValueError(f"Expected 4D input (B, C, H, W), got shape {x.shape}")
        if x.size(1) != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input channels, got {x.size(1)} channels")

        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.project(x)
        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)
        return x


def preprocess_input_single_var(x):
    """
    预处理单变量输入张量
    Input: (batch, hour, day, 1, lati, longi) 或其他形状
    Output: (batch, 1, lati, longi)
    """
    if x.dim() == 6:
        # 从 (batch, hour, day, 1, lati, longi) -> (batch, 1, lati, longi)
        x = x.squeeze(1).squeeze(1)  # squeeze hour and day
    elif x.dim() == 5:
        # 可能是 (batch, 1, 1, H, W) 格式
        x = x.squeeze(1)
    
    # 确保是4D
    while x.dim() < 4:
        x = x.unsqueeze(0)
    
    if x.dim() != 4:
        raise ValueError(f"Expected 4D output, got shape {x.shape}")
    
    return x


class ActorSingleVar(nn.Module):
    """单变量Actor网络: 输出softmax权重分配给各基础模型"""
    def __init__(self):
        super(ActorSingleVar, self).__init__()
        self.feature_extractor = FeatureExtractorSingleVar(CNN_FEATURE_CHANNELS)

        feature_dim = CNN_FEATURE_CHANNELS
        state_dim = feature_dim + NUM_BASE_MODELS

        self.ln1 = nn.LayerNorm(state_dim)
        self.fc1 = nn.Linear(state_dim, LATENT_DIM)
        self.ln2 = nn.LayerNorm(LATENT_DIM)
        self.fc2 = nn.Linear(LATENT_DIM, LATENT_DIM)
        self.ln3 = nn.LayerNorm(LATENT_DIM)
        self.fc3 = nn.Linear(LATENT_DIM, NUM_BASE_MODELS)

    def forward(self, weather_data, model_mses):
        """
        weather_data: (B, ..., 1, H, W) - 单变量气象数据
        model_mses: (B, NUM_BASE_MODELS)
        """
        weather_data = preprocess_input_single_var(weather_data)
        weather_features = self.feature_extractor(weather_data)
        state_representation = torch.cat([weather_features, model_mses], dim=1)

        x = F.relu(self.fc1(self.ln1(state_representation)))
        x = F.relu(self.fc2(self.ln2(x)))
        action = F.softmax(self.fc3(self.ln3(x)), dim=1)
        return action


class CriticSingleVar(nn.Module):
    """单变量Critic网络: 估计状态-动作对的Q值"""
    def __init__(self):
        super(CriticSingleVar, self).__init__()
        self.feature_extractor = FeatureExtractorSingleVar(CNN_FEATURE_CHANNELS)

        feature_dim = CNN_FEATURE_CHANNELS
        state_action_dim = feature_dim + NUM_BASE_MODELS + NUM_BASE_MODELS

        self.ln1 = nn.LayerNorm(state_action_dim)
        self.fc1 = nn.Linear(state_action_dim, LATENT_DIM)
        self.ln2 = nn.LayerNorm(LATENT_DIM)
        self.fc2 = nn.Linear(LATENT_DIM, LATENT_DIM)
        self.ln3 = nn.LayerNorm(LATENT_DIM)
        self.fc3 = nn.Linear(LATENT_DIM, 1)

    def forward(self, weather_data, model_mses, action):
        """
        weather_data: (B, ..., 1, H, W) - 单变量气象数据
        model_mses: (B, NUM_BASE_MODELS)
        action: (B, NUM_BASE_MODELS)
        """
        weather_data = preprocess_input_single_var(weather_data)
        weather_features = self.feature_extractor(weather_data)
        state_action = torch.cat([weather_features, model_mses, action], dim=1)
        x = F.relu(self.fc1(self.ln1(state_action)))
        x = F.relu(self.fc2(self.ln2(x)))
        q_value = self.fc3(self.ln3(x))
        return q_value
