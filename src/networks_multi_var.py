# src/networks_multi_var.py
"""
多变量统一权重版本的网络结构（增强版）
一个模型学习所有变量的组合权重，输出16个权重（4变量 × 4模型）

增强特性:
1. 更深的CNN特征提取器（残差块）
2. 自注意力机制（捕获变量间关系）
3. 多头注意力
4. 更大的隐藏层
5. 残差连接
6. 变量级别的专家网络（Mixture of Experts风格）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from src.config import CNN_FEATURE_CHANNELS, LATENT_DIM, NUM_BASE_MODELS, VARIABLES

NUM_VARIABLES = len(VARIABLES)  # 4个变量
TOTAL_WEIGHTS = NUM_VARIABLES * NUM_BASE_MODELS  # 16个权重

# 增强版配置
ENHANCED_FEATURE_DIM = 64  # 增加特征维度
ENHANCED_LATENT_DIM = 256  # 更大的隐藏层
NUM_ATTENTION_HEADS = 4  # 多头注意力头数
NUM_EXPERT_LAYERS = 3  # 专家网络层数


# --- Helper Modules ---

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


class ResidualBlock(nn.Module):
    """残差块，带有跳跃连接"""
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = SepConv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1)
        self.conv2 = SepConv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1)
        
        # 如果通道数或尺寸变化，需要投影
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        residual = self.shortcut(x)
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        out = self.relu(out + residual)
        return out


class MultiHeadSelfAttention(nn.Module):
    """多头自注意力机制"""
    def __init__(self, embed_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)
    
    def forward(self, x):
        """
        x: (batch, seq_len, embed_dim)
        returns: (batch, seq_len, embed_dim)
        """
        batch_size, seq_len, _ = x.shape
        
        # 投影并分头
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 注意力计算
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # 加权求和
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        
        return self.out_proj(attn_output)


class CrossVariableAttention(nn.Module):
    """跨变量注意力模块，学习变量间的关系"""
    def __init__(self, embed_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        """
        x: (batch, num_vars, embed_dim)
        """
        # Self-attention with residual
        x = x + self.self_attn(self.norm1(x))
        # FFN with residual
        x = x + self.ffn(self.norm2(x))
        return x


class VariableExpert(nn.Module):
    """变量专家网络，每个变量有专门的处理路径"""
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3):
        super().__init__()
        layers = []
        for i in range(num_layers):
            in_d = input_dim if i == 0 else hidden_dim
            out_d = output_dim if i == num_layers - 1 else hidden_dim
            layers.extend([
                nn.Linear(in_d, out_d),
                nn.LayerNorm(out_d) if i < num_layers - 1 else nn.Identity(),
                nn.ReLU() if i < num_layers - 1 else nn.Identity(),
                nn.Dropout(0.1) if i < num_layers - 1 else nn.Identity()
            ])
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x)


class EnhancedFeatureExtractor(nn.Module):
    """
    增强版特征提取器
    - 更深的网络（残差块）
    - 每个变量独立提取特征后再融合
    Input expected: (B, NUM_VARIABLES, H, W), e.g. (B, 4, 721, 1440).
    """
    def __init__(self, out_channels: int):
        super().__init__()
        self.num_variables = NUM_VARIABLES
        
        # 每个变量独立的特征提取（共享参数）
        self.var_stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=7, stride=4, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        # 残差块
        self.var_stage1 = ResidualBlock(32, 64, stride=2)
        self.var_stage2 = ResidualBlock(64, 128, stride=2)
        self.var_stage3 = ResidualBlock(128, 256, stride=2)
        
        self.var_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # 变量特征融合（将每个变量的特征投影到统一空间）
        self.var_proj = nn.Linear(256, ENHANCED_FEATURE_DIM)
        
        # 跨变量注意力（学习变量间的关系）
        self.cross_var_attn = nn.Sequential(
            CrossVariableAttention(ENHANCED_FEATURE_DIM, NUM_ATTENTION_HEADS),
            CrossVariableAttention(ENHANCED_FEATURE_DIM, NUM_ATTENTION_HEADS),
        )
        
        # 最终融合
        self.fusion = nn.Sequential(
            nn.Linear(ENHANCED_FEATURE_DIM * NUM_VARIABLES, out_channels * 2),
            nn.LayerNorm(out_channels * 2),
            nn.ReLU(),
            nn.Linear(out_channels * 2, out_channels),
            nn.LayerNorm(out_channels)
        )

    def forward(self, x):
        """
        x: Input tensor, expected shape (B, NUM_VARIABLES, H, W).
        returns: (B, out_channels), (B, NUM_VARIABLES, ENHANCED_FEATURE_DIM)
        """
        # Handle extra dimensions
        if x.dim() > 4:
            x = x.squeeze()
            while x.dim() < 4:
                x = x.unsqueeze(0)

        if x.dim() != 4:
            raise ValueError(f"Expected 4D input (B, C, H, W), got shape {x.shape}")
        
        batch_size = x.size(0)
        
        # 对每个变量独立提取特征
        var_features = []
        for var_idx in range(self.num_variables):
            var_x = x[:, var_idx:var_idx+1, :, :]  # (B, 1, H, W)
            var_x = self.var_stem(var_x)
            var_x = self.var_stage1(var_x)
            var_x = self.var_stage2(var_x)
            var_x = self.var_stage3(var_x)
            var_x = self.var_pool(var_x)
            var_x = var_x.flatten(1)  # (B, 256)
            var_x = self.var_proj(var_x)  # (B, ENHANCED_FEATURE_DIM)
            var_features.append(var_x)
        
        # Stack: (B, NUM_VARIABLES, ENHANCED_FEATURE_DIM)
        var_features = torch.stack(var_features, dim=1)
        
        # 跨变量注意力
        var_features_attn = self.cross_var_attn(var_features)
        
        # 融合所有变量特征
        fused = var_features_attn.flatten(1)  # (B, NUM_VARIABLES * ENHANCED_FEATURE_DIM)
        global_features = self.fusion(fused)  # (B, out_channels)
        
        return global_features, var_features_attn


def preprocess_input_multi_var(x):
    """
    预处理多变量输入张量
    Input: (batch, hour, day, NUM_VARIABLES, lati, longi) 或其他形状
    Output: (batch, NUM_VARIABLES, lati, longi)
    """
    if x.dim() == 6:
        x = x.squeeze(1).squeeze(1)
    elif x.dim() == 5:
        x = x.squeeze(1)
    
    while x.dim() < 4:
        x = x.unsqueeze(0)
    
    if x.dim() != 4:
        raise ValueError(f"Expected 4D output, got shape {x.shape}")
    
    return x


class ActorMultiVar(nn.Module):
    """
    增强版多变量统一Actor网络
    
    特性:
    1. 深度残差CNN提取气象特征
    2. 跨变量注意力学习变量间关系
    3. 变量级专家网络生成每个变量的权重
    4. 全局-局部双路径架构
    
    输出: 16个权重 (4变量 × 4模型)
    """
    def __init__(self):
        super(ActorMultiVar, self).__init__()
        
        # 增强版特征提取器
        self.feature_extractor = EnhancedFeatureExtractor(ENHANCED_FEATURE_DIM)
        
        # MSE嵌入层（将每个MSE值嵌入到更高维空间）
        self.mse_embed = nn.Sequential(
            nn.Linear(TOTAL_WEIGHTS, ENHANCED_LATENT_DIM),
            nn.LayerNorm(ENHANCED_LATENT_DIM),
            nn.ReLU(),
            nn.Linear(ENHANCED_LATENT_DIM, ENHANCED_LATENT_DIM),
            nn.LayerNorm(ENHANCED_LATENT_DIM),
            nn.ReLU()
        )
        
        # 全局路径：融合气象特征和MSE
        global_input_dim = ENHANCED_FEATURE_DIM + ENHANCED_LATENT_DIM
        self.global_path = nn.Sequential(
            nn.Linear(global_input_dim, ENHANCED_LATENT_DIM),
            nn.LayerNorm(ENHANCED_LATENT_DIM),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(ENHANCED_LATENT_DIM, ENHANCED_LATENT_DIM),
            nn.LayerNorm(ENHANCED_LATENT_DIM),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        
        # 变量级专家网络（每个变量一个专家）
        # 输入：变量特征 + 该变量的MSE + 全局上下文
        expert_input_dim = ENHANCED_FEATURE_DIM + NUM_BASE_MODELS + ENHANCED_LATENT_DIM
        self.var_experts = nn.ModuleList([
            VariableExpert(expert_input_dim, ENHANCED_LATENT_DIM, NUM_BASE_MODELS, NUM_EXPERT_LAYERS)
            for _ in range(NUM_VARIABLES)
        ])
        
        # 门控网络（决定专家和全局输出的融合权重）
        self.gate = nn.Sequential(
            nn.Linear(global_input_dim, NUM_VARIABLES),
            nn.Sigmoid()
        )
        
        # 全局权重头（作为备选）
        self.global_head = nn.Sequential(
            nn.Linear(ENHANCED_LATENT_DIM, ENHANCED_LATENT_DIM // 2),
            nn.ReLU(),
            nn.Linear(ENHANCED_LATENT_DIM // 2, TOTAL_WEIGHTS)
        )

    def forward(self, weather_data, model_mses):
        """
        weather_data: (B, ..., NUM_VARIABLES, H, W) - 多变量气象数据
        model_mses: (B, TOTAL_WEIGHTS) - 16个MSE值
        
        返回: (B, TOTAL_WEIGHTS) - 16个权重
        """
        weather_data = preprocess_input_multi_var(weather_data)
        batch_size = weather_data.size(0)
        
        # 提取气象特征
        global_weather_feat, var_features = self.feature_extractor(weather_data)
        # global_weather_feat: (B, ENHANCED_FEATURE_DIM)
        # var_features: (B, NUM_VARIABLES, ENHANCED_FEATURE_DIM)
        
        # MSE嵌入
        mse_embed = self.mse_embed(model_mses)  # (B, ENHANCED_LATENT_DIM)
        
        # 全局路径
        global_input = torch.cat([global_weather_feat, mse_embed], dim=1)
        global_context = self.global_path(global_input)  # (B, ENHANCED_LATENT_DIM)
        
        # 计算门控权重
        gate_weights = self.gate(global_input)  # (B, NUM_VARIABLES)
        
        # 变量级专家输出
        expert_outputs = []
        for var_idx in range(NUM_VARIABLES):
            # 提取该变量的特征
            var_feat = var_features[:, var_idx, :]  # (B, ENHANCED_FEATURE_DIM)
            
            # 提取该变量的MSE
            var_mse = model_mses[:, var_idx * NUM_BASE_MODELS:(var_idx + 1) * NUM_BASE_MODELS]  # (B, NUM_BASE_MODELS)
            
            # 拼接输入
            expert_input = torch.cat([var_feat, var_mse, global_context], dim=1)
            
            # 专家输出
            expert_out = self.var_experts[var_idx](expert_input)  # (B, NUM_BASE_MODELS)
            expert_outputs.append(expert_out)
        
        expert_outputs = torch.stack(expert_outputs, dim=1)  # (B, NUM_VARIABLES, NUM_BASE_MODELS)
        
        # 全局头输出
        global_weights = self.global_head(global_context)  # (B, TOTAL_WEIGHTS)
        global_weights = global_weights.view(batch_size, NUM_VARIABLES, NUM_BASE_MODELS)
        
        # 门控融合
        gate_weights = gate_weights.unsqueeze(2)  # (B, NUM_VARIABLES, 1)
        fused_weights = gate_weights * expert_outputs + (1 - gate_weights) * global_weights
        
        # Softmax归一化（每个变量独立）
        normalized_weights = F.softmax(fused_weights, dim=2)  # (B, NUM_VARIABLES, NUM_BASE_MODELS)
        
        # 展平
        action = normalized_weights.view(batch_size, TOTAL_WEIGHTS)
        return action


class CriticMultiVar(nn.Module):
    """
    增强版多变量统一Critic网络
    估计状态-动作对的Q值
    """
    def __init__(self):
        super(CriticMultiVar, self).__init__()
        
        # 增强版特征提取器
        self.feature_extractor = EnhancedFeatureExtractor(ENHANCED_FEATURE_DIM)
        
        # MSE嵌入层
        self.mse_embed = nn.Sequential(
            nn.Linear(TOTAL_WEIGHTS, ENHANCED_LATENT_DIM),
            nn.LayerNorm(ENHANCED_LATENT_DIM),
            nn.ReLU(),
            nn.Linear(ENHANCED_LATENT_DIM, ENHANCED_LATENT_DIM // 2),
            nn.LayerNorm(ENHANCED_LATENT_DIM // 2),
            nn.ReLU()
        )
        
        # Action嵌入层
        self.action_embed = nn.Sequential(
            nn.Linear(TOTAL_WEIGHTS, ENHANCED_LATENT_DIM),
            nn.LayerNorm(ENHANCED_LATENT_DIM),
            nn.ReLU(),
            nn.Linear(ENHANCED_LATENT_DIM, ENHANCED_LATENT_DIM // 2),
            nn.LayerNorm(ENHANCED_LATENT_DIM // 2),
            nn.ReLU()
        )
        
        # Q值估计网络
        # 输入：气象特征 + MSE嵌入 + Action嵌入
        q_input_dim = ENHANCED_FEATURE_DIM + ENHANCED_LATENT_DIM // 2 + ENHANCED_LATENT_DIM // 2
        
        self.q_net = nn.Sequential(
            nn.Linear(q_input_dim, ENHANCED_LATENT_DIM),
            nn.LayerNorm(ENHANCED_LATENT_DIM),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(ENHANCED_LATENT_DIM, ENHANCED_LATENT_DIM),
            nn.LayerNorm(ENHANCED_LATENT_DIM),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(ENHANCED_LATENT_DIM, ENHANCED_LATENT_DIM // 2),
            nn.LayerNorm(ENHANCED_LATENT_DIM // 2),
            nn.ReLU(),
            nn.Linear(ENHANCED_LATENT_DIM // 2, 1)
        )

    def forward(self, weather_data, model_mses, action):
        """
        weather_data: (B, ..., NUM_VARIABLES, H, W) - 多变量气象数据
        model_mses: (B, TOTAL_WEIGHTS) - 16个MSE值
        action: (B, TOTAL_WEIGHTS) - 16个权重
        """
        weather_data = preprocess_input_multi_var(weather_data)
        
        # 提取气象特征（只用全局特征）
        global_weather_feat, _ = self.feature_extractor(weather_data)
        
        # MSE和Action嵌入
        mse_embed = self.mse_embed(model_mses)
        action_embed = self.action_embed(action)
        
        # 拼接所有特征
        q_input = torch.cat([global_weather_feat, mse_embed, action_embed], dim=1)
        
        # Q值估计
        q_value = self.q_net(q_input)
        return q_value
