#!/usr/bin/env python
# src/networks_multi_var_ppo.py
"""
PPO multi-variable networks:
- Actor outputs Dirichlet concentration per variable (4 vars x 4 models)
- Critic estimates state value
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import NUM_BASE_MODELS, VARIABLES
from src.networks_multi_var import (
    EnhancedFeatureExtractor,
    preprocess_input_multi_var,
    ENHANCED_FEATURE_DIM,
    ENHANCED_LATENT_DIM,
)

NUM_VARIABLES = len(VARIABLES)
TOTAL_WEIGHTS = NUM_VARIABLES * NUM_BASE_MODELS


class PPOActorMultiVar(nn.Module):
    """PPO Actor: outputs Dirichlet concentration parameters."""

    def __init__(self, min_concentration=0.01):
        super().__init__()
        self.min_concentration = min_concentration

        self.feature_extractor = EnhancedFeatureExtractor(ENHANCED_FEATURE_DIM)

        self.mse_embed = nn.Sequential(
            nn.Linear(TOTAL_WEIGHTS, ENHANCED_LATENT_DIM),
            nn.LayerNorm(ENHANCED_LATENT_DIM),
            nn.ReLU(),
            nn.Linear(ENHANCED_LATENT_DIM, ENHANCED_LATENT_DIM),
            nn.LayerNorm(ENHANCED_LATENT_DIM),
            nn.ReLU(),
        )

        self.policy_head = nn.Sequential(
            nn.Linear(ENHANCED_FEATURE_DIM + ENHANCED_LATENT_DIM, ENHANCED_LATENT_DIM),
            nn.LayerNorm(ENHANCED_LATENT_DIM),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(ENHANCED_LATENT_DIM, TOTAL_WEIGHTS),
        )

    def forward(self, weather_data, model_mses):
        """
        weather_data: (B, ..., NUM_VARIABLES, H, W)
        model_mses: (B, TOTAL_WEIGHTS)
        return: concentration (B, NUM_VARIABLES, NUM_BASE_MODELS)
        """
        weather_data = preprocess_input_multi_var(weather_data)
        global_feat, _ = self.feature_extractor(weather_data)
        mse_feat = self.mse_embed(model_mses)

        x = torch.cat([global_feat, mse_feat], dim=1)
        logits = self.policy_head(x)
        concentration = F.softplus(logits) + self.min_concentration
        return concentration.view(-1, NUM_VARIABLES, NUM_BASE_MODELS)


class PPOValueMultiVar(nn.Module):
    """PPO Critic: estimates state value."""

    def __init__(self):
        super().__init__()

        self.feature_extractor = EnhancedFeatureExtractor(ENHANCED_FEATURE_DIM)

        self.mse_embed = nn.Sequential(
            nn.Linear(TOTAL_WEIGHTS, ENHANCED_LATENT_DIM),
            nn.LayerNorm(ENHANCED_LATENT_DIM),
            nn.ReLU(),
            nn.Linear(ENHANCED_LATENT_DIM, ENHANCED_LATENT_DIM // 2),
            nn.LayerNorm(ENHANCED_LATENT_DIM // 2),
            nn.ReLU(),
        )

        self.value_head = nn.Sequential(
            nn.Linear(ENHANCED_FEATURE_DIM + ENHANCED_LATENT_DIM // 2, ENHANCED_LATENT_DIM),
            nn.LayerNorm(ENHANCED_LATENT_DIM),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(ENHANCED_LATENT_DIM, ENHANCED_LATENT_DIM // 2),
            nn.LayerNorm(ENHANCED_LATENT_DIM // 2),
            nn.ReLU(),
            nn.Linear(ENHANCED_LATENT_DIM // 2, 1),
        )

    def forward(self, weather_data, model_mses):
        """
        weather_data: (B, ..., NUM_VARIABLES, H, W)
        model_mses: (B, TOTAL_WEIGHTS)
        return: (B, 1)
        """
        weather_data = preprocess_input_multi_var(weather_data)
        global_feat, _ = self.feature_extractor(weather_data)
        mse_feat = self.mse_embed(model_mses)

        x = torch.cat([global_feat, mse_feat], dim=1)
        return self.value_head(x)
