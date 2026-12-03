"""PyTorch neural architectures for Speech-Only and Multimodal SarcasToneNet."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpeechProsodyMLP(nn.Module):
    """Unimodal speech-prosody classifier baseline."""

    def __init__(self, in_dim: int, hidden_dim: int = 48, dropout: float = 0.20) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x_audio: torch.Tensor) -> torch.Tensor:
        return self.net(x_audio).squeeze(-1)


class SarcasToneNet(nn.Module):
    """Dual-branch Cross-Modal Mismatch Network for Multimodal Sarcasm Detection.

    Models textual semantics, speech prosody, and explicit cross-modal
    sentiment-prosody contradiction with gated modality attribution.
    """

    def __init__(
        self,
        text_dim: int,
        audio_dim: int,
        affect_dim: int = 4,
        proj_dim: int = 32,
        dropout: float = 0.22,
    ) -> None:
        super().__init__()
        self.text_encoder = nn.Sequential(
            nn.Linear(text_dim, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )
        self.audio_encoder = nn.Sequential(
            nn.Linear(audio_dim, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )

        # Auxiliary valence heads to ground latent disagreement
        self.text_valence_head = nn.Linear(proj_dim, 1)
        self.audio_valence_head = nn.Linear(proj_dim, 1)

        # Modality attention gate over [h_T, h_A, |h_T - h_A|, affect_pair]
        gate_in = proj_dim * 3 + affect_dim
        self.modality_gate = nn.Sequential(
            nn.Linear(gate_in, 24),
            nn.GELU(),
            nn.Linear(24, 2),
        )

        # Fusion classifier over [gated_T, gated_A, |h_T - h_A|, h_T * h_A, mismatch_scalars, affect_pair]
        fusion_in = proj_dim * 4 + 3 + affect_dim
        self.fusion_head = nn.Sequential(
            nn.Linear(fusion_in, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(48, 24),
            nn.GELU(),
            nn.Linear(24, 1),
        )

    def forward(
        self,
        x_text: torch.Tensor,
        x_audio: torch.Tensor,
        affect_pair: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        h_t = self.text_encoder(x_text)
        h_a = self.audio_encoder(x_audio)

        v_t_pred = torch.tanh(self.text_valence_head(h_t)).squeeze(-1)
        v_a_pred = torch.tanh(self.audio_valence_head(h_a)).squeeze(-1)

        diff = torch.abs(h_t - h_a)
        prod = h_t * h_a

        # Explicit cross-modal contradiction scalars
        learned_contradiction = F.relu(v_t_pred * (-v_a_pred)).unsqueeze(-1)
        surface_contradiction = F.relu(affect_pair[:, 0] * (-affect_pair[:, 1])).unsqueeze(-1)
        cos_dissonance = (1.0 - F.cosine_similarity(h_t, h_a, dim=-1)).unsqueeze(-1)

        gate_logits = self.modality_gate(torch.cat([h_t, h_a, diff, affect_pair], dim=-1))
        alpha = F.softmax(gate_logits, dim=-1)  # (B, 2) -> [w_text, w_speech]

        gated_t = h_t * (0.5 + alpha[:, 0:1])
        gated_a = h_a * (0.5 + alpha[:, 1:2])

        fused = torch.cat(
            [
                gated_t,
                gated_a,
                diff,
                prod,
                learned_contradiction,
                surface_contradiction,
                cos_dissonance,
                affect_pair,
            ],
            dim=-1,
        )
        logits = self.fusion_head(fused).squeeze(-1)

        return {
            "logits": logits,
            "v_t_pred": v_t_pred,
            "v_a_pred": v_a_pred,
            "alpha": alpha,
            "learned_contradiction": learned_contradiction.squeeze(-1),
            "surface_contradiction": surface_contradiction.squeeze(-1),
            "cos_dissonance": cos_dissonance.squeeze(-1),
        }
