"""
DC Energy Optimization - Actor/Critic Sinir Ağları
====================================================
HARL/HAPPO mimarisine dayalı Actor-Critic model tanımları.

Mimari:
    Actor  : Durum → Aksiyon olasılık dağılımı (Categorical)
    Critic : Durum → Değer tahmini (V-function)

Her iki ağ da:
    - Fully Connected (FC) katmanlar
    - Tanh aktivasyon
    - Ortogonal ağırlık başlatma (HARL standardı)
"""

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


# ─────────────────────────────────────────────────────────────
# Yardımcı fonksiyonlar
# ─────────────────────────────────────────────────────────────

def ortogonal_init(layer: nn.Linear, gain: float = np.sqrt(2)):
    """HARL projesindeki gibi ortogonal başlatma."""
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


def build_mlp(input_dim: int, hidden_sizes: list, output_dim: int,
              output_gain: float = 0.01) -> nn.Sequential:
    """
    Tam bağlantılı MLP oluşturur.
    Son katman küçük gain ile başlatılır (stokastik politika için önerilen).
    """
    layers = []
    prev = input_dim
    for h in hidden_sizes:
        layers.append(ortogonal_init(nn.Linear(prev, h)))
        layers.append(nn.Tanh())
        prev = h
    layers.append(ortogonal_init(nn.Linear(prev, output_dim), gain=output_gain))
    return nn.Sequential(*layers)


# ─────────────────────────────────────────────────────────────
# Actor (Politika Ağı)
# ─────────────────────────────────────────────────────────────

class ActorNetwork(nn.Module):
    """
    Gözlemi alır, her aksiyon için log-olasılık üretir.
    HARL'daki StochasticPolicy ile uyumlu arayüz.
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes=(128, 128)):
        super().__init__()
        self.net = build_mlp(obs_dim, list(hidden_sizes), act_dim, output_gain=0.01)

    def forward(self, obs: torch.Tensor) -> Categorical:
        """Gözlemden Categorical dağılım döndürür."""
        logits = self.net(obs)
        return Categorical(logits=logits)

    def get_action_and_log_prob(self, obs: torch.Tensor, deterministic: bool = False):
        """
        Eğitim/çıkarım için aksiyon ve log-olasılık döndürür.
        Returns:
            action       : (batch,) int tensor
            log_prob     : (batch,) float tensor
            dist_entropy : (batch,) float tensor
        """
        dist = self.forward(obs)
        if deterministic:
            action = dist.probs.argmax(dim=-1)
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, dist.entropy()

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        """
        Verilen aksiyonların log-olasılıklarını hesapla (PPO update için).
        Returns:
            log_prob     : (batch,) float tensor
            dist_entropy : (batch,) float tensor
        """
        dist = self.forward(obs)
        log_prob = dist.log_prob(actions)
        return log_prob, dist.entropy()


# ─────────────────────────────────────────────────────────────
# Critic (Değer Ağı)
# ─────────────────────────────────────────────────────────────

class CriticNetwork(nn.Module):
    """
    Durum değeri V(s) tahmin eder.
    HARL'daki centralized critic ile uyumlu arayüz.
    """

    def __init__(self, obs_dim: int, hidden_sizes=(128, 128)):
        super().__init__()
        self.net = build_mlp(obs_dim, list(hidden_sizes), 1, output_gain=1.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Returns shape (batch, 1)."""
        return self.net(obs)


# ─────────────────────────────────────────────────────────────
# Agent: Actor + Critic birlikte
# ─────────────────────────────────────────────────────────────

class DCAgent:
    """
    Bir veri merkezi ajanı (ör: Batarya Ajanı).
    Actor ve Critic ağlarını bir arada yönetir.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_sizes=(128, 128),
        lr_actor: float = 3e-4,
        lr_critic: float = 1e-3,
        device: torch.device = torch.device("cpu"),
    ):
        self.device = device
        self.obs_dim = obs_dim
        self.act_dim = act_dim

        # Sinir ağları
        self.actor = ActorNetwork(obs_dim, act_dim, hidden_sizes).to(device)
        self.critic = CriticNetwork(obs_dim, hidden_sizes).to(device)

        # Optimizer'lar (HARL varsayılan: Adam)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr_actor, eps=1e-5)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr_critic, eps=1e-5)

    def obs_to_tensor(self, obs: np.ndarray) -> torch.Tensor:
        return torch.FloatTensor(obs).to(self.device)

    def get_action(self, obs: np.ndarray, deterministic: bool = False):
        """
        NumPy gözlemden aksiyon seç.
        Returns:
            action   : int
            log_prob : float
        """
        with torch.no_grad():
            obs_t = self.obs_to_tensor(obs).unsqueeze(0)
            action, log_prob, _ = self.actor.get_action_and_log_prob(obs_t, deterministic)
        return action.item(), log_prob.item()

    def get_value(self, obs: np.ndarray) -> float:
        """Durum değerini döndürür."""
        with torch.no_grad():
            obs_t = self.obs_to_tensor(obs).unsqueeze(0)
            value = self.critic(obs_t)
        return value.item()

    def save(self, path: str):
        """Model ağırlıklarını kaydet."""
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
        }, path)
        print(f"[Model] Kaydedildi → {path}")

    def load(self, path: str):
        """Kaydedilmiş model ağırlıklarını yükle."""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.actor.eval()
        self.critic.eval()
        print(f"[Model] Yüklendi ← {path}")

    def set_learning_rate(self, lr_actor: float = None, lr_critic: float = None):
        """
        Optimizer öğrenme oranını günceller.
        Fine-tuning için eğitimden önce çağrılır (örn. 10x küçük LR).

        Args:
            lr_actor  : Yeni actor öğrenme oranı. None → değiştirme.
            lr_critic : Yeni critic öğrenme oranı. None → değiştirme.
        """
        if lr_actor is not None:
            for group in self.actor_optimizer.param_groups:
                group["lr"] = lr_actor
        if lr_critic is not None:
            for group in self.critic_optimizer.param_groups:
                group["lr"] = lr_critic
