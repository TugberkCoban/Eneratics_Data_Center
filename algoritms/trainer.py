"""
DC Energy Optimization - HAPPO Eğitim Döngüsü
================================================
HARL projesindeki OnPolicyHARunner ve HAPPO algoritmasından
ilham alınarak sıfırdan yazılmış eğitim pipeline'ı.

Algoritma: HAPPO (Heterogeneous-Agent PPO)
    - Her ajan sırayla güncellenir (sequential update)
    - Önceki ajanın güncellemesi importance sampling faktörü olarak
      bir sonraki ajana aktarılır (HARL yeniliği)
    - Avantaj tahmini için GAE (Generalized Advantage Estimation) kullanılır

Eğitim Akışı:
    1. Her episode: Ortamda rollout topla (n_steps adım)
    2. GAE ile avantaj hesapla
    3. mini-batch PPO güncellemesi (ppo_epochs × n_mini_batch)
    4. Kaydet ve logla
"""

import os
import time
import sys
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

try:
    from .environment import DCEnergyEnv
    from .agents import DCAgent
    from .workload_profiles import WorkloadProfile
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from algoritma.environment import DCEnergyEnv
    from algoritma.agents import DCAgent
    from algoritma.workload_profiles import WorkloadProfile


class RolloutBuffer:
    """
    On-policy rollout verisi için hafıza tamponu.
    HARL'daki ActorBuffer + CriticBuffer yapısını tek sınıfta birleştirir.
    """

    def __init__(self, n_steps: int, obs_dim: int):
        self.n_steps = n_steps
        self.obs        = np.zeros((n_steps + 1, obs_dim), dtype=np.float32)
        self.actions    = np.zeros(n_steps, dtype=np.int64)
        self.log_probs  = np.zeros(n_steps, dtype=np.float32)
        self.rewards    = np.zeros(n_steps, dtype=np.float32)
        self.values     = np.zeros(n_steps + 1, dtype=np.float32)
        self.dones      = np.zeros(n_steps, dtype=np.float32)
        self.advantages = np.zeros(n_steps, dtype=np.float32)
        self.returns    = np.zeros(n_steps, dtype=np.float32)
        self.ptr = 0

    def clear(self):
        self.ptr = 0


class HAPPOTrainer:
    """
    HAPPO tabanlı eğitim motoru.
    Tek ajan (batarya kontrolcüsü) için optimize edilmiş versiyon.
    Multi-agent yapıya genişletmek için agent_list eklenebilir.
    """

    def __init__(
        self,
        env: DCEnergyEnv,
        agent: DCAgent,
        # PPO hiper-parametreleri (HARL varsayılan değerleri)
        n_steps: int = 2048,
        ppo_epochs: int = 10,
        n_mini_batch: int = 32,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_param: float = 0.2,
        value_loss_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        # Eğitim ayarları
        total_episodes: int = 500,
        save_dir: str = "models",
        save_every: int = 50,
        # Profil havuzu: Her episode başında rastgele seçilir (domain randomization)
        # None verilirse env'in mevcut profili sabit kalır.
        profile_pool: list = None,
    ):
        self.env = env
        self.agent = agent
        self.n_steps = n_steps
        self.ppo_epochs = ppo_epochs
        self.n_mini_batch = n_mini_batch
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_param = clip_param
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.total_episodes = total_episodes
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.save_every = save_every
        self.profile_pool = profile_pool or []

        # Profil havuzu varsa normalizasyon için global maksimum oranı bir kez ayarla.
        # Bu sayede her episode farklı profil kullansa da obs.deferred_queue_norm stabil kalır.
        if self.profile_pool:
            global_max = max(p.max_flexible_ratio for p in self.profile_pool)
            self.env._max_flex_ratio = global_max

        obs_dim = env.observation_space.shape[0]
        self.buffer = RolloutBuffer(n_steps, obs_dim)

        self.device = agent.device
        self.training_log = []

        # En iyi model takibi
        self._best_reward = float("-inf")
        self._best_episode = 0

    # ──────────────────────────────────────────────────────────
    # GAE: Generalized Advantage Estimation
    # ──────────────────────────────────────────────────────────

    def _compute_gae(self):
        """
        HARL'daki compute_returns() ile aynı mantık.
        Geriye doğru GAE hesaplar ve advantages/returns doldurur.
        """
        gae = 0.0
        for t in reversed(range(self.n_steps)):
            if self.buffer.dones[t]:
                next_value = 0.0
            else:
                next_value = self.buffer.values[t + 1]
            delta = (
                self.buffer.rewards[t]
                + self.gamma * next_value * (1 - self.buffer.dones[t])
                - self.buffer.values[t]
            )
            gae = delta + self.gamma * self.gae_lambda * (1 - self.buffer.dones[t]) * gae
            self.buffer.advantages[t] = gae
            self.buffer.returns[t] = gae + self.buffer.values[t]

        # Avantajları normalize et (HARL standardı)
        adv = self.buffer.advantages
        self.buffer.advantages = (adv - adv.mean()) / (adv.std() + 1e-8)

    # ──────────────────────────────────────────────────────────
    # PPO Güncellemesi
    # ──────────────────────────────────────────────────────────

    def _ppo_update(self) -> dict:
        """
        HAPPO'nun sequential update adımı.
        Mini-batch PPO kaybı hesaplar ve ağırlıkları günceller.
        """
        obs_t      = torch.FloatTensor(self.buffer.obs[:-1]).to(self.device)
        actions_t  = torch.LongTensor(self.buffer.actions).to(self.device)
        old_lp_t   = torch.FloatTensor(self.buffer.log_probs).to(self.device)
        adv_t      = torch.FloatTensor(self.buffer.advantages).to(self.device)
        returns_t  = torch.FloatTensor(self.buffer.returns).to(self.device)

        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        n_updates = 0

        idx = np.arange(self.n_steps)

        for _ in range(self.ppo_epochs):
            np.random.shuffle(idx)
            batch_size = max(1, self.n_steps // self.n_mini_batch)

            for start in range(0, self.n_steps, batch_size):
                end = min(start + batch_size, self.n_steps)
                mb = idx[start:end]

                obs_mb     = obs_t[mb]
                act_mb     = actions_t[mb]
                old_lp_mb  = old_lp_t[mb]
                adv_mb     = adv_t[mb]
                ret_mb     = returns_t[mb]

                # ── Actor Kaybı (Clipped PPO) ──
                new_lp, entropy = self.agent.actor.evaluate_actions(obs_mb, act_mb)
                ratio = torch.exp(new_lp - old_lp_mb)

                surr1 = ratio * adv_mb
                surr2 = torch.clamp(ratio, 1 - self.clip_param, 1 + self.clip_param) * adv_mb
                actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy.mean()

                # ── Critic Kaybı (MSE) ──
                value_pred = self.agent.critic(obs_mb).squeeze(-1)
                critic_loss = self.value_loss_coef * nn.functional.mse_loss(value_pred, ret_mb)

                # ── Optimize et ──
                self.agent.actor_optimizer.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.agent.actor.parameters(), self.max_grad_norm)
                self.agent.actor_optimizer.step()

                self.agent.critic_optimizer.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.agent.critic.parameters(), self.max_grad_norm)
                self.agent.critic_optimizer.step()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy.mean().item()
                n_updates += 1

        return {
            "actor_loss": total_actor_loss / n_updates,
            "critic_loss": total_critic_loss / n_updates,
            "entropy": total_entropy / n_updates,
        }

    # ──────────────────────────────────────────────────────────
    # Rollout Toplama
    # ──────────────────────────────────────────────────────────

    def _collect_rollout(self) -> dict:
        """
        Ortamda n_steps adım yürür, buffer'ı doldurur.
        Returns: episode istatistikleri
        """
        obs, _ = self.env.reset()
        self.buffer.obs[0] = obs

        ep_rewards = []
        ep_costs = []
        ep_actions = [0, 0, 0, 0]  # [şarj, deşarj, bekle, ertele] sayısı

        done = False
        step = 0

        while step < self.n_steps:
            action, log_prob = self.agent.get_action(self.buffer.obs[step])
            value = self.agent.get_value(self.buffer.obs[step])

            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            self.buffer.actions[step]   = action
            self.buffer.log_probs[step] = log_prob
            self.buffer.rewards[step]   = reward
            self.buffer.values[step]    = value
            self.buffer.dones[step]     = float(done)

            ep_rewards.append(reward)
            ep_costs.append(info["energy_cost"])
            ep_actions[action] += 1

            step += 1

            if done:
                obs, _ = self.env.reset()
                self.buffer.obs[step] = obs
            else:
                self.buffer.obs[step] = next_obs

        # Son adımın değeri
        self.buffer.values[self.n_steps] = self.agent.get_value(self.buffer.obs[self.n_steps])

        # SLA stats
        sla_breaches = self.env.sla_breach_count
        total_deferred_hours = self.env.total_deferred_hours
        num_violations = len(self.env.sla_violations)

        return {
            "mean_reward": float(np.mean(ep_rewards)),
            "total_cost": float(np.sum(ep_costs)),
            "actions": ep_actions,
            "sla_breach_count": sla_breaches,
            "total_deferred_hours": total_deferred_hours,
            "num_violations": num_violations,
        }

    # ──────────────────────────────────────────────────────────
    # Ana Eğitim Döngüsü
    # ──────────────────────────────────────────────────────────

    def train(self) -> list:
        """
        HAPPO eğitim döngüsünü çalıştırır.
        Returns: Her episode için log kayıtları listesi.
        """
        print("=" * 60)
        print("  DC Enerji Optimizasyonu - HAPPO Eğitimi Başlıyor")
        print(f"  Toplam episode: {self.total_episodes}")
        print(f"  Her episode: {self.n_steps} adım")
        if self.profile_pool:
            names = ", ".join(p.name for p in self.profile_pool)
            print(f"  Profil havuzu: [{names}]  (her episode rastgele seçilir)")
        else:
            print(f"  Profil: {self.env.workload_profile.name}  (sabit)")
        print("=" * 60)

        start_time = time.time()

        for episode in range(1, self.total_episodes + 1):
            # 0. Profil havuzu varsa bu episode için rastgele profil seç
            if self.profile_pool:
                chosen_profile = self.profile_pool[np.random.randint(len(self.profile_pool))]
                self.env.workload_profile = chosen_profile

            # 1. Rollout topla
            rollout_stats = self._collect_rollout()

            # 2. GAE hesapla
            self._compute_gae()

            # 3. PPO güncelle
            update_stats = self._ppo_update()

            # 4. Log
            log_entry = {
                "episode": episode,
                "mean_reward": rollout_stats["mean_reward"],
                "total_cost": rollout_stats["total_cost"],
                "actor_loss": update_stats["actor_loss"],
                "critic_loss": update_stats["critic_loss"],
                "entropy": update_stats["entropy"],
                "actions_charge":    rollout_stats["actions"][0],
                "actions_discharge": rollout_stats["actions"][1],
                "actions_idle":      rollout_stats["actions"][2],
                "actions_defer":     rollout_stats["actions"][3],
                "sla_breach_count":  rollout_stats.get("sla_breach_count", 0),
                "total_deferred_hours": rollout_stats.get("total_deferred_hours", 0),
                "num_violations":    rollout_stats.get("num_violations", 0),
            }
            self.training_log.append(log_entry)

            # 5. Konsol çıktısı
            if episode % 10 == 0 or episode == 1:
                elapsed = time.time() - start_time
                best_marker = " ★" if rollout_stats["mean_reward"] > self._best_reward else ""
                print(
                    f"  Ep {episode:>4}/{self.total_episodes} │ "
                    f"Ödül: {rollout_stats['mean_reward']:+.4f} │ "
                    f"Maliyet: {rollout_stats['total_cost']:.2f}$ │ "
                    f"Actor Loss: {update_stats['actor_loss']:.4f} │ "
                    f"[{elapsed:.0f}s]{best_marker}"
                )

            # 6. En iyi modeli kaydet (reward iyileştiyse)
            if rollout_stats["mean_reward"] > self._best_reward:
                self._best_reward = rollout_stats["mean_reward"]
                self._best_episode = episode
                best_path = self.save_dir / "dc_agent_best.pt"
                self.agent.save(str(best_path))

            # 7. Periyodik snapshot
            if episode % self.save_every == 0:
                model_path = self.save_dir / f"dc_agent_ep{episode}.pt"
                self.agent.save(str(model_path))

        # Son modeli kaydet
        final_path = self.save_dir / "dc_agent_final.pt"
        self.agent.save(str(final_path))

        print("\n  Eğitim tamamlandı!")
        print(f"  En iyi model : dc_agent_best.pt  (Ep {self._best_episode}, Ödül: {self._best_reward:+.4f})")
        print(f"  Son model    : {final_path}")
        return self.training_log


if __name__ == "__main__":
    np.random.seed(42)
    n = 168
    price_data = np.random.uniform(0.10, 0.45, n)
    temp_data = np.random.uniform(10, 35, n)
    workload_data = np.random.uniform(0.2, 0.9, n)

    env = DCEnergyEnv(price_data, temp_data, workload_data)
    agent = DCAgent(obs_dim=9, act_dim=3)

    trainer = HAPPOTrainer(
        env=env,
        agent=agent,
        total_episodes=10,
        n_steps=168,
    )
    log = trainer.train()
    print(f"\nToplam {len(log)} episode tamamlandı.")
