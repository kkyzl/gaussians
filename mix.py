import torch
from torch.distributions import (
    MultivariateNormal,
    Categorical,
    MixtureSameFamily,
)

# ================== 全域設定 ==================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32


# ================== Geometric mean sampler: π_λ ∝ P^λ Q^(1-λ) ==================

class GeometricMeanSampler:
    """
    給定兩個 torch.distributions.Distribution:
        P, Q（event_shape = (2,)）
    定義幾何平均分佈：
        π_λ(x) ∝ P(x)^λ Q(x)^(1-λ)
    用簡單的獨立 Metropolis–Hastings 從 π_λ 採樣。
    """

    def __init__(self, P, Q, lam=0.5, alpha=0.5, mcmc_steps=5):
        """
        P, Q: 任意有 .sample, .log_prob 的分佈（這裡會用 MixtureSameFamily）
        lam: λ ∈ (0,1)
        alpha: proposal R = alpha * P + (1-alpha) * Q
        mcmc_steps: 每個樣本做幾步 MH
        """
        self.P = P
        self.Q = Q
        self.lam = float(lam)
        self.alpha = float(alpha)
        self.mcmc_steps = int(mcmc_steps)
        self.device = self._get_device_from_dist(P)

    def _get_device_from_dist(self, dist):
        # 嘗試從 dist 的參數抓出 device
        if hasattr(dist, "component_distribution") and hasattr(
            dist.component_distribution, "loc"
        ):
            return dist.component_distribution.loc.device
        if hasattr(dist, "loc"):
            return dist.loc.device
        return torch.device("cpu")

    def _log_target_unnorm(self, x):
        # log π̃_λ(x) = λ log P(x) + (1-λ) log Q(x)
        logP = self.P.log_prob(x)
        logQ = self.Q.log_prob(x)
        return self.lam * logP + (1.0 - self.lam) * logQ

    def _log_R(self, x):
        # proposal R = α P + (1-α) Q 的 log density
        logP = self.P.log_prob(x)
        logQ = self.Q.log_prob(x)
        log_a = torch.log(torch.tensor(self.alpha, device=self.device, dtype=DTYPE))
        log_1ma = torch.log(
            torch.tensor(1.0 - self.alpha, device=self.device, dtype=DTYPE)
        )
        stacked = torch.stack([log_a + logP, log_1ma + logQ], dim=0)
        return torch.logsumexp(stacked, dim=0)

    def _sample_from_R(self, n_samples: int):
        """
        從 proposal R 抽樣：
        先丟 Bernoulli(alpha) 決定 P 或 Q，再從 P/Q 抽。
        """
        bern = torch.bernoulli(
            torch.full(
                (n_samples,),
                self.alpha,
                device=self.device,
                dtype=DTYPE,
            )
        )
        D = self.P.event_shape[-1]
        x = torch.empty((n_samples, D), device=self.device, dtype=DTYPE)

        mask_P = bern == 1
        mask_Q = ~mask_P
        nP = mask_P.sum().item()
        nQ = mask_Q.sum().item()

        if nP > 0:
            x_P = self.P.sample((nP,))  # (nP, D)
            x[mask_P] = x_P.to(self.device)
        if nQ > 0:
            x_Q = self.Q.sample((nQ,))  # (nQ, D)
            x[mask_Q] = x_Q.to(self.device)

        return x

    def sample(self, n_samples: int):
        """
        回傳 shape = (n_samples, 2) 的樣本，近似來自 π_λ。
        """
        n_samples = int(n_samples)

        # 初始從 R 抽
        x = self._sample_from_R(n_samples)
        log_t = self._log_target_unnorm(x)
        log_R = self._log_R(x)

        for _ in range(self.mcmc_steps):
            x_prop = self._sample_from_R(n_samples)
            log_t_prop = self._log_target_unnorm(x_prop)
            log_R_prop = self._log_R(x_prop)

            # log a = [log π̃(x') - log R(x')] - [log π̃(x) - log R(x)]
            log_a = (log_t_prop - log_R_prop) - (log_t - log_R)
            log_u = torch.log(torch.rand_like(log_a))

            accept = log_u < log_a

            x[accept] = x_prop[accept]
            log_t[accept] = log_t_prop[accept]
            log_R[accept] = log_R_prop[accept]

        return x.detach()


# ================== 幫助函數：建 MixtureSameFamily ==================

def make_gaussian_mixture(means, sigma, weights=None):
    """
    means: tensor (K, 2)
    sigma: float（各 component 共享 isotropic covariance）
    weights: (K,)，若為 None 則均等
    回傳: MixtureSameFamily instance
    """
    means = means.to(device=device, dtype=DTYPE)
    K = means.shape[0]
    cov = (sigma**2) * torch.eye(2, device=device, dtype=DTYPE).expand(K, 2, 2)

    if weights is None:
        weights = torch.ones(K, device=device, dtype=DTYPE)
    weights = weights / weights.sum()

    component_dist = MultivariateNormal(loc=means, covariance_matrix=cov)
    mixture_dist = Categorical(probs=weights)

    mix = MixtureSameFamily(
        mixture_distribution=mixture_dist,
        component_distribution=component_dist,
    )
    return mix


# ================== 幾何結構：Spiral / Rings / Grid / Moons / Line ==================

def spiral_means(
    K=16,
    t_min=1.5,
    t_max=5.5,
    radius_scale=0.5,
    center=(0.0, 0.0),
):
    t = torch.linspace(t_min, t_max, K, device=device, dtype=DTYPE)
    r = radius_scale * t
    cx, cy = center
    x = r * torch.cos(t) + cx
    y = r * torch.sin(t) + cy
    means = torch.stack([x, y], dim=1)  # (K,2)
    return means


def rings_means(
    radii=(2.0, 4.0, 6.0),
    M_per_ring=12,
    center=(0.0, 0.0),
):
    cx, cy = center
    means = []
    for r in radii:
        thetas = torch.linspace(
            0,
            2 * torch.pi,
            M_per_ring + 1,
            device=device,
            dtype=DTYPE,
        )[:-1]
        xs = r * torch.cos(thetas) + cx
        ys = r * torch.sin(thetas) + cy
        means.append(torch.stack([xs, ys], dim=1))  # (M_per_ring,2)
    means = torch.cat(means, dim=0)  # (K,2)
    return means


def grid_means(
    xs=(-4, -2, 0, 2, 4),
    ys=(-4, -2, 0, 2, 4),
):
    xs = torch.tensor(xs, device=device, dtype=DTYPE)
    ys = torch.tensor(ys, device=device, dtype=DTYPE)
    X, Y = torch.meshgrid(xs, ys, indexing="xy")
    means = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)  # (K,2)
    return means


def two_moons_means(K_per_moon=16):
    t = torch.linspace(0, torch.pi, K_per_moon, device=device, dtype=DTYPE)

    # Moon 1
    x1 = torch.cos(t)
    y1 = torch.sin(t)

    # Moon 2（平移 + 翻轉）
    x2 = 1.0 - torch.cos(t)
    y2 = -torch.sin(t) - 0.5

    means1 = torch.stack([x1, y1], dim=1)  # (K,2)
    means2 = torch.stack([x2, y2], dim=1)  # (K,2)
    means = torch.cat([means1, means2], dim=0)  # (2K,2)
    return means


def line_means(
    K=20,
    x_start=-3.0,
    x_end=3.0,
):
    xs = torch.linspace(x_start, x_end, K, device=device, dtype=DTYPE)
    means = torch.stack([xs, xs], dim=1)  # 沿著 x=y 的斜線
    return means


# ================== 三組 P/Q 組合（都回傳 torch.distributions） ==================

def build_combo_1_spiral_vs_spiral():
    """
    組合 1: Spiral vs Spiral
    回傳: P_dist, Q_dist
    """
    # P: spiral 1
    means_P = spiral_means(
        K=18,
        t_min=1.0,
        t_max=5.5,
        radius_scale=0.5,
        center=(-1.0, -1.0),
    )
    P = make_gaussian_mixture(means_P, sigma=0.12)

    # Q: spiral 2（t 範圍不同 + 平移）
    means_Q = spiral_means(
        K=18,
        t_min=2.0,
        t_max=6.5,
        radius_scale=0.5,
        center=(1.0, 1.0),
    )
    Q = make_gaussian_mixture(means_Q, sigma=0.12)

    return P, Q


def build_combo_2_rings_vs_grid():
    """
    組合 2: Rings vs Grid
    回傳: P_dist, Q_dist
    """
    # P: multiple rings
    means_P = rings_means(
        radii=(2.0, 4.0, 6.0),
        M_per_ring=12,
        center=(0.0, 0.0),
    )
    P = make_gaussian_mixture(means_P, sigma=0.20)

    # Q: grid
    means_Q = grid_means(
        xs=(-5, -2.5, 0, 2.5, 5),
        ys=(-5, -2.5, 0, 2.5, 5),
    )
    Q = make_gaussian_mixture(means_Q, sigma=0.35)

    return P, Q


def build_combo_3_moons_vs_line():
    """
    組合 3: Two-moons vs Line
    回傳: P_dist, Q_dist
    """
    # P: two-moons
    means_P = two_moons_means(K_per_moon=16)
    P = make_gaussian_mixture(means_P, sigma=0.12)

    # Q: diagonal line
    means_Q = line_means(
        K=24,
        x_start=-3.0,
        x_end=3.0,
    )
    Q = make_gaussian_mixture(means_Q, sigma=0.12)

    return P, Q


# ================== 封裝：給 builder + λ，產生三種 dataset: P, Q, π_λ ==================

def sample_datasets(
    builder_fn,
    lam=0.5,
    n_P=5000,
    n_Q=5000,
    n_pi=5000,
    alpha=0.5,
    mcmc_steps=5,
):
    """
    builder_fn: build_combo_1/2/3 之類，回傳 P_dist, Q_dist
    lam: λ
    n_P, n_Q, n_pi: 各自要產生多少樣本
    """
    P, Q = builder_fn()

    X_P = P.sample((n_P,))  # (n_P, 2)
    X_Q = Q.sample((n_Q,))  # (n_Q, 2)

    sampler = GeometricMeanSampler(
        P=P,
        Q=Q,
        lam=lam,
        alpha=alpha,
        mcmc_steps=mcmc_steps,
    )
    X_pi = sampler.sample(n_pi)  # (n_pi, 2)

    return X_P, X_Q, X_pi

def plot_heatmap(X, ax, title="", bins=200, vmin=None, vmax=None, xlim=None, ylim=None):
    """
    X: tensor (N, 2)
    ax: matplotlib Axes
    """
    X_np = X.detach().cpu().numpy()
    x = X_np[:, 0]
    y = X_np[:, 1]

    if xlim is None:
        xlim = (x.min(), x.max())
    if ylim is None:
        ylim = (y.min(), y.max())

    h, xedges, yedges, img = ax.hist2d(
        x, y, bins=bins, range=[xlim, ylim], density=True, cmap="hot"
    )

    if vmin is not None or vmax is not None:
        img.set_clim(vmin=vmin, vmax=vmax)

    ax.set_title(title)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_aspect("equal")

    return h  # 回傳 histogram 讓你必要時做 normalize / 比較

# ================== 測試 / 範例 ==================

if __name__ == "__main__":
    torch.manual_seed(0)
    N = 500000
    LAM = 0
    ALPHA = LAM
    MCMC_STEPS = 500

    # --- 組合 1: Spiral vs Spiral ---
    X_P1, X_Q1, X_pi1 = sample_datasets(
        build_combo_1_spiral_vs_spiral,
        lam=LAM,
        n_P=N,
        n_Q=N,
        n_pi=N,
        alpha=ALPHA,
        mcmc_steps=MCMC_STEPS,
    )
    print("Combo 1 shapes:", X_P1.shape, X_Q1.shape, X_pi1.shape)

    # --- 組合 2: Rings vs Grid ---
    X_P2, X_Q2, X_pi2 = sample_datasets(
        build_combo_2_rings_vs_grid,
        lam=LAM,
        n_P=N,
        n_Q=N,
        n_pi=N,
        alpha=ALPHA,
        mcmc_steps=MCMC_STEPS,
    )
    print("Combo 2 shapes:", X_P2.shape, X_Q2.shape, X_pi2.shape)

    # --- 組合 3: Moons vs Line ---
    X_P3, X_Q3, X_pi3 = sample_datasets(
        build_combo_3_moons_vs_line,
        lam=LAM,
        n_P=N,
        n_Q=N,
        n_pi=N,
        alpha=ALPHA,
        mcmc_steps=MCMC_STEPS,
    )
    print("Combo 3 shapes:", X_P3.shape, X_Q3.shape, X_pi3.shape)


    # ====== 畫圖 ======
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))

    # ---- Combo 1: 共用範圍 ----
    all1 = torch.cat([X_P1, X_Q1, X_pi1], dim=0)
    x1_min, x1_max = all1[:, 0].min().item(), all1[:, 0].max().item()
    y1_min, y1_max = all1[:, 1].min().item(), all1[:, 1].max().item()
    xlim1 = (x1_min, x1_max)
    ylim1 = (y1_min, y1_max)

    plot_heatmap(X_P1, axes[0, 0], title="Combo 1 - P (Spiral)", bins=200,
                 xlim=xlim1, ylim=ylim1)
    plot_heatmap(X_Q1, axes[0, 1], title="Combo 1 - Q (Spiral)", bins=200,
                 xlim=xlim1, ylim=ylim1)
    plot_heatmap(X_pi1, axes[0, 2], title=r"Combo 1 - $\pi_\lambda$", bins=200,
                 xlim=xlim1, ylim=ylim1)

    # ---- Combo 2: 共用範圍 ----
    all2 = torch.cat([X_P2, X_Q2, X_pi2], dim=0)
    x2_min, x2_max = all2[:, 0].min().item(), all2[:, 0].max().item()
    y2_min, y2_max = all2[:, 1].min().item(), all2[:, 1].max().item()
    xlim2 = (x2_min, x2_max)
    ylim2 = (y2_min, y2_max)

    plot_heatmap(X_P2, axes[1, 0], title="Combo 2 - P (Rings)", bins=200,
                 xlim=xlim2, ylim=ylim2)
    plot_heatmap(X_Q2, axes[1, 1], title="Combo 2 - Q (Grid)", bins=200,
                 xlim=xlim2, ylim=ylim2)
    plot_heatmap(X_pi2, axes[1, 2], title=r"Combo 2 - $\pi_\lambda$", bins=200,
                 xlim=xlim2, ylim=ylim2)

    # ---- Combo 3: 共用範圍 ----
    all3 = torch.cat([X_P3, X_Q3, X_pi3], dim=0)
    x3_min, x3_max = all3[:, 0].min().item(), all3[:, 0].max().item()
    y3_min, y3_max = all3[:, 1].min().item(), all3[:, 1].max().item()
    xlim3 = (x3_min, x3_max)
    ylim3 = (y3_min, y3_max)

    plot_heatmap(X_P3, axes[2, 0], title="Combo 3 - P (Moons)", bins=200,
                 xlim=xlim3, ylim=ylim3)
    plot_heatmap(X_Q3, axes[2, 1], title="Combo 3 - Q (Line)", bins=200,
                 xlim=xlim3, ylim=ylim3)
    plot_heatmap(X_pi3, axes[2, 2], title=r"Combo 3 - $\pi_\lambda$", bins=200,
                 xlim=xlim3, ylim=ylim3)

    plt.tight_layout()
    # plt.show()
    plt.savefig("geometric_mean_sampler_datasets.png", dpi=300)
