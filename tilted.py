import torch
from torch.distributions import MultivariateNormal, Normal
import matplotlib.pyplot as plt
class GaussianMixture2D:
    def __init__(self, weights, mus, covs, device="cpu"):
        """
        weights: (K,)
        mus: (K, 2)
        covs: (K, 2, 2)
        """
        self.device = device
        self.weights = torch.tensor(weights, dtype=torch.float32, device=device)  # (K,)
        self.mus = torch.tensor(mus, dtype=torch.float32, device=device)          # (K, 2)
        self.covs = torch.tensor(covs, dtype=torch.float32, device=device)        # (K, 2, 2)
        self.K = self.weights.shape[0]
        self.components = [
            MultivariateNormal(self.mus[k], self.covs[k])
            for k in range(self.K)
        ]
        self.cat = torch.distributions.Categorical(self.weights)

    def log_prob(self, x):
        """
        x: (..., 2)
        returns: (...,) log-density
        """
        x = x.to(self.device)
        x_flat = x.reshape(-1, 2)  # (N, 2)
        log_probs = []
        for k in range(self.K):
            lp = self.components[k].log_prob(x_flat)  # (N,)
            lp = lp + torch.log(self.weights[k])
            log_probs.append(lp)
        log_probs = torch.stack(log_probs, dim=0)      # (K, N)
        log_pA_flat = torch.logsumexp(log_probs, dim=0)  # (N,)
        return log_pA_flat.view(x.shape[:-1])

    def sample(self, n):
        """
        Sample n points from the mixture.
        returns: (n, 2)
        """
        ks = self.cat.sample((n,))      # (n,)
        samples = []
        for k in ks:
            samples.append(self.components[k].sample())
        return torch.stack(samples, dim=0)

class TiltedDistribution2D:
    def __init__(self, gmm_A: GaussianMixture2D, beta: float):
        self.gmm_A = gmm_A
        self.beta = beta
        self.c = torch.exp(torch.tensor(1.0 / beta))

        # ----- compute Z -----
        # P_A(Y>0) = sum_k w_k * Phi(mu_yk / sigma_yk)
        mus = gmm_A.mus
        covs = gmm_A.covs
        weights = gmm_A.weights

        mu_y = mus[:, 1]                    # (K,)
        sigma_y = torch.sqrt(covs[:, 1, 1]) # (K,)
        standard_normal = Normal(0.0, 1.0)
        Py_pos_components = 1.0 - standard_normal.cdf((0.0 - mu_y) / sigma_y)
        # or equivalently: Py_pos_components = standard_normal.cdf(mu_y / sigma_y)
        PA_y_pos = torch.sum(weights * Py_pos_components)

        self.Z = 1.0 + (self.c - 1.0) * PA_y_pos
        self.logZ = torch.log(self.Z)

    def log_prob(self, x):
        log_pA = self.gmm_A.log_prob(x)
        # x[..., 1] is y
        y = x[..., 1]
        indicator = (y > 0).float()
        return log_pA + (1.0 / self.beta) * indicator - self.logZ

def sample_from_pB(tilted: TiltedDistribution2D, n_samples: int):
    samples = []
    c = tilted.c
    while len(samples) < n_samples:
        x = tilted.gmm_A.sample(1)[0]   # (2,)
        y = x[1]
        if y > 0:
            accept = True
        else:
            u = torch.rand(())
            accept = (u < 1.0 / c)
        if accept:
            samples.append(x)
    return torch.stack(samples, dim=0)  # (n_samples, 2)

def plot_results(samples_A, samples_B_series):

    # -------------------
    # Plot the samples
    # -------------------
    total = 1 + len(samples_B_series)
    fig, axes = plt.subplots(1, total, figsize=(10, 4), sharex=True, sharey=True)

    axes[0].scatter(samples_A[:, 0].numpy(),
                    samples_A[:, 1].numpy(),
                    s=2, alpha=0.3)
    axes[0].axhline(0.0, linestyle="--")
    axes[0].set_title("Samples from $p_A$ (GMM)")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    for i in range(total):
      if i == 0: pass
      beta, samples_B = samples_B_series[i-1]
      axes[i].scatter(samples_B[:, 0].numpy(),
                      samples_B[:, 1].numpy(),
                      s=2, alpha=0.3)
      axes[i].axhline(0.0, linestyle="--")
      axes[i].set_title("Samples from $p_B \\propto e^{1_{y>0}/\\beta} p_A$")
      axes[i].set_xlabel("x")

    plt.tight_layout()
    plt.show()
