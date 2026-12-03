import numpy as np
from scipy.stats import beta
import matplotlib.pyplot as plt
from typing import Callable

# a) simulation for given m

def simulate(n_trials: int, m: np.ndarray)->tuple(np.ndarray, np.ndarray):
    """"Assumes that m vector contains the two probabilities for decay of group Q (m[0]) and group C (m[1])"""

    return np.random.binomial(n_trials, m[0]), np.random.binomial(n_trials, m[1])

m: np.ndarray = np.array([0.5, 0.7])
n_trials: int = 15

experiment: tuple(np.ndarray, np.ndarray) = simulate(n_trials, m)
print(f'Results for experiment from exercise 1.:\n hits = {experiment} \n')

# b)

m_b: np.ndarray = np.asarray([11/30, 11/30])
count: int = 0
n_runs: int = 50

for i in range(n_runs):
    experiment: tuple(np.ndarray, np.ndarray) = simulate(n_trials, m_b)
    if experiment[0] - 5 >= experiment[1]:
        count += 1

print(f'results for exercise b):\n count of hits_q at least five larger than hits_c = {count} \n') 

# c) likelihood for given m

def single_likelihood(n_trials: int, m: np.ndarray)->float:
    """
    Again assumes that m vector contains the two probabilities as described in simulate(m) function.
    experiment is conducted over n_trials and assumed to contain the hits for all possible values ordered in the same way m is ordered.
    """
    experiments: tuple(np.ndarray, np.ndarray) = simulate(n_trials, m)
    likelihood: float = 1.0
    
    for e, p in zip(experiment, m):
        print(e, p)
        likelihood *= p ** e * (1 - p) ** (n_trials - e)

    return likelihood 

# Editor's note: add computation and return of the single grids, not only the joint
def likelihood_grid(n_trials: int, m: np.ndarray)-> tuple(np.ndarray, np.ndarray):
    N: int = m.shape[1] # grid dimension
    M: int = m.shape[0]

    likelihood_grid: np.ndarray = np.zeros(shape = (N, N))
    single_likelihood_grids: np.ndarray = np.zeros((M, N))

    for i in range(m.shape[0] - 1):
        for j in range(N):
            single_likelihood_grids[i, j] = single_likelihood(n_trials, m = m[i, j])
            for k in range(N):
                m_pdf = np.asarray([m[i, j], m[i + 1, k]])
                likelihood_grid[j, k] = single_likelihood(n_trials, m = m_pdf)

    return likelihood_grid, single_likelihood_grids

likelihood_: float = single_likelihood(n_trials = 15, m = m)
print(f'likelihood result for exercise 2.:\n {likelihood_: .10f} \n')

# is the likelihood a pdf in m? 

n_points: int = 100
m_q: np.ndarray = np.linspace(0.0, 1.0, n_points)
m_c: np.ndarray = np.linspace(0.0, 1.0, n_points)
m_grid = np.asarray([m_q, m_c])
print(m_grid.shape)
likelihood_grid_, single_likelihood_grids_ = likelihood_grid(n_trials, m_grid)


print(f'results for exercise c) part 2:\n Sum over entire m_q x m_c grid of likelihood = {likelihood_grid_.sum()}')
print("min:", likelihood_grid_.min(), "max:", likelihood_grid_.max())
print("nonzero cells:", np.count_nonzero(likelihood_grid_), "of", likelihood_grid_.size, '\n')

# figure

# Log scale makes differences easier to see when likelihoods are very small.
# The tiny floor keeps zero values from becoming -inf.
log_likelihoods = np.full_like(likelihood_grid_, np.nan)
positive = likelihood_grid_ > 0
log_likelihoods[positive] = np.log10(likelihood_grid_[positive])

print("positive range:", likelihood_grid_[positive].min(), "to", likelihood_grid_[positive].max())
print("log10 range:", np.nanmin(log_likelihoods), "to", np.nanmax(log_likelihoods))

fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)

image = ax.imshow(
    -1.0 * log_likelihoods,
    origin="lower",
    extent=[m_c.min(), m_c.max(), m_q.min(), m_q.max()],
    aspect="auto",
    cmap="magma",
)

ax.set(xlabel=r"$m_c$", ylabel=r"$m_q$", title=r"$\log_{10}$ likelihood")
fig.colorbar(image, ax=ax, label=r"$-\log_{10}(\mathrm{likelihood})$")
plt.savefig('loglikelihood_plot')


# d) choosing a proper prior for m
# from the experiment for 15 trials each we observe an empiric value of 1/2. This however, does not tell us a lot. 
# a good choice for a prior would be the beta distribution as it's centered around 1/2 with alpha = 1, as there is not a lot of information on the spread.

prior_: Callable = beta
alphas: np.ndarray = [1.0, 2.0, 0.5, 10]

# plot the posterior: beta distribution for multiple alpha and beta values 
plt.figure(figsize=(10,6))
for alpha in alphas:
    plt.plot(m_q, prior_.pdf(m_q, alpha, alpha), label=rf'$\alpha = \beta =  {alpha}$')
plt.xlabel(r'$p$')
plt.ylabel('Probability density')
plt.legend()
plt.title(r'Different $\beta$ distribution priors')
plt.savefig('beta_priors.png')

# e) compute and plot the posteriors for the joint parameter space (computationally a grid) and the singular posteriors 

def posterior(m: np.ndarray, n_trials: int, prior: Callable, alpha_: float, likelihood_grid: Callable)->tuple(np.ndarray, np.ndarray):
    posteriors: np.ndarray = np.zeros(shape=m.shape)

    for i in range(m.shape[0]):
        posteriors[i, :] = prior.pdf(m[i], alpha_, alpha_) * likelihood_grid(n_trials, m)[1]

    joint_posterior: np.ndarray = np.prod(poseriors, axis=0)
    
    return posteriors, joint_posterior 


posteriors_collection, joint_posterior_collection  = [], []

for alpha_ in alphas:
    posteriors, joint_posterior = posterior(m_grid, n_trials, prior_, alpha_, likelihood_grid)
    posteriors_collection.append(posteriors)
    joint_posterior_collection.append(joint_posterior)


# plot the posteriors

fig2, ax2 = plt.subplots(figsize=(8, 6), constrained_layout=True)

image = ax2.imshow(
    joint_posterior_collection[0],
    origin="lower",
    extent=[m_c.min(), m_c.max(), m_q.min(), m_q.max()],
    aspect="auto",
    cmap="magma",
)

ax.set(xlabel=r"$m_c$", ylabel=r"$m_q$", title=r"joint posterior probability")
fig.colorbar(image, ax=ax, label="Posterior probability")
plt.savefig('joint_posterior.png')