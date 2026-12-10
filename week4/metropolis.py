import numpy as np
from typing import Callable
import matplotlib.pyplot as plt

def nd_randomwalk(dim: int, step: float)-> np.ndarray:
    one_step: np.ndarray = np.zeros(dim)
    for i in range(one_step.shape[0]):
        one_step[i] = np.random.choice([-1, 1]) * step

    return one_step 

def metropolis(log_p: Callable, m0: np.ndarray, step: float, N: int)-> np.ndarray:
    """
    Implementation for the metropolis algorithm assuming a normalized prior.
    inputs: 
    log_p: logarithm of the prior as a Callable
    m0: initial model parameter vector
    step: random step size in one direction of model-space
    N: number of iterations to simulate
    """
    m_initial: np.ndarray = m0
    simulation: list = [m_initial]

    for _ in range(N):
        p_initial: float = log_p(m_initial)

        m_proposed: np.ndarray = m_initial + nd_randomwalk(m_initial.shape[0], step)
        p_proposed: float = log_p(m_proposed)

        p_acceptance = min(0, p_proposed - p_initial)   # application of logarithm 
        r: float = np.random.uniform(0, 1)

        if np.log(r) < p_acceptance:
            m_initial = m_proposed

        simulation.append(m_initial)
    
    print('test: simulation has run!')

    return np.asarray(simulation)


def log_post(m):
    x, y = m
    return -(x**2 - 1.6*x*y + y**2) / (2 * (1 - 0.8**2))


m0: np.ndarray = np.array([0.0, 2.0])
N: int = int(5.0e5)
steps: np.ndarray = np.array([.01, .03, .04, .06, .07, .1, .15, .5])

for step in steps:
    simulation: np.ndarray = metropolis(log_post, m0, step, N)
    burn_in = int(1.0e4)
    samples = simulation[burn_in:]


    x_range = (samples[:, 0].min(), samples[:, 0].max())
    y_range = (samples[:, 1].min(), samples[:, 1].max())
    nx = int(2 * x_range[-1] / step)
    ny = int(2 * y_range[-1] / step)

    x_edges = np.linspace(*x_range, nx + 1)
    y_edges = np.linspace(*y_range, ny + 1)
    x_centers = (x_edges[:-1] + x_edges[1:]) / 2
    y_centers = (y_edges[:-1] + y_edges[1:]) / 2
    X, Y = np.meshgrid(x_centers, y_centers)

    logP = np.array([
        [log_post(np.asarray([x, y])) for x in x_centers]
        for y in y_centers
    ])


    # Convert to relative density stably, then normalize on the grid
    P = np.exp(logP - np.nanmax(logP))
    P /= P.sum() * (x_edges[1] - x_edges[0]) * (y_edges[1] - y_edges[0])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)

    hist = axes[0].hist2d(
        samples[:, 0], samples[:, 1],
        bins=[x_edges, y_edges],
        density=True,
        cmap="viridis",
    )
    fig.colorbar(hist[3], ax=axes[0], label="Counts")
    axes[0].set_title("Metropolis samples")

    mesh = axes[1].pcolormesh(x_edges, y_edges, P, shading="auto", cmap="viridis")
    fig.colorbar(mesh, ax=axes[1], label="Probability density")
    axes[1].set_title("Posterior evaluated on grid")

    for ax in axes:
        ax.set_xlabel("Parameter 1")
        ax.set_ylabel("Parameter 2")

    plt.savefig(f'gaussian_{step}_{N}.png')



