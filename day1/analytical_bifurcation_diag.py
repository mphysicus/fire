import matplotlib.pyplot as plt
import numpy as np

min_mu = -0.5
max_mu = 3

mu_neg = np.linspace(min_mu, 0, 1000)
mu_pos = np.linspace(0, max_mu, 1000)

plt.plot(mu_neg, np.zeros_like(mu_neg))
plt.plot(mu_pos, np.zeros_like(mu_neg))
plt.plot(mu_pos, 2 * np.sqrt(mu_pos))

plt.show()
plt.savefig("analytical_bifurcation_diagram.png")
