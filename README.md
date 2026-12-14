# PINN: Physics-Informed Neural Networks

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yukiii0517/pinn-project/blob/main/PINN.ipynb)

An independent research project on **physics-informed neural networks (PINNs)**, following Ben Moseley's workshop *How to Design Scalable Physics-Informed Neural Networks* (CWI Amsterdam, 2025).

The test problem is the **damped harmonic oscillator** (a mass on a spring with friction), which has a known exact solution to compare against.

## What's covered

1. **Forward problem**: given the equation and initial conditions, train a PINN to find the solution $u(t)$.
2. **Inverse problem**: given noisy measurements, learn the unknown friction coefficient $\mu$ together with the solution.
3. **Speeding up with JAX**: rewrite the same PINN in JAX (`jit`, `grad`, `vmap`) to make training faster.
4. **Higher frequency**: double the frequency ($\omega_0$ from 20 to 40) to see how PINNs struggle with fast oscillations, and what it takes to fit them.

## Files

```
pinn-project/
├── PINN.ipynb   # Notebook with all the code, explanations and plots
└── README.md
```

## Author

Yuki Jiang, University College London
