# Seismic PINN: Physics-Informed Neural Networks for Geophysical Modeling

This project explores the intersection of **Deep Learning** and **Computational Geophysics**. It implements a Physics-Informed Neural Network (PINN) to model seismic wave propagation by embedding the 2D Acoustic Wave Equation into the neural network architecture.

## Key Features
- **Physics-Consistent Learning:** The model doesn't just learn from data; it is constrained by partial differential equations (PDEs).
- **Automated Differentiation:** Uses PyTorch's `autograd` to calculate spatial and temporal derivatives.
- **Velocity Inversion:** Capable of estimating subsurface velocity parameters through gradient-based optimization.

## How it Works
1. **Forward Modeling:** A traditional Finite Difference solver generates synthetic data for validation.
2. **PINN Training:** A deep MLP (Multi-Layer Perceptron) is trained using a composite loss function: $Loss = Loss_{data} + Loss_{physics}$.
3. **Inference:** The model predicts the wavefield at any given coordinates $(x, z, t)$ within the domain.

## Requirements
- Python 3.10+
- PyTorch
- NumPy
- Matplotlib