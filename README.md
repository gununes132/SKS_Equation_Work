# **Implicit Sampling for the Stochastic Kuramoto-Sivashinsky (SKS) Equation**

**Author:** Gustavo Silva de Almeida Nunes  
**Date:** January 5th, 2026

## **Description**

This project implements a particle-based data assimilation algorithm known as **Implicit Sampling** to solve the **Stochastic Kuramoto-Sivashinsky (SKS)** equation. The implementation is based on the methodology described in:  
Alexandre J. Chorin, Matthias Morzfeld, and Xuemin Tu,  
*"Implicit Sampling, with Application to Data Assimilation"*  
The core of the simulation is encapsulated in the SKSEquation class, which handles the pseudospectral integration of the SKS equation and the multi-step implicit sampling process (mode finding, mapping, and weighting).

## **Prerequisites**

To compile and run this simulation, you need the following libraries installed on your system:

* **Eigen 3**: A C++ template library for linear algebra.  
* **FFTW3**: A C/C++ library for computing discrete Fourier transforms.  
* **C++17 Compiler**: Such as g++ or clang++.

## **Compilation**

You can compile the project using a standard C++ compiler. Ensure the include paths for the Eigen library are correctly specified.  
g++ -std=c++17 -O3 -DNDEBUG -march=native -o sks_simulation Class_DAss.cpp SKS_equation.cpp utils.cpp -I path/to/eigen/ -lfftw3 -lm

## **Execution**

The program accepts several command-line arguments to control the simulation and the assimilation parameters.  
./sks_simulation [interval] [sigma] [inflation] [particles] [g]

### **Input Arguments:**

1. **interval** (int): The frequency of observations (number of time steps between data assimilation events). Default: 10.  
2. **sigma** (double): The standard deviation of the measurement noise. Default: 1.5.  
3. **inflation** (double): Covariance inflation factor used to prevent ensemble collapse. Default: 1.0.  
4. **particles** (int): The number of particles in the ensemble. Default: 50.  
5. **g** (double): Magnitude of the stochastic noise strength in the SKS equation. Default: 1.0.

## **Output Structure**

The simulation generates several files categorized into data and debugging information. Filenames are dynamically generated based on the input parameters (e.g., evo_P50_int10_sig1.50_inf1.0_g1.0_...).

### **Data Directory (data/)**

* **...\_params.txt**: Logs the configuration of the simulation (N, L, dt, etc.).  
* **...\_reference.csv**: The ground truth (true state) evolution in physical space.  
* **...\_observations.csv**: The noisy observations generated from the reference state.  
* **...\_naive.csv**: An "open-loop" simulation that does not utilize data assimilation.  
* **...\_weighted.csv**: The filtered estimate (ensemble mean) after data assimilation.  
* **...\_metrics.csv**: Contains the RMSE for the filter and naive models, as well as the Effective Sample Size (ESS) for monitoring particle health.

### **Debug Directory (debug/)**

* **debug_weights.csv**: Records the importance weights of every particle before resampling.  
* **optimization_trace.csv**: Logs the Newton-CG convergence (objective function values and gradient norms) for each particle during the mode-finding phase.

## **Technical Summary: Implicit Sampling**

The data assimilation in this code follows a five-step process implemented in the SKSEquation class:

1. **Mode Finding**: Uses a Newton-Conjugate Gradient optimizer to find the peak of the posterior distribution for each particle.  
2. **Xi Sampling**: Generates reference samples from a standard normal distribution.  
3. **Mapping**: Solves an algebraic equation to map the Gaussian samples to the posterior, centered around the found modes.  
4. **Weighting**: Computes importance weights based on the Jacobian of the implicit mapping to ensure the ensemble represents the true posterior.  
5. **Resampling**: Uses low-variance resampling to multiply particles with high weights and eliminate those with negligible weights.