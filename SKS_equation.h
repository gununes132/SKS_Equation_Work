#ifndef SKS_EQUATION_H
#define SKS_EQUATION_H

#include <vector>
#include <complex>
#include <random>
#include <Eigen/Dense>
#include <fftw3.h>
#include <tuple>
#include <fstream>
#include <string>
#include <iostream>

// =========================================================
// DEBUGGING HELPER: Tracks optimization convergence
// =========================================================
struct DebugLogger {
    std::string filename;
    std::ofstream file;

    DebugLogger(const std::string& fname) : filename(fname) {
        file.open(filename);
        if(!file.is_open()) std::cerr << "[Error] Could not open debug file: " << fname << std::endl;
        else file << "step,particle_id,iter,obj_val,grad_norm\n";
    }

    void logOpt(int step, int p_id, int iter, double obj, double grad) {
        if(file.is_open()) {
            file << step << "," << p_id << "," << iter << "," << obj << "," << grad << "\n";
        }
    }
    
    ~DebugLogger() { if(file.is_open()) file.close(); }
};

class SKSEquation {
public:
    // --- Setup and Lifecycle ---
    SKSEquation(int N, double L, double dt, double nu, int particle_count, const std::complex<double>& g, double obs_sigma, double inflation);
    ~SKSEquation();

    // Sets the initial profile (e.g., cosine bell) for all ensembles
    void initializeParticles();

    // --- State Management ---
    // Synchronizes the deterministic prior with the current stochastic state (Analysis to Forecast transition)
    void syncDeterministicToParticles(); 

    // --- Evolution (Forecast Phase) ---
    void stochasticStepParticles();      // Updates spectral state V with noise for the ensemble
    void deterministicStepParticles();   // Updates spectral state V without noise (baseline for implicit mapping)
    
    void stochasticStepReference();      // The "True" state evolution
    void stochasticStepNaive();          // Evolution without any data assimilation for comparison

    // Maps reference state to observation space with added noise
    void generateReferenceObservations();

    // --- Data Assimilation (Analysis Phase) ---
    // Step 1: Find the mode (local maximum) of the posterior for each particle
    void minimizeParticlesPosterior(int accumulation_steps, int current_global_step, DebugLogger* debug = nullptr);
    
    // Step 2: Generate reference Gaussian samples (xi)
    void sampleXi();
    
    // Step 3: Map xi samples to the posterior distribution using the found modes and Hessians
    void samplePosterior(int accumulation_steps);
    
    // Step 4: Compute importance weights based on the Jacobian of the implicit mapping
    void computeWeights(int accumulation_steps);
    
    // Step 5: Perform resampling to maintain ensemble diversity
    void resampleParticles();

    // --- IO & Diagnostics ---
    void saveState(std::ofstream& f_obs, std::ofstream& f_ref, std::ofstream& f_naive, std::ofstream& f_weighted, int step);
    void saveDebugData(std::ofstream& f_var, std::ofstream& f_means, int step, int accumulation_steps);
    void saveWeights(std::ofstream& f_weights, int step);
    void saveMetrics(std::ofstream& f_metrics, int step);
    void summaryInformation();

    // Observation operators: defines the mapping from model state to measured data
    static double h(double u) { return u; }
    static double dh(double u) { return 1.0; }
    static double ddh(double u) { return 0.0; }

private:
    // --- Physical and Numerical Parameters ---
    int N;                            // Number of grid points
    double L;                         // Domain length
    double dt;                        // Time step
    double nu;                        // Viscosity parameter
    std::complex<double> g;           // Noise strength
    double inflation_factor;          // Model covariance inflation
    
    std::mt19937 gen;                 // Random number generator
    std::normal_distribution<> dist;  // Standard normal distribution

    // --- Spectral Transformation (FFTW) ---
    fftw_plan plan_forward;
    fftw_plan plan_backward;
    fftw_complex* fft_in;
    fftw_complex* fft_out;

    // --- Spectral Operators ---
    Eigen::VectorXcd omega;           // Wave numbers (ik)
    Eigen::VectorXcd AN;              // Linear operator in spectral space
    Eigen::VectorXcd expANdt;         // Matrix exponential for linear integration
    Eigen::VectorXd phi;              // Integration factor for nonlinear term
    
    Eigen::VectorXd model_variances;  // Variance associated with the stochastic forcing
    Eigen::VectorXd obs_variances;    // Variance of the measurement noise

    // --- Ensemble Storage ---
    std::vector<Eigen::VectorXcd> V_particles;               // Current stochastic ensemble (spectral)
    std::vector<Eigen::VectorXcd> V_particles_deterministic; // Baseline forecast for DA (spectral)

    Eigen::VectorXcd V_ref;           // True state (spectral)
    Eigen::VectorXcd V_naive;         // Open-loop state (spectral)

    // --- Real Space Storage ---
    std::vector<Eigen::VectorXcd> U_particles; 
    Eigen::VectorXcd U_ref;
    Eigen::VectorXcd U_naive;

    // --- Implicit Sampling Buffers ---
    std::vector<Eigen::VectorXcd> Xi_samples;                // Gaussian samples xi
    std::vector<std::pair<double, Eigen::VectorXcd>> ParticleMinimums; // Mode coordinates and values
    std::vector<Eigen::MatrixXcd> MinHessians;               // Local curvature at the mode
    std::vector<Eigen::VectorXcd> PosteriorSampleUnweighted; // Raw samples before weighting
    std::vector<double> Lambdas;                             // Root-finding results for mapping
    std::vector<Eigen::MatrixXcd> minCholeschys;             // Cholesky factors of Hessians
    std::vector<double> PosteriorWeights;                   // Importance weights

    Eigen::VectorXd observations;     // Current measurement vector

    // --- Internal Numerical Logic ---
    Eigen::VectorXcd compute_nonlinear_term(const Eigen::VectorXcd& U_real) const;
    Eigen::VectorXcd generate_noise(std::mt19937& gen);
    Eigen::VectorXd getVariancesForInterval(double interval_dt); 

    // --- Optimization Internal ---
    std::tuple<double, Eigen::VectorXcd, Eigen::MatrixXcd> newtonCGOptimizer(
        const Eigen::VectorXcd& V_start, 
        const Eigen::VectorXcd& g_Vn, 
        const Eigen::VectorXd& observations,
        const Eigen::VectorXd& effective_model_variances, 
        const Eigen::VectorXd& obs_variances,
        int p_id, int current_step, DebugLogger* debug
    );
};

#endif // SKS_EQUATION_H