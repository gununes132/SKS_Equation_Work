// =============================================================================
// Author: Gustavo Silva de Almeida Nunes - Jan 5th, 2026
// 
// Description:
// This program implements a particle-based data assimilation algorithm,
// specifically the Implicit Sampling method, to solve the Stochastic
// Kuramoto-Sivashinsky (SKS) equation. The methodology is based on the work:
// Alexandre J. Chorin, Matthias Morzfeld, and Xuemin Tu
// "Implicit Sampling, with Application to Data Assimilation"
//
//
// =============================================================================
// Compilation Instructions:
// Requires FFTW3 and Eigen libraries.
// The core logic is encapsulated in the SKSEquation class (SKS_equation.h/cpp).
//
// Compile with a command similar to:
// g++ -std=c++17 -O3 -DNDEBUG -march=native -o sks_simulation Class_DAss.cpp SKS_equation.cpp utils.cpp -I path/to/eigen/ -lfftw3 -lm
//
// =============================================================================
// Output:
// The output structure is fully explain in the README file. 
//
// =============================================================================

#include <iostream>
#include <vector>
#include <complex>
#include <random>
#include <fstream> 
#include <sys/stat.h>
#include <string>
#include <iomanip> 

#include "SKS_equation.h" 

// Log simulation configuration to a text file for reproducibility
void saveParamsToFile(const std::string& filename, int N, double L, double dt, int steps, 
                      int assimilation_step, double obs_sigma, double inflation, double g_mag) {
    std::ofstream outfile(filename);
    if (outfile.is_open()) {
        outfile << "N: " << N << std::endl;
        outfile << "L: " << L << std::endl;
        outfile << "dt: " << dt << std::endl;
        outfile << "steps: " << steps << std::endl;
        outfile << "assim_freq: " << assimilation_step << std::endl;
        outfile << "obs_sigma: " << obs_sigma << std::endl;
        outfile << "inflation: " << inflation << std::endl;
        outfile << "g: " << g_mag << std::endl;
        outfile.close();
    }
}

int main(int argc, char** argv) {
    // Default simulation and assimilation parameters
    int obs_interval = 10;
    double obs_sigma = 1.5;
    double inflation = 1.0;
    int particle_count = 50;
    double g_mag = 1.0; 

    // Parse command line overrides: [interval] [sigma] [inflation] [particles] [noise_g]
    if (argc > 1) obs_interval = std::atoi(argv[1]);
    if (argc > 2) obs_sigma = std::atof(argv[2]);
    if (argc > 3) inflation = std::atof(argv[3]);
    if (argc > 4) particle_count = std::atoi(argv[4]);
    if (argc > 5) g_mag = std::atof(argv[5]); 

    // Construct output filenames based on parameters
    std::ostringstream name_stream;
    name_stream << "data/evo_P" << particle_count
                << "_int" << obs_interval 
                << "_sig" << std::fixed << std::setprecision(2) << obs_sigma 
                << "_inf" << std::fixed << std::setprecision(1) << inflation
                << "_g" << std::fixed << std::setprecision(1) << g_mag;
    std::string base_name = name_stream.str();

    std::cout << "--- Simulation Config ---" << std::endl;
    std::cout << "Particles: " << particle_count << " | Interval: " << obs_interval 
              << " | Sigma: " << obs_sigma << " | Inflation: " << inflation 
              << " | g: " << g_mag << std::endl;

    // Physical and numerical parameters for the SKS equation
    int m = 128; 
    int N = 2 * m + 1;                  
    double L = 16 * M_PI;               
    double dt = std::pow(2.0, -12);      
    double nu = 0.251;                  
    std::complex<double> g = {g_mag, 0.0}; 
    int total_steps = 35000;              
    int save_data_int = 10;

    // Initialize the solver and particle filter environment
    SKSEquation sks_solver(N, L, dt, nu, particle_count, g, obs_sigma, inflation);

    saveParamsToFile(base_name + "_params.txt", N, L, dt, total_steps, obs_interval, obs_sigma, inflation, g_mag);

    // Initialize CSV headers and file streams
    std::ofstream file_obs(base_name + "_observations.csv");
    std::ofstream file_ref(base_name + "_reference.csv");
    std::ofstream file_naive(base_name + "_naive.csv");
    std::ofstream file_weighted(base_name + "_weighted.csv");
    std::ofstream file_metrics(base_name + "_metrics.csv");

    if(file_metrics.is_open()) {
        file_metrics << "Step,RMSE_Filter,RMSE_Naive,ESS\n";
    }

    std::ofstream file_debug_weights("debug/debug_weights.csv");
    DebugLogger debugLog("debug/optimization_trace.csv");

    sks_solver.initializeParticles();

    // Main Integration Loop
    for (int step = 0; step < total_steps; ++step) {

        // Evolve reference (true) state and the naive (uncontrolled) model
        sks_solver.stochasticStepReference();
        sks_solver.stochasticStepNaive();

        if (step % obs_interval != 0) {
            // Standard forecast steps between observations
            sks_solver.stochasticStepParticles();
            sks_solver.deterministicStepParticles();
        } else if (step > 0) { 
            // Data Assimilation Phase
            sks_solver.generateReferenceObservations();
            sks_solver.deterministicStepParticles();

            // Implicit Sampling: Find posterior modes and sample around them
            sks_solver.minimizeParticlesPosterior(obs_interval, step, &debugLog);
            sks_solver.sampleXi();
            sks_solver.samplePosterior(obs_interval);
            sks_solver.computeWeights(obs_interval);

            // Selection step to handle particle weight degeneracy
            sks_solver.resampleParticles();

            // Export state and performance metrics
            sks_solver.saveWeights(file_debug_weights, step);
            sks_solver.saveState(file_obs, file_ref, file_naive, file_weighted, step);
            sks_solver.saveMetrics(file_metrics, step);
        }

        // Print progress to console
        if (step % 10 == 0) {             
            sks_solver.summaryInformation();
        }
        
        // Periodic data backup during non-assimilation steps
        if (step % save_data_int == 0 && step % obs_interval != 0) {       
            sks_solver.saveState(file_obs, file_ref, file_naive, file_weighted, step);
            sks_solver.saveMetrics(file_metrics, step);
            //sks_solver.saveWeights(file_debug_weights, step);
        }
    }

    file_obs.close();
    file_ref.close();
    file_naive.close();
    file_weighted.close();
    file_metrics.close();
    file_debug_weights.close();

    return 0;
}