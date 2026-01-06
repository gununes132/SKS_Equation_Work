#include <iostream>
#include <fstream>
#include <unsupported/Eigen/MatrixFunctions>
#include <iomanip>  
#include <cmath>
#include <iostream>
#include <vector>
#include <complex>
#include <fftw3.h>
#include <fstream>
#include <Eigen/Dense>
#include <unsupported/Eigen/MatrixFunctions>
#include <iomanip>  
#include <random>
#include "utils.h"
#include <dlib/optimization.h>
#include <functional> 

// Save complex vector to file in the format: index, real part, imaginary part
void saveComplexArrayToFile(const Eigen::VectorXcd& array, std::string filename){
    std::ofstream out(filename);
    out << std::setprecision(12);
    for (int i = 0; i < array.size(); ++i) {
        out << i << "\t" << array[i].real() << "\t" << array[i].imag() << "\n";
    }
    out.close();
}

// Save simulation parameters to file
void saveParamsToFile(const std::string& filename, int N, double L, double nu, double dt, int step) {
    std::ofstream out(filename);
    out << std::setprecision(12);
    out << "Step: " << step << "\n";
    out << "N: " << N << "\n";
    out << "L: " << L << "\n";
    out << "nu: " << nu << "\n";
    out << "dt: " << dt << "\n";
    out.close();
}


// Print complex vector (for debugging)
void printComplexArray(const Eigen::VectorXcd& arr) {
    std::cout << arr << "\n\n";
}

// Print the maximum absolute value of a complex vector
void printMaxAbsoluteValue(const Eigen::VectorXcd& arr) {
    double max_magnitude = 0.0;
    for (int i = 0; i < arr.size(); ++i) {
        double magnitude = std::abs(arr[i]);
        if (magnitude > max_magnitude) {
            max_magnitude = magnitude;
        }
    }
    std::cout << "Max magnitude: " << max_magnitude << std::endl;
}

// =============================================================================
// FFT Wrappers (now private)
// =============================================================================

Eigen::VectorXcd complexToSpectral(const Eigen::VectorXcd& input, fftw_plan plan, fftw_complex* in, fftw_complex* out) {
    int N = input.size();

    // 1. Copy Eigen data to FFTW input buffer (Fast copy)
    // We cast input.data() because std::complex<double> layout matches fftw_complex
    std::memcpy(in, input.data(), N * sizeof(std::complex<double>));

    // 2. Execute the pre-calculated plan
    fftw_execute(plan);

    // 3. Copy FFTW output buffer to new Eigen vector
    Eigen::VectorXcd output(N);
    std::memcpy(output.data(), out, N * sizeof(std::complex<double>));

    return output;
}

Eigen::VectorXcd spectralToComplex(const Eigen::VectorXcd& input, fftw_plan plan, fftw_complex* in, fftw_complex* out) {
    int N = input.size();

    // 1. Copy to FFTW buffer
    std::memcpy(in, input.data(), N * sizeof(std::complex<double>));

    // 2. Execute
    fftw_execute(plan);

    // 3. Copy to Eigen and Normalize
    // We cannot use memcpy directly here because we need to divide by N
    Eigen::VectorXcd output(N);
    double invN = 1.0 / static_cast<double>(N);
    
    // This loop is unavoidable for normalization, but much faster than re-planning
    // Using raw pointers for speed
    std::complex<double>* out_ptr = reinterpret_cast<std::complex<double>*>(out);
    for (int i = 0; i < N; ++i) {
        output[i] = out_ptr[i] * invN;
    }

    return output;
}

// === HIGH PERFORMANCE VERSION FOR INNER LOOPS ===
// Does not create a new Eigen Vector. Writes to existing 'output'.
void spectralToComplex_NoAlloc(const Eigen::VectorXcd& input, Eigen::VectorXcd& output, fftw_plan plan, fftw_complex* in, fftw_complex* out) {
    int N = input.size();
    
    std::memcpy(in, input.data(), N * sizeof(std::complex<double>));
    fftw_execute(plan);

    double invN = 1.0 / static_cast<double>(N);
    std::complex<double>* out_ptr = reinterpret_cast<std::complex<double>*>(out);
    
    // Write directly to the output vector's data
    for (int i = 0; i < N; ++i) {
        output[i] = out_ptr[i] * invN;
    }
}

Eigen::VectorXd sampleStandardNormal(int N, std::mt19937& gen) {
    // Use a standard normal distribution (mean=0, stddev=1)
    std::normal_distribution<> dist(0.0, 1.0);

    // Generate a vector of N independent standard normal samples (Z)
    Eigen::VectorXd Z(N);
    for (int i = 0; i < N; ++i) {
        Z(i) = dist(gen);
    }

    return Z;
}
