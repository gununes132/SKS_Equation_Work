#include <unsupported/Eigen/MatrixFunctions>
#include <fftw3.h>

// Save complex vector to file in the format: index, real part, imaginary part
void saveComplexArrayToFile(const Eigen::VectorXcd& array, std::string filename);

// Save simulation parameters to file
void saveParamsToFile(const std::string& filename, int N, double L, double nu, double dt, int step);

// Print complex vector (for debugging)
void printComplexArray(const Eigen::VectorXcd& arr);

// Print the maximum absolute value of a complex vector
void printMaxAbsoluteValue(const Eigen::VectorXcd& arr);

// Updated signatures to accept persistent resources
Eigen::VectorXcd complexToSpectral(const Eigen::VectorXcd& input, fftw_plan plan, fftw_complex* in, fftw_complex* out);
Eigen::VectorXcd spectralToComplex(const Eigen::VectorXcd& input, fftw_plan plan, fftw_complex* in, fftw_complex* out);

// Zero-allocation versions for the inner loop
void spectralToComplex_NoAlloc(const Eigen::VectorXcd& input, Eigen::VectorXcd& output, fftw_plan plan, fftw_complex* in, fftw_complex* out);

Eigen::VectorXd sampleStandardNormal(int N, std::mt19937& gen);