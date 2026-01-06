#include "SKS_equation.h"
#include <fftw3.h>
#include <iostream>
#include <iomanip>
#include <numeric> 
#include <algorithm>
#include "utils.h" 

// Ensures the Fourier coefficients represent a real-valued signal in physical space
static void enforceSymmetry(Eigen::VectorXcd& V) {
    int N = V.size();
    V[0].imag(0.0);
    int limit = (N % 2 == 0) ? (N/2 - 1) : (N/2);
    for (int k = 1; k <= limit; ++k) {
        std::complex<double> avg = 0.5 * (V[k] + std::conj(V[N - k]));
        V[k] = avg;
        V[N - k] = std::conj(avg);
    }
    if (N % 2 == 0) V[N/2].imag(0.0);
}

// Computes the negative log-posterior (the F function in implicit sampling)
template <typename FuncH>
double calculateF(
    const Eigen::VectorXcd& V,                
    const Eigen::VectorXcd& g,                
    const Eigen::VectorXd& s2,                
    const Eigen::VectorXd& b,                 
    const Eigen::VectorXd& sigma2,            
    FuncH h,
    fftw_plan plan_back,
    fftw_complex* fft_in,
    fftw_complex* fft_out
) {
    // Forecast term: (V - forecast)^2 / (2 * model_variance)
    Eigen::VectorXcd diff = V - g;
    double term1 = (diff.cwiseAbs2().array() / (2.0 * s2.array())).sum();

    // Observation term: (Obs - h(V))^2 / (2 * obs_variance)
    Eigen::VectorXcd Z = spectralToComplex(V, plan_back, fft_in, fft_out);
    Eigen::VectorXd hZ = Z.real().unaryExpr(h);   
    Eigen::ArrayXd residual = b - hZ;
    double term2 = (residual.square() / (2.0 * sigma2.array())).sum();

    return term1 + term2;
}

// Derivative of the F function along a specific direction (used to find lambda)
template <typename FuncH, typename FuncDH>
double calculateFPrime(
    double lambda,
    const Eigen::VectorXcd& mu,              
    const Eigen::VectorXcd& g,               
    const Eigen::MatrixXcd& L,               
    const Eigen::VectorXcd& xi,              
    const Eigen::VectorXd& s2,               
    const Eigen::VectorXd& sigma2,           
    const Eigen::VectorXd& b,                
    FuncH h,  
    FuncDH dh,
    fftw_plan plan_back,
    fftw_complex* fft_in,
    fftw_complex* fft_out
) {
    Eigen::VectorXcd Lxi = L * xi;
    Eigen::VectorXcd diff = mu - g;

    std::complex<double> term1 = (diff.array() / s2.array().cast<std::complex<double>>()).matrix().dot(Lxi);
    std::complex<double> term2 = lambda * ((Lxi.array() / s2.array().cast<std::complex<double>>()).matrix().dot(Lxi));

    Eigen::VectorXcd w = spectralToComplex(mu + lambda * Lxi, plan_back, fft_in, fft_out); 
    Eigen::VectorXd w_real = w.real();

    Eigen::VectorXd h_w = w_real.unaryExpr(h);
    Eigen::VectorXd dh_w = w_real.unaryExpr(dh);
    Eigen::VectorXd residual = b - h_w;

    Eigen::VectorXd weighted = residual.array() / sigma2.array();
    Eigen::VectorXd diag_term = dh_w.array() * weighted.array();

    Eigen::VectorXcd Finv_Lxi = spectralToComplex(Lxi, plan_back, fft_in, fft_out); 
    double term3 = -(Finv_Lxi.real().dot(diag_term));

    return std::real(term1 + term2) + term3;
}

// General objective function for finding the posterior mode
template <typename FuncH>
double calculateObjective(
    const Eigen::VectorXcd& V_current,      
    const Eigen::VectorXcd& g_Vn,           
    const Eigen::VectorXd& observations,     
    const Eigen::VectorXd& model_variances,  
    const Eigen::VectorXd& obs_variances,    
    FuncH h,
    fftw_plan plan_back,
    fftw_complex* fft_in,
    fftw_complex* fft_out
) {
    Eigen::VectorXcd forecast_residual = V_current - g_Vn;
    double term1 = (forecast_residual.cwiseAbs2().array() / (2.0 * model_variances.array())).sum();

    Eigen::VectorXcd Z_real_space = spectralToComplex(V_current, plan_back, fft_in, fft_out);
    Eigen::VectorXd h_Z = Z_real_space.real().unaryExpr(h);
    
    Eigen::ArrayXd diff = observations - h_Z;
    double term2 = (diff.square() / (2.0 * obs_variances.array())).sum();

    return term1 + term2;
}

// Fast Hessian-vector multiplication to avoid explicit large matrix allocation
void applyHessian_NoAlloc(
    const Eigen::VectorXcd& p,
    const Eigen::VectorXd& diag_D_real,
    const Eigen::VectorXd& model_variances,
    Eigen::VectorXcd& out,    
    Eigen::VectorXcd& scratch,
    fftw_plan plan_back,
    fftw_plan plan_forw,
    fftw_complex* fft_in,
    fftw_complex* fft_out
) {
    out.array() = p.array() / model_variances.array().cast<std::complex<double>>();
    scratch = spectralToComplex(p, plan_back, fft_in, fft_out); 
    scratch.array() *= diag_D_real.array().cast<std::complex<double>>();
    out += complexToSpectral(scratch, plan_forw, fft_in, fft_out); 
}

// Computes the gradient of the objective function in spectral space
void calculateGradient_NoAlloc(
    const Eigen::VectorXcd& V_current,      
    const Eigen::VectorXcd& g_Vn,           
    const Eigen::VectorXd& observations,     
    const Eigen::VectorXd& model_variances,  
    const Eigen::VectorXd& obs_variances,    
    double (*h)(double),
    double (*dh)(double),
    Eigen::VectorXcd& grad_out,
    fftw_plan plan_back,
    fftw_complex* fft_in,
    fftw_complex* fft_out
) {
    grad_out.array() = (V_current.array() - g_Vn.array()) / model_variances.array().cast<std::complex<double>>();
    
    Eigen::VectorXcd Z_complex = spectralToComplex(V_current, plan_back, fft_in, fft_out); 
    Eigen::VectorXd Z_real = Z_complex.real();
    
    Eigen::VectorXd h_Z = Z_real.unaryExpr(h);
    Eigen::VectorXd dh_Z = Z_real.unaryExpr(dh);
    
    Eigen::VectorXd obs_residual = h_Z - observations;
    Eigen::VectorXd weighted_obs_residual = obs_residual.array() / obs_variances.array();
    
    Eigen::MatrixXcd H_Z = (dh_Z.array() * weighted_obs_residual.array()).matrix().cast<std::complex<double>>();
    
    grad_out += spectralToComplex(H_Z, plan_back, fft_in, fft_out);
}

// Iterative Conjugate Gradient solver for Newton system (H * p = -grad)
template <typename HessianAction>
void conjugateGradientSolver_NoAlloc(
    const Eigen::VectorXcd& b,
    HessianAction hessian_action,
    Eigen::VectorXcd& x_out, 
    Eigen::VectorXcd& r,
    Eigen::VectorXcd& p,
    Eigen::VectorXcd& Ap,
    int max_iter = 50,
    double tolerance = 1e-5
) {
    x_out.setZero();
    r = b; 
    p = r;
    double rs_old = r.squaredNorm();
    if (std::sqrt(rs_old) < tolerance) return;

    for (int i = 0; i < max_iter; ++i) {
        hessian_action(p, Ap); 
        std::complex<double> pAp = p.dot(Ap);
        double alpha = rs_old / std::real(pAp);
        x_out += alpha * p;
        r -= alpha * Ap;
        double rs_new = r.squaredNorm();
        if (std::sqrt(rs_new) < tolerance) break;
        p = r + (rs_new / rs_old) * p;
        rs_old = rs_new;
    }
}

// Constructs the full Hessian matrix for importance sampling weight calculations
template <typename FuncH, typename FuncDH, typename FuncDDH>
Eigen::MatrixXcd computeFullHessian(
    const Eigen::VectorXcd& V_current,
    const Eigen::VectorXd& observations,
    const Eigen::VectorXd& model_variances,
    const Eigen::VectorXd& obs_variances,
    FuncH h,
    FuncDH dh,
    FuncDDH ddh,
    fftw_plan plan_back,
    fftw_complex* fft_in,
    fftw_complex* fft_out
) {
    const int N = V_current.size();
    Eigen::MatrixXcd H = Eigen::MatrixXcd::Zero(N, N);
    H.diagonal() = 1.0 / model_variances.array();

    Eigen::VectorXcd Z_complex = spectralToComplex(V_current, plan_back, fft_in, fft_out);
    Eigen::VectorXd Z = Z_complex.real();

    Eigen::VectorXd h_Z = Z.unaryExpr(h);
    Eigen::VectorXd dh_Z = Z.unaryExpr(dh);
    Eigen::VectorXd ddh_Z = Z.unaryExpr(ddh);
    Eigen::VectorXd residual = h_Z - observations;

    Eigen::VectorXd diag_D = (ddh_Z.array() * residual.array() + dh_Z.array().square())
                              / obs_variances.array();

    for (int j = 0; j < N; ++j) {
        Eigen::VectorXcd e_j = Eigen::VectorXcd::Zero(N);
        e_j(j) = 1.0;
        
        Eigen::VectorXcd p_prime = spectralToComplex(e_j, plan_back, fft_in, fft_out);
        Eigen::VectorXcd p_prime_prime = p_prime.array() * diag_D.array().cast<std::complex<double>>();
        Eigen::VectorXcd col_j = spectralToComplex(p_prime_prime, plan_back, fft_in, fft_out); 

        H.col(j) += col_j;
    }
    return H;
}

// SKSEquation Constructor: Sets up spectral operators and FFTW plans
SKSEquation::SKSEquation(int N, double L, double dt, double nu, int particle_count, 
                         const std::complex<double>& g, double obs_sigma, double inflation)
    : N(N), L(L), dt(dt), nu(nu), g(g), inflation_factor(inflation), 
      dist(0.0, 1.0), 
      V_particles(particle_count, Eigen::VectorXcd(N)),
      V_particles_deterministic(particle_count, Eigen::VectorXcd(N)), 
      V_ref(N),                           
      V_naive(N),
      U_particles(particle_count, Eigen::VectorXcd(N)),
      U_ref(N),
      U_naive(N),
      Xi_samples(particle_count, Eigen::VectorXcd(N)),
      ParticleMinimums(particle_count, std::make_pair(0.0, Eigen::VectorXcd(N))), 
      MinHessians(particle_count, Eigen::MatrixXcd(N, N)),
      PosteriorSampleUnweighted(particle_count, Eigen::VectorXcd(N)),
      Lambdas(particle_count),
      minCholeschys(particle_count, Eigen::MatrixXcd(N, N)),
      PosteriorWeights(particle_count, 1.0/particle_count),
      observations(N) {
    
    fft_in  = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * N);
    fft_out = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * N);
    plan_forward  = fftw_plan_dft_1d(N, fft_in, fft_out, FFTW_FORWARD, FFTW_MEASURE);
    plan_backward = fftw_plan_dft_1d(N, fft_in, fft_out, FFTW_BACKWARD, FFTW_MEASURE);

    // Set up wave numbers and linear operators in spectral space
    omega.resize(N);
    for (int i = 0; i < N; ++i) {
        int k = (i <= N / 2) ? i : i - N;
        omega[i] = std::complex<double>(0, 2 * M_PI * k / L);
    }
    Eigen::VectorXcd w2 = omega.array().square();
    Eigen::VectorXcd w4 = w2.array().square();
    AN = -w2 - nu * w4;
    expANdt = (AN.array() * dt).exp();
    
    phi.resize(N);
    for (int i = 0; i < N; ++i) {
        if (std::abs(AN[i]) < 1e-12) {
            phi[i] = dt;
        } else {
            phi[i] = std::real((expANdt[i] - 1.0) / AN[i]);
        }
    }
    
    model_variances.resize(N);
    for (int i = 0; i <= N / 2; ++i) {
        if (std::abs(AN[i]) < 1e-14) model_variances[i] = dt;
        else {
            std::complex<double> denom = 2.0 * AN[i];
            std::complex<double> num   = std::exp(2.0 * AN[i] * dt) - 1.0;
            model_variances[i] = std::real(num / denom);
        }
        if (i > 0) model_variances[N - i] = model_variances[i];
    }
    
    obs_variances = Eigen::VectorXd::Constant(N, obs_sigma * obs_sigma);
}

SKSEquation::~SKSEquation() {
    fftw_destroy_plan(plan_forward);
    fftw_destroy_plan(plan_backward);
    fftw_free(fft_in);
    fftw_free(fft_out);
}

// Set initial state for reference, naive, and filter ensembles
void SKSEquation::initializeParticles() {
    Eigen::VectorXcd U_phys(N);
    double dx = L / N;
    for (int i = 0; i < N; ++i) {
        double x = i * dx;
        U_phys[i] = { std::cos(x / 16.0) * (1.0 + std::sin(x / 16.0)), 0.0 };
    }
    U_ref = U_phys;
    U_naive = U_phys;
    V_ref = complexToSpectral(U_phys, plan_forward, fft_in, fft_out);
    V_naive = V_ref;

    for (size_t i = 0; i < V_particles.size(); ++i) {
        V_particles[i] = V_ref;
        V_particles_deterministic[i] = V_ref; 
        U_particles[i] = U_phys;
    }
    
    enforceSymmetry(V_ref);
    enforceSymmetry(V_naive);
    for(auto& v : V_particles) enforceSymmetry(v);
    for(auto& v : V_particles_deterministic) enforceSymmetry(v);
}

void SKSEquation::syncDeterministicToParticles() {
    for(size_t i=0; i<V_particles.size(); ++i) {
        V_particles_deterministic[i] = V_particles[i];
    }
}

// Integration steps for ensemble particles
void SKSEquation::stochasticStepParticles() {
    for (size_t i = 0; i < V_particles.size(); ++i) {
        Eigen::VectorXcd U_temp = spectralToComplex(V_particles[i], plan_backward, fft_in, fft_out);
        Eigen::VectorXcd NV = compute_nonlinear_term(U_temp);
        Eigen::VectorXcd noise = generate_noise(gen);
        V_particles[i] = expANdt.array() * V_particles[i].array() + NV.array() + noise.array();
        
        enforceSymmetry(V_particles[i]);
    }
}

// Deterministic step used as the forecast baseline for the implicit mapping
void SKSEquation::deterministicStepParticles() {
    for (size_t i = 0; i < V_particles_deterministic.size(); ++i) {
        Eigen::VectorXcd U_det = spectralToComplex(V_particles_deterministic[i], plan_backward, fft_in, fft_out);
        Eigen::VectorXcd NV = compute_nonlinear_term(U_det);
        V_particles_deterministic[i] = expANdt.array() * V_particles_deterministic[i].array() + NV.array();
        
        enforceSymmetry(V_particles_deterministic[i]);
    }
}

void SKSEquation::stochasticStepReference() {
    Eigen::VectorXcd NV = compute_nonlinear_term(U_ref);
    Eigen::VectorXcd noise = generate_noise(gen);
    V_ref = expANdt.array() * V_ref.array() + NV.array() + noise.array();
    
    enforceSymmetry(V_ref);
    U_ref = spectralToComplex(V_ref, plan_backward, fft_in, fft_out);
}

void SKSEquation::stochasticStepNaive() {
    Eigen::VectorXcd NV = compute_nonlinear_term(U_naive);
    Eigen::VectorXcd noise = generate_noise(gen);
    V_naive = expANdt.array() * V_naive.array() + NV.array() + noise.array();
    
    enforceSymmetry(V_naive);
    U_naive = spectralToComplex(V_naive, plan_backward, fft_in, fft_out);
}

// Simulate physical observations from the reference state with Gaussian noise
void SKSEquation::generateReferenceObservations(){
    for (int i = 0; i < N; ++i) {
        double mean = h(U_ref[i].real());
        std::normal_distribution<double> obs_dist(mean, std::sqrt(obs_variances[i]));
        observations[i] = obs_dist(gen);
    }
}

// Nonlinear term computation using the pseudospectral method (transform to real space and back)
Eigen::VectorXcd SKSEquation::compute_nonlinear_term(const Eigen::VectorXcd& U_real) const {
    Eigen::VectorXcd U2 = (U_real.array().real().square()).cast<std::complex<double>>();
    Eigen::VectorXcd V2 = complexToSpectral(U2, plan_forward, fft_in, fft_out);
    Eigen::VectorXcd nonlinear = (-0.5 * omega.array() * V2.array()).matrix();
    return phi.array() * nonlinear.array();
}

// Generate colored noise in spectral space matching the discretized SKS dynamics
Eigen::VectorXcd SKSEquation::generate_noise(std::mt19937& gen) {
    Eigen::VectorXcd noise(N);
    std::complex<double> z_dc(dist(gen), 0.0);
    double scale_dc = std::sqrt(model_variances[0]);
    noise[0] = scale_dc * z_dc * g;

    int half_N = N / 2; 
    for (int i = 1; i <= half_N; ++i) {
        double real_noise = dist(gen);
        double imag_noise = dist(gen);
        std::complex<double> z(real_noise, imag_noise);
        double scale = std::sqrt(model_variances[i]);
        std::complex<double> val = scale * z * g;
        noise[i] = val;
        noise[N - i] = std::conj(val);
    }
    return noise;
}

Eigen::VectorXd SKSEquation::getVariancesForInterval(double total_dt) {
    return Eigen::VectorXd::Constant(N, total_dt);
}

// Newton-Conjugate Gradient optimizer to find the mode of the posterior distribution
std::tuple<double, Eigen::VectorXcd, Eigen::MatrixXcd> SKSEquation::newtonCGOptimizer(
    const Eigen::VectorXcd& V_start, 
    const Eigen::VectorXcd& g_Vn, 
    const Eigen::VectorXd& observations,
    const Eigen::VectorXd& model_variances, 
    const Eigen::VectorXd& obs_variances,
    int p_id, int current_step, DebugLogger* debug
) {
    Eigen::VectorXcd V_current = V_start;
    int max_newton_iter = 20; 
    double grad_tolerance = 1e-3;
    
    Eigen::VectorXcd grad(N), p_k(N), cg_r(N), cg_p(N), cg_Ap(N), hess_scratch(N);
    auto ptr_h = &SKSEquation::h;
    auto ptr_dh = &SKSEquation::dh;
    auto ptr_ddh = &SKSEquation::ddh;

    for (int k = 0; k < max_newton_iter; ++k) {
        calculateGradient_NoAlloc(
            V_current, g_Vn, observations, model_variances, obs_variances, 
            ptr_h, ptr_dh, grad, plan_backward, fft_in, fft_out
        );
        
        double grad_norm = grad.norm();
        double current_obj = calculateObjective(V_current, g_Vn, observations, model_variances, obs_variances, ptr_h, plan_backward, fft_in, fft_out);

        if(debug) debug->logOpt(current_step, p_id, k, current_obj, grad_norm);

        if (grad_norm < grad_tolerance) break;

        Eigen::VectorXcd Z_c = spectralToComplex(V_current, plan_backward, fft_in, fft_out);
        Eigen::VectorXd Z = Z_c.real();
        Eigen::VectorXd hZ = Z.unaryExpr(ptr_h);
        Eigen::VectorXd dhZ = Z.unaryExpr(ptr_dh);
        Eigen::VectorXd ddhZ = Z.unaryExpr(ptr_ddh);
        Eigen::VectorXd res = hZ - observations;
        Eigen::VectorXd diag_D = (ddhZ.array()*res.array() + dhZ.array().square()) / obs_variances.array();

        auto hess_act = [&](const Eigen::VectorXcd& p, Eigen::VectorXcd& out) {
            applyHessian_NoAlloc(p, diag_D, model_variances, out, hess_scratch, plan_backward, plan_forward, fft_in, fft_out);
        };

        conjugateGradientSolver_NoAlloc(-grad, hess_act, p_k, cg_r, cg_p, cg_Ap, 20, 1e-2);

        // Armijo line search for convergence stability
        double alpha = 1.0;
        double c = 1e-4;
        while (true) {
            Eigen::VectorXcd V_next = V_current + alpha * p_k;
            double obj_next = calculateObjective(V_next, g_Vn, observations, model_variances, obs_variances, ptr_h, plan_backward, fft_in, fft_out);
            if (obj_next <= current_obj + c * alpha * grad.dot(p_k).real()) {
                V_current = V_next;
                break;
            }
            alpha *= 0.5;
            if (alpha < 1e-5) break; 
        }
    }
    
    enforceSymmetry(V_current);

    double final_obj = calculateObjective(V_current, g_Vn, observations, model_variances, obs_variances, ptr_h, plan_backward, fft_in, fft_out);
    Eigen::MatrixXcd Hessian = computeFullHessian(V_current, observations, model_variances, obs_variances, ptr_h, ptr_dh, ptr_ddh, plan_backward, fft_in, fft_out);
    return {final_obj, V_current, Hessian};
}

// Find local minima for all particles in the ensemble simultaneously
void SKSEquation::minimizeParticlesPosterior(int accumulation_steps, int current_global_step, DebugLogger* debug) {
    Eigen::VectorXd effective_variances = getVariancesForInterval(dt * accumulation_steps) * this->inflation_factor;

    if (debug && current_global_step == accumulation_steps) { 
        std::cout << "[Variance Check] Model Var Norm: " << effective_variances.norm() 
                  << " | Obs Var Norm: " << obs_variances.norm() 
                  << " (Inflation: " << this->inflation_factor << ")" << std::endl;
    }

    for (size_t i = 0; i < ParticleMinimums.size(); ++i) {    
        auto result = newtonCGOptimizer(
            V_particles[i],               
            V_particles_deterministic[i], 
            observations, 
            effective_variances,
            obs_variances,
            i, current_global_step, debug
        );
        ParticleMinimums[i] = {std::get<0>(result), std::get<1>(result)};
        MinHessians[i] = std::get<2>(result);
    }
}

// Solve the equation F(X) = F(mode) + 0.5*|xi|^2 along directions from the Hessian
void SKSEquation::samplePosterior(int accumulation_steps) {
    Eigen::VectorXd effective_variances = getVariancesForInterval(dt * accumulation_steps) * this->inflation_factor;

    auto ptr_h = &SKSEquation::h;
    auto ptr_dh = &SKSEquation::dh;

    for (size_t i = 0; i < V_particles.size(); ++i) {
        double phi = ParticleMinimums[i].first;
        Eigen::VectorXcd mu = ParticleMinimums[i].second;
        Eigen::MatrixXcd Hessian = MinHessians[i];
        
        Eigen::VectorXcd g_Vn = V_particles_deterministic[i];
        Eigen::VectorXcd xi = Xi_samples[i];
        double rho = xi.squaredNorm();
        double norm_xi = std::sqrt(std::max(rho, 1e-12));
        Eigen::VectorXcd eta = xi / norm_xi;  

        // Regularization for Cholesky decomposition of the Hessian
        double eps = 1e-10;
        Eigen::LLT<Eigen::MatrixXcd> llt;
        bool success = false;

        for (int attempt = 0; attempt < 5; ++attempt) {
            Eigen::MatrixXcd H_reg = Hessian + eps * Eigen::MatrixXcd::Identity(Hessian.rows(), Hessian.cols());
            llt.compute(H_reg); 
            if (llt.info() == Eigen::Success) {
                success = true;
                break;
            }
            eps *= 10.0; 
        }

        if (!success) {
            std::cerr << "  [ERROR] Cholesky failure particle " << i << "\n";
            continue;
        }

        Eigen::MatrixXcd L_H = llt.matrixL();
        minCholeschys[i] = L_H; 

        Eigen::VectorXcd direction = L_H.triangularView<Eigen::Lower>().adjoint().solve(eta); 

        double lambda = std::sqrt(rho);
        Eigen::MatrixXcd Identity = Eigen::MatrixXcd::Identity(N, N);

        // Map Gaussian variable xi to posterior sample via scalar root finding
        auto scalarF = [&](double lam) -> double {
            Eigen::VectorXcd Vtest = mu + lam * direction;
            return calculateF(Vtest, g_Vn, effective_variances, observations, obs_variances, ptr_h, plan_backward, fft_in, fft_out)
                   - phi - 0.5 * rho;
        };

        auto scalarDF = [&](double lam) -> double {
            return calculateFPrime(lam, mu, g_Vn, Identity, direction, effective_variances, obs_variances, observations, ptr_h, ptr_dh, plan_backward, fft_in, fft_out);
        };

        for (int it = 0; it < 15; ++it) {
            double f_val = scalarF(lambda);
            double df_val = scalarDF(lambda);
            if (std::abs(f_val) < 1e-10 || std::abs(df_val) < 1e-12) break;
            lambda -= f_val / df_val;
            if (lambda <= 0.0) lambda = 1e-8; 
        }

        Lambdas[i] = lambda;
        PosteriorSampleUnweighted[i] = mu + lambda * direction;
        
        enforceSymmetry(PosteriorSampleUnweighted[i]);
    }
}

// Compute importance weights based on the Jacobian of the implicit mapping
void SKSEquation::computeWeights(int accumulation_steps) {
    Eigen::VectorXd effective_variances = getVariancesForInterval(dt * accumulation_steps) * this->inflation_factor;
    
    const int d = N;
    std::vector<double> log_weights(V_particles.size());
    
    auto ptr_h = &SKSEquation::h;
    auto ptr_dh = &SKSEquation::dh;

    for (size_t i = 0; i < V_particles.size(); ++i) {
        double phi = ParticleMinimums[i].first;
        Eigen::MatrixXcd L = minCholeschys[i]; 
        Eigen::VectorXcd xi = Xi_samples[i];
        double lambda = Lambdas[i];
        
        double rho = xi.squaredNorm();
        double norm_xi = std::sqrt(std::max(rho, 1e-12));
        Eigen::VectorXcd eta = xi / norm_xi;

        Eigen::VectorXcd direction = L.triangularView<Eigen::Lower>().adjoint().solve(eta);

        double logAbsDetL = 0.0;
        for (int j = 0; j < L.rows(); ++j)
            logAbsDetL += std::log(std::abs(L(j,j)));
        
        double logDetTerm = -logAbsDetL;

        Eigen::MatrixXcd Identity = Eigen::MatrixXcd::Identity(N, N);
        
        double Fprime = calculateFPrime(
            lambda,
            ParticleMinimums[i].second,
            V_particles_deterministic[i],
            Identity, 
            direction, 
            effective_variances,
            obs_variances,
            observations,
            ptr_h,
            ptr_dh,
            plan_backward, 
            fft_in, 
            fft_out
        );

        double dLambda_dRho = 1.0 / (2.0 * Fprime);

        // The weight accounting for the transformation from N(0,I) to the posterior
        double log_w = -phi + logDetTerm
                + (1.0 - d/2.0) * std::log(rho)
                + (d - 1) * std::log(std::abs(lambda))
                + std::log(std::abs(dLambda_dRho));
        
        log_weights[i] = log_w;
    }

    // Normalize weights using Log-Sum-Exp for numerical stability
    double maxLogW = *std::max_element(log_weights.begin(), log_weights.end());
    for (size_t i = 0; i < log_weights.size(); ++i)
        PosteriorWeights[i] = std::exp(log_weights[i] - maxLogW);
    double sumW = std::accumulate(PosteriorWeights.begin(), PosteriorWeights.end(), 0.0);
    for (double &w : PosteriorWeights) w /= sumW;
}

// Low-variance resampling of the particles according to their importance weights
void SKSEquation::resampleParticles() {
    const size_t M = V_particles.size();
    std::vector<Eigen::VectorXcd> V_new_particles;
    V_new_particles.reserve(M);
    std::vector<int> indices(M);
    std::iota(indices.begin(), indices.end(), 0);

    std::vector<int> deterministic_counts(M, 0);
    double fractional_sum = 0.0;

    for (size_t i = 0; i < M; ++i) {
        double expected_count = PosteriorWeights[i] * M;
        deterministic_counts[i] = static_cast<int>(std::floor(expected_count));
        fractional_sum += expected_count - deterministic_counts[i];
        for (int count = 0; count < deterministic_counts[i]; ++count) {
            V_new_particles.push_back(PosteriorSampleUnweighted[i]);
        }
    }

    size_t remaining_particles = M - V_new_particles.size();
    if (remaining_particles > 0) {
        std::vector<double> residual_weights(M);
        double sum_of_fractional_parts = 0.0;
        for (size_t i = 0; i < M; ++i) {
            residual_weights[i] = (PosteriorWeights[i] * M) - deterministic_counts[i];
            sum_of_fractional_parts += residual_weights[i];
        }
        if (sum_of_fractional_parts > 0.0) {
            for (double& weight : residual_weights) weight /= sum_of_fractional_parts;
        } else {
            residual_weights = std::vector<double>(M, 1.0 / M);
        }
        std::discrete_distribution<> resample_dist(residual_weights.begin(), residual_weights.end());
        for (size_t k = 0; k < remaining_particles; ++k) {
            int sampled_index = resample_dist(gen);
            V_new_particles.push_back(PosteriorSampleUnweighted[sampled_index]);
        }
    }
    V_particles = V_new_particles;
    PosteriorWeights = std::vector<double>(M, 1.0 / M);

    syncDeterministicToParticles();
}

// Print simulation diagnostics including spectral and real space errors
void SKSEquation::summaryInformation() {
    
    Eigen::VectorXcd U_ensemble_mean = Eigen::VectorXcd::Zero(N);
    Eigen::VectorXcd V_ensemble_mean = Eigen::VectorXcd::Zero(N);
    
    double weight = 1.0 / V_particles.size();
    
    for (size_t i = 0; i < V_particles.size(); ++i) {
        V_ensemble_mean += weight * V_particles[i];
        Eigen::VectorXcd U_temp = spectralToComplex(V_particles[i], plan_backward, fft_in, fft_out);
        U_ensemble_mean += weight * U_temp;
    }

    double err_filter_vs_ref_spectral = (V_ensemble_mean - V_ref).norm();
    double err_naive_vs_ref_spectral  = (V_naive - V_ref).norm();
    double err_filter_vs_naive_spectral = (V_ensemble_mean - V_naive).norm();

    double err_filter_vs_ref_real = (U_ensemble_mean - U_ref).norm();
    double err_naive_vs_ref_real  = (U_naive - U_ref).norm();
    double err_obs_vs_ref_real = (observations - U_ref.real()).norm();

    std::cout << "\n===== SUMMARY RESULTS =====\n";
    std::cout << "Error (Filter Mean vs Reference) [Fourier] : " << err_filter_vs_ref_spectral << "\n";
    std::cout << "Error (Naive vs Reference)       [Fourier] : " << err_naive_vs_ref_spectral << "\n";
    std::cout << "Error (Filter Mean vs Reference) [Real]    : " << err_filter_vs_ref_real << "\n";
    std::cout << "Error (Naive vs Reference)       [Real]    : " << err_naive_vs_ref_real << "\n";
    std::cout << "Error (Observations vs Reference)[Real]    : " << err_obs_vs_ref_real << "\n"; 
    
    std::cout << "DEBUG: |Mean_Real|=" << U_ensemble_mean.norm() 
              << " |Ref_Real|=" << U_ref.norm() 
              << " |Imag_Leakage|=" << U_ensemble_mean.imag().norm() << "\n";
    
    std::cout << "============================\n";
}

void SKSEquation::saveState(std::ofstream& f_obs, 
                            std::ofstream& f_ref, 
                            std::ofstream& f_naive, 
                            std::ofstream& f_weighted, 
                            int step) {
    
    Eigen::VectorXcd U_weighted_complex = Eigen::VectorXcd::Zero(N);
    double weight = 1.0 / V_particles.size();
    for (size_t i = 0; i < V_particles.size(); ++i) {
        Eigen::VectorXcd U_particle_real = spectralToComplex(V_particles[i], plan_backward, fft_in, fft_out);
        U_weighted_complex += weight * U_particle_real;
    }

    auto writeToStream = [&](std::ofstream& out, const Eigen::VectorXd& data) {
        if (!out.is_open()) return;
        out << step;
        for (int i = 0; i < data.size(); ++i) {
            out << "," << data[i];
        }
        out << "\n";
    };

    writeToStream(f_obs, observations);
    writeToStream(f_ref, U_ref.real());
    writeToStream(f_naive, U_naive.real());
    writeToStream(f_weighted, U_weighted_complex.real());
}

void SKSEquation::saveDebugData(std::ofstream& f_var, std::ofstream& f_means, int step, int accumulation_steps) {
    
    if (f_var.is_open()) {
        Eigen::VectorXd effective_variances = getVariancesForInterval(dt * accumulation_steps);
        f_var << step;
        for(int i=0; i<effective_variances.size(); ++i) {
            f_var << "," << effective_variances[i];
        }
        f_var << "\n";
    }

    if (f_means.is_open()) {
        Eigen::VectorXcd ensemble_mean = Eigen::VectorXcd::Zero(N);
        double weight = 1.0 / V_particles.size();
        for (size_t i = 0; i < V_particles.size(); ++i) {
            ensemble_mean += weight * V_particles[i];
        }
        Eigen::VectorXcd U_mean = spectralToComplex(ensemble_mean, plan_backward, fft_in, fft_out);

        f_means << step;
        for(int i=0; i<N; ++i) {
            f_means << "," << U_mean[i].real();
        }
        f_means << "\n";
    }
}

void SKSEquation::saveWeights(std::ofstream& f_weights, int step) {
    if (f_weights.is_open()) {
        f_weights << step;
        for (double w : PosteriorWeights) {
            f_weights << "," << w;
        }
        f_weights << "\n";
    }
}

// Calculate and save RMSE and Effective Sample Size (ESS) metrics
void SKSEquation::saveMetrics(std::ofstream& f_metrics, int step) {
    if (!f_metrics.is_open()) return;

    Eigen::VectorXcd V_mean = Eigen::VectorXcd::Zero(N);
    for (size_t i = 0; i < V_particles.size(); ++i) {
        V_mean += PosteriorWeights[i] * V_particles[i];
    }
    Eigen::VectorXcd U_mean_complex = spectralToComplex(V_mean, plan_backward, fft_in, fft_out);
    Eigen::VectorXd U_mean = U_mean_complex.real();

    double rmse_filter = (U_mean - U_ref.real()).norm() / std::sqrt(N);
    double rmse_naive = (U_naive.real() - U_ref.real()).norm() / std::sqrt(N);

    double sum_sq = 0.0;
    for (double w : PosteriorWeights) {
        sum_sq += w * w;
    }
    double ess = 1.0 / (sum_sq + 1e-16); 

    f_metrics << step << "," << rmse_filter << "," << rmse_naive << "," << ess << "\n";
}

// Generate symmetric white noise for the implicit mapping reference (xi ~ N(0,I))
void SKSEquation::sampleXi() {
    for (Eigen::VectorXcd& sample : Xi_samples){
        std::complex<double> z_dc(dist(gen), 0.0);
        sample[0] = z_dc; 

        int half_N = N / 2; 
        for (int i = 1; i <= half_N; ++i) {
            double real_noise = dist(gen);
            double imag_noise = dist(gen);
            std::complex<double> z(real_noise, imag_noise);
            
            sample[i] = z;
            sample[N - i] = std::conj(z);
        }
    } 
}