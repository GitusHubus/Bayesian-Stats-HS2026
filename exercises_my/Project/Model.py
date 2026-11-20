import numpy as np
from scipy.special import eval_legendre
from colossus.cosmology import cosmology
from classy import Class
from EH_fast import P_lin_EH_fast

# Pre-defined quantities

# Free parameters: order = position in theta
PARAM_NAMES = ("Om", "h", "sigma8", "b", "sigma_v", "N") #Om: Mass, h: Hubble/100, sigma8: Amp of matter fluctuation, b: galaxy bias, sigma_v: Finger of God
                                                         #N: Shot noise   
#Physical ranges
PHYSICAL = {"Om": (0, 1), "sigma8": (0, np.inf), "b": (0, np.inf), "sigma_v": (0, np.inf)}

# Fixed in this analysis
FIXED = {"ns": 0.965, "omega_b": 0.02237}  #ns: spectral tilt, omega_b: Baryon density

# Reasonable reference values (Planck-like cosmology, typical LRG values)
FIDUCIAL = {"Om": 0.315, "h": 0.674, "sigma8": 0.81,
            "b": 2.0, "sigma_v": 4.0, "N": 500.0}

# Prior Sets

PRIOR_BASE = {                                  
    "Om":      ("uniform", 0.1, 0.6),
    "h":       ("uniform", 0.5, 0.9),
    "sigma8":  ("uniform", 0.4, 1.2),
    "b":       ("uniform", 0.5, 4.0),
    "sigma_v": ("uniform", 0.0, 10.0),
    "N":       ("uniform", -5000, 5000),
}

PRIORS = {                                                              # Different sets of priors
    
    "base":     PRIOR_BASE,                                             # Everything uniform
    
    "S8_gauss": {**PRIOR_BASE, "S8": ("gaussian",  0.832, 0.013)},      # Group 1 — external cosmology prior (S8), centred on Planck:
    "S8_t3":    {**PRIOR_BASE, "S8": ("student_t", 0.832, 0.013, 3)},   # when prior and data agree, does the prior's shape matter?
    "S8_t1":    {**PRIOR_BASE, "S8": ("student_t", 0.832, 0.013, 1)},
            
    "b_gauss": {**PRIOR_BASE, "b":  ("gaussian", 2.0, 0.2)},            # Group 2 — nuisance prior (b): how does a prior on b propagate
    "b_t3":    {**PRIOR_BASE, "b": ("student_t", 2.0, 0.2, 3)},         # through the b–σ8 degeneracy into σ8 and S8?
    "b_t1":    {**PRIOR_BASE, "b": ("student_t", 2.0, 0.2, 1)},

    "S8_gauss_offset": {**PRIOR_BASE, "S8":  ("gaussian", 0.77, 0.02)}, # Group 3 — S8 prior offset from the data (conflict):
    "S8_t3_offset": {**PRIOR_BASE, "S8": ("student_t", 0.77, 0.02, 3)}, # does a Gaussian force a compromise, while heavy tails let the data win?
    "S8_t1_offset": {**PRIOR_BASE, "S8": ("student_t", 0.77, 0.02, 1)},

    "b_gauss_offset": {**PRIOR_BASE, "b": ("gaussian",  2.4, 0.2)},     # Group 4 — b prior offset (no data conflict detectable along the degeneracy):
    "b_t3_offset":    {**PRIOR_BASE, "b": ("student_t", 2.4, 0.2, 3)},  # does a wrong nuisance assumption silently bias S8, whatever the tails?
    "b_t1_offset":    {**PRIOR_BASE, "b": ("student_t", 2.4, 0.2, 1)},

    "S8_narrow": {**PRIOR_BASE, "S8":  ("uniform", 0.810, 0.855)},      # Group 5 — hard-edged (uniform) priors with matched width:
    "b_narrow": {**PRIOR_BASE, "b":  ("uniform", 1.65, 2.35)},          # how do hard walls compare with smooth shapes?
}

# Models for linear matter power spectrum

def growth_rate(Om, z):
    Omega_m = Om*(1+z)**3 / (Om*(1+z)**3 + 1 - Om)
    return Omega_m**0.55
    
def P_lin_EH(k, Om, h, sigma8, z, omega_b=FIXED["omega_b"], ns=FIXED["ns"]):
    params = {"flat": True, "H0": 100*h, "Om0": Om, "Ob0": FIXED["omega_b"]/h**2,
              "sigma8": sigma8, "ns": ns}
    
    cosmo = cosmology.setCosmology("run", params)
    
    P = cosmo.matterPowerSpectrum(k, z, model="eisenstein98") #Power spectrum from Eisenstein Hu
    f = growth_rate(Om,z)                                     #Added Growth Rate to align output with class
    
    return P, f 

def P_lin_CLASS(k_hMpc, Om, h, sigma8, z, omega_b=FIXED["omega_b"], ns=FIXED["ns"]):
    """Linear matter P(k) at redshift z from CLASS. k in h/Mpc, P in (Mpc/h)^3."""
    omega_cdm = Om * h**2 - omega_b              # CLASS wants physical densities

    cosmo = Class()
    cosmo.set({
        "h": h, "omega_b": omega_b, "omega_cdm": omega_cdm,
        "n_s": ns, "sigma8": sigma8,             # CLASS finds the matching A_s itself
        "output": "mPk",                         # compute the matter power spectrum
        "P_k_max_h/Mpc": 1.2 * np.max(k_hMpc),   # covers every k_theory with a margin
        "z_max_pk": max(z, 1.0),                 # redshifts up to which P(k) is stored
    })
    cosmo.compute()                              # solve the Boltzmann equations

    # CLASS uses k in 1/Mpc and P in Mpc^3: convert from/to h-units
    P = np.array([cosmo.pk_lin(k * h, z) for k in k_hMpc]) * h**3
    f = cosmo.scale_independent_growth_factor_f(z)    # exact growth rate

    cosmo.struct_cleanup()                       # free memory before the next call
    return P, f

P_LIN = {"EH":   P_lin_EH_fast,
         "EH_COLOSSUS": P_lin_EH, 
         "CLASS": P_lin_CLASS}                   #Dict with all models

# Model of the powerspectrum
MU, W_MU = np.polynomial.legendre.leggauss(20)   # quadrature nodes and weights (fixed: compute once)

def model(theta, d, lin_model = "EH"):             #theta: Parameter values according to PARAM_NAMES, d: data, Model: CLASS or EH, EH is default
    
    """Predicted data vector for parameters theta (order as in PARAM_NAMES)."""
    p = dict(zip(PARAM_NAMES, theta))

    # 1. Linear matter power spectrum and growth rate at z_eff
    k = d.k_theory["0"]                                              # (2834,)
    P_lin, f = P_LIN[lin_model](k, p["Om"], p["h"], p["sigma8"], d.z_eff)        #Calculated with CLASS or HU

    # 2. Galaxy power spectrum in redshift space, on a (k, mu) grid
    K, M = k[:, None], MU[None, :]                                   # (2834, 1), (1, 20) For multiplication
    P_g = (p["b"] + f*M**2)**2 * P_lin[:, None] * np.exp(-(K*M*p["sigma_v"])**2)   # (2834, 20) Galaxy Power spectrum

    # 3. Project onto multipoles ell = 0, 2, 4 (all three: the window mixes them)
    P_ell = {}
    for ell in (0, 2, 4):
        L = eval_legendre(ell, MU)                                   # (20,) Legendre polynomials for ell and all mu_i
        P_ell[ell] = (2*ell + 1)/2 * np.sum(P_g * L * W_MU, axis=1) + p["N"] * (ell == 0)

    # 4. Stack in the order 0, 2, 4 and apply the window
    theory = np.concatenate([P_ell[0], P_ell[2], P_ell[4]])         # (8502,) Theory values for Powerspectrum
    return d.W @ theory                                             # Apply the window: "measure" the theory like DESI measured the data.
                                                                    # The survey geometry mixes nearby k and the multipoles; maps 8502 theory values → observed bins.

# Log Likelihood
def log_likelihood(theta, d, lin_model = "EH"):         #Assume Gaussian likelihood
    r = d.data - model(theta, d, lin_model)
    return -0.5 * (r @ d.Cinv @ r)

# Prior
# Log Priors
def log_prior(theta, prior):
    p = dict(zip(PARAM_NAMES, theta))     
    for name, (lo, hi) in PHYSICAL.items():               # Fix unphysical parameter values
        if not (lo < p[name] < hi):                  
            return -np.inf
                                                        
    p["S8"] = p["sigma8"] * np.sqrt(p["Om"] / 0.3)        # S8 is derived from other quantities

    lp = 0.0                                              # lp stores the sum of log probabilites
    for name, (kind, *args) in prior.items():
        x = p[name]
        if kind == "uniform":
            lo, hi = args
            if not (lo < x < hi):
                return -np.inf
        elif kind == "gaussian":
            mean, sd = args
            lp += -0.5 * ((x - mean) / sd)**2
        elif kind == "student_t":
            mean, scale, nu = args
            lp += -(nu + 1)/2 * np.log1p(((x - mean) / scale)**2 / nu)
        else:
            raise ValueError(f"unknown prior type {kind}")
    return lp

# Log Posterior

def log_posterior(theta, d, prior, lin_model = "EH"):
    lp = log_prior(theta, prior)
    if not np.isfinite(lp):                  # outside the prior: impossible θ
        return -np.inf                       # skip the (expensive, possibly failing) model
    return lp + log_likelihood(theta, d, lin_model)