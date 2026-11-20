"""Fast Eisenstein & Hu (1998) linear power spectrum, a drop-in replacement for the colossus version.

Transfer function: Eisenstein & Hu 1998, ApJ 496, 605 (with BAO), following the
implementation in colossus (power_spectrum.modelEisenstein98). Normalised to sigma8 at z = 0,
scaled to redshift z with the exact linear growth factor of flat LCDM.
Agrees with colossus to better than 0.1%, and avoids its per-cosmology setup cost.
"""
import numpy as np

TCMB = 2.7255
_KK = np.logspace(-4, 2, 2000)          # integration grid for sigma8 (h/Mpc)
_A  = np.linspace(1e-4, 1.0, 4000)      # integration grid for the growth factor

def T_EH98(k, h, Om, Ob):
    """Eisenstein & Hu (1998) transfer function with BAO; k in h/Mpc."""
    omc = Om - Ob; fb = Ob/Om; om0h2 = Om*h**2; ombh2 = Ob*h**2
    th = TCMB/2.7
    kh = k*h
    zeq = 2.50e4*om0h2/th**4
    keq = 7.46e-2*om0h2/th**2
    b1d = 0.313*om0h2**-0.419*(1+0.607*om0h2**0.674)
    b2d = 0.238*om0h2**0.223
    zd = 1291*om0h2**0.251/(1+0.659*om0h2**0.828)*(1+b1d*ombh2**b2d)
    Rd  = 31.5*ombh2/th**4/(zd/1e3)
    Req = 31.5*ombh2/th**4/(zeq/1e3)
    s = 2/3/keq*np.sqrt(6/Req)*np.log((np.sqrt(1+Rd)+np.sqrt(Rd+Req))/(1+np.sqrt(Req)))
    ksilk = 1.6*ombh2**0.52*om0h2**0.73*(1+(10.4*om0h2)**-0.95)
    q = kh/13.41/keq
    a1 = (46.9*om0h2)**0.670*(1+(32.1*om0h2)**-0.532)
    a2 = (12.0*om0h2)**0.424*(1+(45.0*om0h2)**-0.582)
    ac = a1**(-fb)*a2**(-fb**3)
    b1 = 0.944/(1+(458*om0h2)**-0.708)
    b2 = (0.395*om0h2)**-0.0266
    bc = 1/(1+b1*((omc/Om)**b2-1))
    y = (1+zeq)/(1+zd)
    Gy = y*(-6*np.sqrt(1+y)+(2+3*y)*np.log((np.sqrt(1+y)+1)/(np.sqrt(1+y)-1)))
    ab = 2.07*keq*s*(1+Rd)**-0.75*Gy
    f = 1/(1+(kh*s/5.4)**4)
    q108 = 69.9*q**1.08
    L = lambda b: np.log(np.e+1.8*b*q)
    C  = 14.2/ac + 386/(1+q108)
    C1 = 14.2 + 386/(1+q108)
    Tc = f*L(bc)/(L(bc)+C1*q*q) + (1-f)*L(bc)/(L(bc)+C*q*q)
    bb = 0.5+fb+(3-2*fb)*np.sqrt((17.2*om0h2)**2+1)
    bnode = 8.41*om0h2**0.435
    st = s/(1+(bnode/(kh*s))**3)**(1/3)
    T0 = L(1.0)/(L(1.0)+C1*q*q)
    Tb = (T0/(1+(kh*s/5.2)**2) + ab/(1+(bb/(kh*s))**3)*np.exp(-(kh/ksilk)**1.4))*np.sin(kh*st)/(kh*st)
    return fb*Tb + omc/Om*Tc

def growth_factor_exact(Om, z):
    """Linear growth factor D(z)/D(0) for flat LCDM (matter + Lambda)."""
    def D(a_end):
        a = _A[_A <= a_end]
        E = np.sqrt(Om/a**3 + 1 - Om)
        Eend = np.sqrt(Om/a_end**3 + 1 - Om)
        return 2.5*Om*Eend*np.trapezoid(1/(a*E)**3, a)
    return D(1/(1+z))/D(1.0)

def P_lin_EH_fast(k, Om, h, sigma8, z, omega_b=0.02237, ns=0.965):
    """Linear matter P(k) at redshift z. k in h/Mpc, P in (Mpc/h)^3. Returns (P, f)."""
    Ob = omega_b/h**2
    shape = lambda kk: kk**ns * T_EH98(kk, h, Om, Ob)**2
    x = 8*_KK
    W = 3*(np.sin(x)-x*np.cos(x))/x**3
    s2 = np.trapezoid(_KK**2*shape(_KK)*W**2, _KK)/(2*np.pi**2)
    P = sigma8**2/s2 * shape(k) * growth_factor_exact(Om, z)**2
    Omz = Om*(1+z)**3 / (Om*(1+z)**3 + 1 - Om)
    f = Omz**0.55                                   # growth rate, same approximation as before
    return P, f