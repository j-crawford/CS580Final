from jax import config

config.update("jax_enable_x64", True)

import jax.numpy as jnp
import jax.lax as lax

# This class will allow us to use a jax differentiable IVP model
from pyrelevon.autodiff.jax_ivp_structure import JaxIVPStructure
from pyrelevon.api.structure_ivp.solver_factory import make_ivp_solver

########################### Relevon model interface ############################
# These attributes link the model to parameter/stat-config files. Relevon needs
# parameter_names or n_params; kwargs and parameter_transforms are optional.
# parameter_names = ["k1",
#                    "k2",
#                    "k3",
#                    "k4",
#                    "k5",
#                    "k6",
#                    "k7",
#                    "k8",
#                    "k9",
#                    "k10",
#                    "C_0"]

parameter_names = [
                'r',#radius (unstretched length)
                'm',#mass
                'k',#90,0 spring constant
                'b',#1.47 for sphere, drag coefficient
                'g',#acceleration due to gravity
                'xcm_0',
                'ycm_0',
                'vx_0',
                'vy_0',
                's_0',
                'vs_0',
                'O_0',
                'w_0',
                ]

#x
# xcm=0;//x position of CM
# ycm=0;//y position of CM
# vx=80,#x velocity of the CM
# vy=80,#y velocity of the CM
# vs=0;//velocity of the spring
# O=0;//theda, angle of system
# w=2,#2,0 omega
# x1,y1
# x2,y2
# 'vx1',
# 'vy1',
# 'vx2',
# 'vy2',

#theta
# r=20;//radius (unstretched length)
# s=0;//-5,0 stretch of the spring
# m=10;//mass
# k=0;//90,0 spring constant
# b=1.47;//0.47 for sphere, drag coefficient
# g=9.8;//acceleration due to gravity
#x1_0, y1_0
#x2_0, y2_0
#xcm_0, ycm_0
#w_0
#O_0
#s_0 ...










n_params = len(parameter_names)
#kwargs = dict(autodiff="jax")
kwargs = dict(autodiff="jax", jit=True)
parameter_transforms = ["log"] * 5 + ["I"] * (n_params - 5)


def calc_x1(xcm,r,s,O):
    return jnp.where(r-s >= 0,
                     xcm + (r - s) * jnp.cos(O),
                     xcm)
    # if r-s < 0:
    #     return xcm
    # return xcm + (r - s) * jnp.cos(O)

def calc_y1(ycm,r,s,O):
    return jnp.where(r-s >= 0,
                     ycm + (r - s) * jnp.sin(O),
                     ycm)
    # if r-s < 0:
    #     return ycm
    # return ycm + (r - s) * jnp.sin(O)

def calc_x2(xcm,r,s,O):
    return jnp.where(r - s >= 0,
                     xcm + (r - s) * jnp.cos(O + jnp.pi),
                     xcm)
    # if r-s < 0:
    #     return xcm
    # return xcm + (r - s) * jnp.cos(O + jnp.pi)

def calc_y2(ycm,r,s,O):
    return jnp.where(r - s >= 0,ycm + (r - s) * jnp.sin(O + jnp.pi),ycm)
    # if r-s < 0:
    #     return ycm
    # return ycm + (r - s) * jnp.sin(O + jnp.pi)

#x1=xcm+(r-s)*cos(O);
#dx1 = dxcm + (r-s)'*cos(O) + (r-s)*(cos(O))'
#dx1 = dxcm + (dr-ds)cos(O) + (r-s)*(-sin(O)(dO))
#dx1 = dxcm + (-ds)cos(O) + (r-s)*(-sin(O)(dO))
def dx1(vx,vs,r,s,O,w):
    return jnp.where(r-s >= 0,
                     vx - vs * jnp.cos(O) + (r - s) * (-jnp.sin(O) * w),
                     vx - vs * jnp.cos(O))
    # if r-s < 0:
    #     return vx - vs * jnp.cos(O)
    # return vx - vs * jnp.cos(O) + (r - s) * (-jnp.sin(O) * w)

#y1=ycm+(r-s)*sin(O);
#dy1 = dycm + (r-s)'*sin(O) + (r-s)*(sin(O))'
#dy1 = dycm + (-ds)sin(O) + (r-s)*(cos(O)(dO))
def dy1(vy,vs,r,s,O,w):
    return jnp.where(r - s >= 0,
                     vy - vs * jnp.sin(O) + (r-s) * (jnp.cos(O) * w),
                     vy - vs * jnp.sin(O))
    # if r - s < 0:
    #     return vy - vs * jnp.sin(O)
    # return vy - vs * jnp.sin(O) + (r-s) * (jnp.cos(O) * w)

#x2=xcm+(r-s)*cos(O+PI);
#dx2 = dxcm + (-ds)cos(O+PI) + (r-s)*(-sin(O+PI)(dO))
def dx2(vx,vs,r,s,O,w):
    return jnp.where(r - s >= 0,
                     vx - vs * jnp.cos(O) + (r - s) * (-jnp.sin(O) * w),
                     vx - vs * jnp.cos(O))
    # if r-s < 0:
    #     return vx - vs * jnp.cos(O)
    # return vx - vs * jnp.cos(O) + (r - s) * (-jnp.sin(O) * w)

#y2=ycm+(r-s)*sin(O+PI);
#dy2 = dycm + (-ds)sin(O+PI) + (r-s)*(cos(O+PI)(dO))
def dy2(vy,vs,r,s,O,w):
    return jnp.where(r - s >= 0,
                     vy - vs * jnp.sin(O+jnp.pi) + (r-s) * (jnp.cos(O+jnp.pi) * w),
                     vy - vs * jnp.sin(O+jnp.pi))
    # if r - s < 0:
    #     return vy - vs * jnp.sin(O+jnp.pi)
    # return vy - vs * jnp.sin(O+jnp.pi) + (r-s) * (jnp.cos(O+jnp.pi) * w)

################################################################################

###################### JaxIVPStructure Required Functions ######################
# JaxIVPStructure is for modeling standard ODEs with an initial condition.
# This is the example I shared in class, modeling a 6 compartment mamillary
# network model, with a central compartment and 5 peripheral compartments.

# ic_record(), rhs_record(), and obs_record() are combined into a predictive
# model.

def ic_record(theta, record):
    """
    Sets the initial condition of the system. This may use parameters or
    data stored in record in the statistical_configuration file, so its
    inputs are theta (parameters) and record, where record comes from the
    corresponding statistical_configuration file.

    Arguments:
        theta(array of shape (n_params,)): Log values read from the
            corresponding parameter file
        record(dict): Dictionary of prediction-relevant values. For this
            pharmaceutical example, that may be known, not fit, parameters
            like patient weight, dosage amount, etc.

    Returns: jax.Array of shape (6,), the initial condition of the system
    """
    # Note I am storing log parameters, so I exponentiate when I unpack
    #k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, C_0 = jnp.exp(theta)
    r,m,k,b,g,xcm_0,ycm_0,vx_0,vy_0,s_0,vs_0,O_0,w_0 = theta
    r,m,k,b,g = jnp.exp(jnp.array([r,m,k,b,g]))

    #x
    # return jnp.array([
    #     C_0,  # C
    #     0.0,  # p1
    #     0.0,  # p2
    #     0.0,  # p3
    #     0.0,  # p4
    #     0.0,  # p5
    # ])
    return jnp.array([
        xcm_0,
        ycm_0,
        vx_0,
        vy_0,
        s_0,
        vs_0,
        O_0,
        w_0,
        calc_x1(xcm_0,r,s_0,O_0), #x1=xcm+(r-s)*cos(O);
        calc_y1(ycm_0,r,s_0,O_0), #y1=ycm+(r-s)*sin(O);
        calc_x2(xcm_0,r,s_0,O_0),  # x2=xcm+(r-s)*cos(O+PI);
        calc_y2(ycm_0,r,s_0,O_0),  # y2=ycm+(r-s)*sin(O+PI);
        dx1(xcm_0,vs_0,r,s_0,O_0,w_0), # dx1 = dxcm + (-ds)cos(O) + (r-s)*(-sin(O)(dO))
        dy1(xcm_0,vs_0,r,s_0,O_0,w_0), # dy1 = dycm + (-ds)sin(O) + (r-s)*(cos(O)(dO))
        dx2(xcm_0,vs_0,r,s_0,O_0,w_0),#dx2 = dxcm + (-ds)cos(O+PI) + (r-s)*(-sin(O+PI)(dO))
        dy2(xcm_0,vs_0,r,s_0,O_0,w_0),#dy2 = dycm + (-ds)sin(O+PI) + (r-s)*(cos(O+PI)(dO))
    ])

def dvy(m,b,vy,g):
    return -(b/m)*vy-g
    #return jnp.where(m!=0,-(b/m)*vy-g,-g)
  # if m==0:
  #   return -g
  # return -(b/m)*vy-g

def dvx(m,b,vx):
    return -(b/m)*vx
    #return jnp.where(m!=0,-(b/m)*vx,0.0)
    # if m==0:
    #     return 0
    # return -(b/m)*vx


def dw(m,b,r,s,w):
    return -(b/(m*(r-s)**2))*(r-s)*w
    # return jnp.where(m>0 and r-s > 0,
    #                  -(b/(m*(r-s)**2))*(r-s)*w,
    #                  0.0)
  # if(m==0 or r-s<=0):
  #   return 0
  # return -(b/(m*(r-s)**2))*(r-s)*w

def dvs(m,b,r,s,w,k,vs):
    # return lax.select(m > 0 and k > 0,
    #                  lax.select(r - s >= 0,
    #                            -(k / m) * s - (r - s) * (w ** 2) - (b / m) * vs,
    #                            -(k / m) * s - (b / m) * vs),
    #                  0.0)
    return -(k / m) * s - (r - s) * (w ** 2) - (b / m) * vs
    # return jnp.where(m>0 and k > 0,
    #                  jnp.where(r-s >= 0,
    #                            -(k/m)*s-(r-s)*(w**2)-(b/m)*vs,
    #                            -(k / m) * s - (b / m) * vs),
    #                  0)
  # if(m==0 or k==0):
  #   return 0
  # if r-s < 0: #can't compress more than r
  #     return -(k / m) * s - (b / m) * vs
  # return -(k/m)*s-(r-s)*(w**2)-(b/m)*vs


def rhs_record(t, x, theta, record):
    """
    Returns the derivative dx/dt at time t; the solver does the stepping.
    This is very similar to an ode() function to be used with
    scipy.integrate.solve_ivp(). It's the right hand side of the continuous
    ODE formulation.

    Arguments:
        t(float): Time t
        x(array of shape (6,)): State (x) at time t
        theta(array of shape (n_params,)): Log values read from the
            corresponding parameter file
        record(dict): Dictionary of prediction-relevant values. For this
            pharmaceutical example, that may be known, not fit, parameters
            like patient weight, dosage amount, etc.

    Returns: jax.Array of shape (6,), the derivative of x at time t
    """
    #C, P1, P2, P3, P4, P5 = x
    xcm,ycm,vx,vy,s,vs,O,w,x1,y1,x2,y2,vx1,vy1,vx2,vy2 = x

    #k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, C_0 = jnp.exp(theta)
    r, m, k, b, g, xcm_0, ycm_0, vx_0, vy_0, s_0, vs_0, O_0, w_0 = theta
    r,m,k,b,g = jnp.exp(jnp.array([r,m,k,b,g]))

    # return jnp.array([
    #     -(k1 + k3 + k5 + k7 + k9) * C + k2 * P1 + k4 * P2 + k6 * P3 + k8 * P4 + k10 * P5,
    #     -k2 * P1 + k1 * C,
    #     -k4 * P2 + k3 * C,
    #     -k6 * P3 + k5 * C,
    #     -k8 * P4 + k7 * C,
    #     -k10 * P5 + k9 * C
    # ])

    #x'
    return jnp.array([
        vx,
        vy,
        dvx(m,b,vx),
        dvy(m,b,vy,g),
        vs,
        dvs(m,b,r,s,w,k,vs),
        w,
        dw(m,b,r,s,w),
        vx1,
        vy1,
        vx2,
        vy2,
        dx1(vx,vs,r,s,O,w),
        dy1(vx,vs,r,s,O,w),
        dx2(vx,vs,r,s,O,w),
        dy2(vx,vs,r,s,O,w),
    ])


def obs_record(t, x, theta, record):
    """
    Observation function--returns some function of the state x, the observable
    output of the system. This is called on the timepoints listed in record to
    give the prediction.

    Arguments:
        t(float): Time t
        x(array of shape (6,)): State (x) at time t
        theta(array of shape (n_params,)): Log values read from the
            corresponding parameter file
        record(dict): Dictionary of prediction-relevant values. For this
            pharmaceutical example, that may be known, not fit, parameters
            like patient weight, dosage amount, etc.

    Returns: jax.Array of shape (6,), the system observation at time t
    """
    #C, P1, P2, P3, P4, P5 = x
    xcm, ycm, vx, vy, s, vs, O, w, x1, y1, x2, y2, vx1, vy1, vx2, vy2 = x
    #k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, C_0 = jnp.exp(theta)
    r, m, k, b, g, xcm_0, ycm_0, vx_0, vy_0, s_0, vs_0, O_0, w_0 = theta
    r,m,k,b,g = jnp.exp(jnp.array([r,m,k,b,g]))

    return jnp.array([
        xcm, ycm, vx, vy, s, vs, O, w, x1, y1, x2, y2, vx1, vy1, vx2, vy2
    ])


################################################################################

################################# Relevon hook #################################
# predict_record is the only prediction callable the backend for relevon
# calls. It is an object assembled from ic_record(), rhs_record(), obs_record().
# Make sure jit=True

# There are two options for setting the solver.
# 1. Set it directly from available solvers: scipy, scipy-auto,
# scipy-stiff, scikits. scikits is a great default.
predict_record = JaxIVPStructure(
    ic_record, rhs_record, obs_record,
    solver="scikits", jit=True
)

# 2. Create a custom solver with make_ivp_solver(), which allows for more
# methods. scipy: RK23, DOP853, BDF; scikits: cvodes, dopri5, dop853
# A custom solver also allows for different atol / rtol settings.

solver = make_ivp_solver("scipy", method="BDF", rtol=1e-8, atol=1e-10)

predict_record = JaxIVPStructure(
    ic_record, rhs_record, obs_record,
    solver=solver, jit=True
)

################################################################################