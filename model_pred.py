import jax.numpy as jnp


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
    return jnp.where(r - s >= 0, ycm + (r - s) * jnp.sin(O + jnp.pi), ycm)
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


def init(theta):
    r, m, k, b, g, xcm_0, ycm_0, vx_0, vy_0, s_0, vs_0, O_0, w_0 = theta
    return jnp.array([
        xcm_0,
        ycm_0,
        vx_0,
        vy_0,
        s_0,
        vs_0,
        O_0,
        w_0,
        calc_x1(xcm_0, r, s_0, O_0),  # x1=xcm+(r-s)*cos(O);
        calc_y1(ycm_0, r, s_0, O_0),  # y1=ycm+(r-s)*sin(O);
        calc_x2(xcm_0, r, s_0, O_0),  # x2=xcm+(r-s)*cos(O+PI);
        calc_y2(ycm_0, r, s_0, O_0),  # y2=ycm+(r-s)*sin(O+PI);
        dx1(xcm_0, vs_0, r, s_0, O_0, w_0),  # dx1 = dxcm + (-ds)cos(O) + (r-s)*(-sin(O)(dO))
        dy1(xcm_0, vs_0, r, s_0, O_0, w_0),  # dy1 = dycm + (-ds)sin(O) + (r-s)*(cos(O)(dO))
        dx2(xcm_0, vs_0, r, s_0, O_0, w_0),  # dx2 = dxcm + (-ds)cos(O+PI) + (r-s)*(-sin(O+PI)(dO))
        dy2(xcm_0, vs_0, r, s_0, O_0, w_0),  # dy2 = dycm + (-ds)sin(O+PI) + (r-s)*(cos(O+PI)(dO))
    ])

def diff(x,theta):
    xcm, ycm, vx, vy, s, vs, O, w, x1, y1, x2, y2, vx1, vy1, vx2, vy2 = x
    r, m, k, b, g, xcm_0, ycm_0, vx_0, vy_0, s_0, vs_0, O_0, w_0 = theta

    return jnp.array([
        vx,
        vy,
        dvx(m, b, vx),
        dvy(m, b, vy, g),
        vs,
        dvs(m, b, r, s, w, k, vs),
        w,
        dw(m, b, r, s, w),
        vx1,
        vy1,
        vx2,
        vy2,
        dx1(vx, vs, r, s, O, w),
        dy1(vx, vs, r, s, O, w),
        dx2(vx, vs, r, s, O, w),
        dy2(vx, vs, r, s, O, w),
    ])


def print_list(x):
    print("[",end=" ")
    for i in x:
        print(i,end=" ")
    print(']')

def run():
    values = jnp.array([
        # fill in numeric values matching parameter_names in full.py
        #these are the true values for the initial data sim
        #r,m,k,b,g,xcm_0,ycm_0,vx_0,vy_0,s_0,vs_0,O_0,w_0
        20,10,90,0.47,9.8,0.0,0.0,120.0,60.0,-10.0,0.0,0.0,2.0
    ])
    x = init(values)
    print_list(x)
    t = 0.0
    dt = 0.01
    t_end = 1.1
    while t < t_end:
        dxdt = diff(x,values)
        print(t,end=" ")
        print_list(dxdt)
        x += dxdt * dt
        t+=dt


run()