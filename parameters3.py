import numpy as np
from relevon import Parameters

parameters = Parameters(
    values=np.array([
        # fill in numeric values matching parameter_names in full.py
        #these are the true values for the initial data sim
        #r,m,k,b,g,xcm_0,ycm_0,vx_0,vy_0,s_0,vs_0,O_0,w_0
        np.log(20),np.log(10),np.log(90),np.log(0.47),np.log(9.8),0,0,120,60,-10,0,0,2
    ]),
    model_id="model_full3",
    metadata={
        "description": "Initial parameter guess",
        "source": "manual",
    },
)


