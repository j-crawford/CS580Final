# CS580Final
This is the code for my CS 580 final

model_full3.py contains the full model before any reductions
model_3_10.py contains the first reduction (I miscounted how many parameters it eliminated when I named it)
model_3_9.py contains the final reduced model 

data-final.py contains the small dataset used to test the model for correctness

model_full3_to_model_3_10.py contains the parameter reduction from the full parameter space to the first reduced parameter space
model_3_10_to_model_3_9.py contains the parameter reduction from the first reduced parameter space to the final reduced parameter space

parameters3.py contains the true parameters for the system, this is the initial guess that the solver uses to fit the data to

stat_config3.py tells Relevon how to connect the parameters to the model 

model_pred.py generates synthetic data to feed into the model for testing. It currently returns the true values, noise can be added by jittering off of the timesteps expected or by manually adding noise to the data itself.
