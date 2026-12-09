"""model_3_10 -> model_3_9: a reduction, 12 parameters to 11.

Written from model_3_10 v1 and model_3_9 v1 in the relevon editor.

TODO: this returns ALL of model_3_10's parameters, each under its own name, so it does
not yet reduce and validation will say so. Edit the list into the values model_3_9 takes.

Nothing here guesses which parameter the limit removes. A target's coordinates are
combinations as often as a subset, so there is no slot-for-slot correspondence to
assume, and a list that ran by assuming one would be wrong quietly.
"""
import jax.numpy as jnp

from relevon import parameter_reduction


@parameter_reduction(
    source_model='model_3_10',
    target_model='model_3_9',
)
def parameter_map(params):
    """Parameters(model_3_10) -> values for model_3_9.

    Return the target's parameter VALUES. The target model ID comes from the
    declaration above and is deliberately not repeated here.

    model_3_9 declares 11:
        r, km, bm, g, xcm_0, ycm_0, vx_0, s_0, vs_0, O_0, w_0
    """
    (r, km, bm, g, xcm_0, ycm_0, vx_0, vy_0, s_0, vs_0, O_0, w_0) = params.values
    return jnp.array([
        r,       # r
        km,      # km
        bm,      # bm
        g,       # g
        xcm_0,   # xcm_0
        vx_0,    # vx_0
        vy_0,    # vy_0
        s_0,     # s_0
        vs_0,    # vs_0
        O_0,     # O_0
        w_0,     # w_0
    ])
