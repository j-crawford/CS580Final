"""model_full3 -> model_3_10: a reduction, 13 parameters to 12.

Written from model_full3 v3 and model_3_10 v1 in the relevon editor.

TODO: this returns ALL of model_full3's parameters, each under its own name, so it does
not yet reduce and validation will say so. Edit the list into the values model_3_10 takes.

Nothing here guesses which parameter the limit removes. A target's coordinates are
combinations as often as a subset, so there is no slot-for-slot correspondence to
assume, and a list that ran by assuming one would be wrong quietly.
"""
import jax.numpy as jnp

from relevon import parameter_reduction


@parameter_reduction(
    source_model='model_full3',
    target_model='model_3_10',
)
def parameter_map(params):
    """Parameters(model_full3) -> values for model_3_10.

    Return the target's parameter VALUES. The target model ID comes from the
    declaration above and is deliberately not repeated here.

    model_3_10 declares 12:
        r, km, bm, g, xcm_0, ycm_0, vx_0, vy_0, s_0, vs_0, O_0, w_0
    """
    (r, m, k, b, g, xcm_0, ycm_0, vx_0, vy_0, s_0, vs_0, O_0, w_0) = params.values
    return jnp.array([
        r,       # r
        k-m,       # k/m
        b-m,       # b/m
        g,       # g
        xcm_0,   # xcm_0
        ycm_0,   # ycm_0
        vx_0,    # vx_0
        vy_0,    # vy_0
        s_0,     # s_0
        vs_0,    # vs_0
        O_0,     # O_0
        w_0,     # w_0
    ])
