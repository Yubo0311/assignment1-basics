from math import cos, pi


def get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
):
    it = it
    if it<warmup_iters:
        return max_learning_rate*it/warmup_iters
    elif it > cosine_cycle_iters:
        return min_learning_rate
    return min_learning_rate+((max_learning_rate-min_learning_rate)
                              *0.5
                              *(
                                  cos((it-warmup_iters)*pi
                                    /(cosine_cycle_iters-warmup_iters)
                                    )
                                +1)
                            )