# envs/metaworld_cl.py  Updated

class MetaWorldContinual:
    def __init__(self, benchmark_name="ML10", seed=1):
        if benchmark_name == "ML45":
            self.benchmark = metaworld.ML45()
        elif benchmark_name == "ML10":
            self.benchmark = metaworld.ML10()
        else:
            self.benchmark = metaworld.ML1()
        # ... rest unchanged
