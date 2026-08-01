"""Filter registry. Every filter is a pure function (episode_dict, params) -> (episode_dict,
report_dict). Config files list filters by name; run.py looks them up here. The report dict is
what produces the retention table for free -- no filter is allowed to mutate state silently
without also saying what it did.
"""
REGISTRY = {}


def register(name):
    def deco(fn):
        REGISTRY[name] = fn
        return fn
    return deco
