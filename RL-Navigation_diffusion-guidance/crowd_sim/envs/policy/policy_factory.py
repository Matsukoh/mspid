from crowd_sim.envs.policy.linear import Linear
from crowd_sim.envs.policy.orca import ORCA, CentralizedORCA
from crowd_sim.envs.policy.socialforce import SocialForce, CentralizedSocialForce
from crowd_sim.envs.policy.dwa import DWA


def none_policy():
    return None


policy_factory = dict()
policy_factory["linear"] = Linear
policy_factory["orca"] = ORCA
policy_factory["dwa"] = DWA
policy_factory["socialforce"] = SocialForce
policy_factory["centralized_orca"] = CentralizedORCA
policy_factory["centralized_socialforce"] = CentralizedSocialForce
policy_factory["none"] = none_policy
