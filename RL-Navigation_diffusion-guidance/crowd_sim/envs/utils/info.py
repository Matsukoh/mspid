class Timeout(object):
    def __init__(self):
        pass

    def __str__(self):
        return 'Timeout'


class ReachGoal(object):
    def __init__(self):
        pass

    def __str__(self):
        return 'Reaching goal'


class Discomfort(object):
    def __init__(self, min_dist):
        self.min_dist = min_dist

    def __str__(self):
        return 'Discomfort'


class Collision_human(object):
    def __init__(self):
        pass

    def __str__(self):
        return 'Collision'

class Collision_wall(object):
    def __init__(self):
        pass

    def __str__(self):
        return 'Collision'

class Nothing(object):
    def __init__(self):
        pass

    def __str__(self):
        return ''
