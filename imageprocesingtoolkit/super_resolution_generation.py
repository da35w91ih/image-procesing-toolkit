'''
Reconstruction-based algorithms.
These methods use mathematical models and optimization to recover high-resolution images.
'''


import numpy as np

class IterativeBackProjection():
    def __init__(self):
        super(IterativeBackProjection, self).__init__()

    def apply(self, array:np.array) -> np.array:
        pass


class ProjectionOntoConxevSet():
    def __init__(self):
        super(ProjectionOntoConxevSet, self).__init__()

    def apply(self, array:np.array) -> np.array:
        pass


class TotalVariationRegularization():
    def __init__(self):
        super(TotalVariationRegularization, self).__init__()

    def apply(self, array:np.array) -> np.array:
        pass


class SparseReperesentation():
    def __init__(self):
        super(SparseReperesentation, self).__init__()

    def apply(self, array:np.array) -> np.array:
        pass