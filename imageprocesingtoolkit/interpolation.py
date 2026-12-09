'''
These methods estimate missing pixels using neighboring pixels. 
These methods are computationally inexpensive but cannot reliably
reconstruct genuinely missing details.
'''

import numpy as np

class NearestNeighbor():
    def __init__(self):
        super(NearestNeighbor, self).__init__()

    def apply(self, array:np.array) -> np.array:
        pass


class BilinearInterpolation():
    def __init__(self):
        super(BilinearInterpolation, self).__init__()

    def apply(self, array:np.array) -> np.array:
        pass


class BicubicInterpolation():
    def __init__(self):
        super(BicubicInterpolation, self).__init__()

    def apply(self, array:np.array) -> np.array:
        pass


class Lanczos():
    def __init__(self):
        super(Lanczos, self).__init__()

    def apply(self, array:np.array) -> np.array:
        pass