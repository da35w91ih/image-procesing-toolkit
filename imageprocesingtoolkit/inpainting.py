import cv2
import numpy as np



class InpaintingByLaplaceEquation():
    def __init__(self):
        super(InpaintingByLaplaceEquation, self).__init__()

    def apply(self, image:np.array) -> np.array:
        pass


class HarmonicInpainting():
    def __init__(self):
        super(InpaintingByLaplaceEquation, self).__init__()

    def apply(self, image:np.array) -> np.array:
        pass


class BertalmioInpainting():
    def __init__(self):
        super(InpaintingByLaplaceEquation, self).__init__()

    def apply(self, image:np.array) -> np.array:
        pass


class InpaintingByNavierStokes():
    def __init__(self):
        super(InpaintingByLaplaceEquation, self).__init__()

    def apply(self, image:np.array) -> np.array:
        pass


class PatchMatch():
    def __init__(self):
        super(InpaintingByLaplaceEquation, self).__init__()

    def apply(self, image:np.array) -> np.array:
        pass


class Criminisi():
    def __init__(self):
        super(InpaintingByLaplaceEquation, self).__init__()

    def apply(self, image:np.array) -> np.array:
        pass


class NonLocalMeansBasedInpainting:
    def __init__(self):
        super(InpaintingByLaplaceEquation, self).__init__()

    def apply(self, image:np.array) -> np.array:
        pass


GLaplacianx = np.array([[0,-1,0],
               [-1,4,-1],
               [0,-1,0]])


GLaplaciany = np.array([[-1,-1,-1],
               [-1,8,-1],
               [-1,-1,-1]])


import cv2
from copy import copy, deepcopy
from thresholding import Thresholding

image = cv2.imread("../data/lena_impainting.jpg")    
image = image[:,:,0]
image_orig = deepcopy(image)
width, height = image.shape
kernel_size=3

imageX=np.zeros((width,height))
imageY=np.zeros((width,height))


#compute binary matrix
binary=deepcopy(image)
for i in range(width):
    for j in range(height):
        if binary[i,j] == 0:
            binary[i,j] = 0
        else:
            binary[i,j] = 1



newimage=deepcopy(image)
for i in range(width-2):
    for j in range(height-2):        
        imageX[i,j] = np.sum(np.sum(newimage[i:(i+kernel_size), j:(j+kernel_size)]*GLaplacianx))
        imageY[i,j] = np.sum(np.sum(newimage[i:(i+kernel_size), j:(j+kernel_size)]*GLaplaciany))
imageX = np.diff(np.diff(imageX))
imageY = np.diff(np.diff(imageY))
        
G = imageX + imageY
G = Thresholding().apply(G, 90)


