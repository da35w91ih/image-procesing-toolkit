
import numpy as np
import cv2
import matplotlib.pyplot as plt
from copy import copy



def gkern(l=5, sig=1.):
    """\
    creates gaussian kernel with side length `l` and a sigma of `sig`
    """
    ax = np.linspace(-(l - 1) / 2., (l - 1) / 2., l)
    gauss = np.exp(-0.5 * np.square(ax) / np.square(sig))
    kernel = np.outer(gauss, gauss)
    return kernel / np.sum(kernel)



class MeanFilter:
    def __init__(self):
        super().__init__()

    def apply(self, image:np.array , kernel_size:int=7) -> np.array:
        width, height = image.shape
        
        newimage = np.copy(image)
        for i in range(width):
            for j in range(height):
                img = np.mean(np.mean(image[i:(i+kernel_size),j:(j+kernel_size)]))
                newimage[i,j]=img
        return newimage


class GaussianFilter:
    def __init__(self):
        super().__init__()

    def apply(self, image:np.array, kernel_size:int, amplitude: int=255, sigma: float=10):
        width,height=image.shape

        kernel = gkern(kernel_size)
        
        newimage = np.copy(image)
        for i in range(width-4):
            for j in range(height-4):
                newimage[i,j] = np.sum(np.sum(image[i:(i+kernel_size),j:(j+kernel_size)] * kernel))
        return newimage
      

class MedianFilter:
    def __init__(self):
        super().__init__()

    def apply(self, image:np.array , kernel_size:int=7) -> np.array:
        width, height = image.shape

        newimage = np.copy(image)
        for i in range(width):
            for j in range(height):
                img = np.median(np.median(image[i:(i+kernel_size),j:(j+kernel_size)]))
                newimage[i,j]=img
        return newimage


class BilateralFilter:
    pass



def main():
    image = cv2.imread("../data/lena.jpg")    
    image = image[:,:,0]
    width, height = image.shape

    kernel_size=7

    mf = GaussianFilter()
    newimage = mf.apply(image=image, kernel_size=kernel_size)



    f, (ax1, ax2) = plt.subplots(1, 2, sharey=True)
    ax1.imshow(image)
    ax2.imshow(newimage)
    plt.show()


#main()