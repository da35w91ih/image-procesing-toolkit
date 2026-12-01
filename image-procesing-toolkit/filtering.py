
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

    def apply(self, image:np.array, kernel_size:int=15, amplitude: int=255, sigma: float=10):
        width,height=image.shape

        kernel = gkern(kernel_size)
        
        newimage = np.copy(image)
        for i in range(width-14):
            for j in range(height-14):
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
    import cv2
    from copy import copy, deepcopy
    image = cv2.imread("../data/lena.jpg")    
    image = image[:,:,0]
    image_orig = deepcopy(image)
    width, height = image.shape


    mean = MeanFilter()
    meanimg = mean.apply(image, kernel_size=5)

    median = MedianFilter()
    medianimg = median.apply(image, kernel_size=5)

    gauss = GaussianFilter()
    gaussimg = gauss.apply(image, kernel_size=15)

    f, (ax1,ax2, ax3, ax4) = plt.subplots(1,4, sharey=True)
    ax1.imshow(image, cmap="gray")
    ax2.imshow(meanimg, cmap="gray")
    ax3.imshow(medianimg, cmap="gray")
    ax4.imshow(gaussimg, cmap="gray")
    ax1.title.set_text("Original Image")
    ax2.title.set_text("Mean Filter")
    ax3.title.set_text("Median Filter")
    ax4.title.set_text("Gaussian Filter")
    #ax1.imshow(laplaceimg, cmap="gray")
    plt.show()


#main()

