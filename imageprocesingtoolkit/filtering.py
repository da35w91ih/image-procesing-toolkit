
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
        super(MeanFilter, self).__init__()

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
        super(GaussianFilter, self).__init__()

    def apply(self, image:np.array, kernel_size:int=15, amplitude: int=255, sigma: float=10.1):
        width,height=image.shape
        kernel_sub=kernel_size-1

        kernel = gkern(kernel_size, sig=sigma)
        
        newimage = np.copy(image)
        hxy=np.zeros_like(image)
        for i in range(width-kernel_sub):
            for j in range(height-kernel_sub):
                newimage[i,j] = np.sum(np.sum(image[i:(i+kernel_size),j:(j+kernel_size)] * kernel))
                #hxy[i,j] = amplitude*(1/(2*np.pi*sigma**2))*np.exp(-(i**2+j**2)/(2*sigma**2))
        return newimage
      

class MedianFilter:
    def __init__(self):
        super(MedianFilter, self).__init__()

    def apply(self, image:np.array , kernel_size:int=7) -> np.array:
        width, height = image.shape

        newimage = np.copy(image)
        for i in range(width):
            for j in range(height):
                img = np.median(np.median(image[i:(i+kernel_size),j:(j+kernel_size)]))
                newimage[i,j]=img
        return newimage


class BilateralFilter:
    def __init__(self):
        super(BilateralFilter, self).__init__()

    def apply(self, image: np.array, kernel_size:int=7, sigma_color:int=75, sigma_space:int=75)-> np.array:
        width, height = image.shape

        newimage = np.copy(image)
        for i in range(width):
            for j in range(height):
                #diffImg=
                pass


class TotalVariationDenoising:
    def __init__(self):
        super(TotalVariationDenoising, self).__init__()

    def apply(self, image: np.array, lambdas:float=0.3)-> np.array:
        from scipy.optimize import minimize
        width, height = image.shape
        EX=np.norm(image)

        newimage=copy(image)
        V=np.zeros_like(image)
        for i in range(width):
            for j in range(height):
                v=(image[i+1,j]-image[i,j])**2 + (image[i,j+1]-image[i,j])**2
                V[i,j]=np.sqrt(v)

        # standard total-variation denoising problem
        eq = lambda : EX + lambdas*V
        res=minimize(eq)
        return res



class RichardsonLucy:
    def __init__(self):
        super(RichardsonLucy, self).__init__()

    def apply(self, image: np.array, kernel_size:int=7, sigma_color:int=75, sigma_space:int=75)-> np.array:
        pass



def main():
    import cv2
    from copy import copy, deepcopy
    image = cv2.imread("../data/lena.jpg")    
    image = image[:,:,0]
    width, height = image.shape


    mean = MeanFilter()
    image_mean = deepcopy(image)
    meanimg = mean.apply(image_mean, kernel_size=31)

    median = MedianFilter()
    image_median=deepcopy(image)
    medianimg = median.apply(image_median, kernel_size=31)

    gauss = GaussianFilter()
    image_gauss=deepcopy(image)
    gaussimg = gauss.apply(image_gauss, kernel_size=15, sigma=20)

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

