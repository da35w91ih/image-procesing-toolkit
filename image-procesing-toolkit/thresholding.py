from PIL import Image
import numpy as np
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



class Thresholding:
    def __init__(self):
        super().__init__()

    def apply(self, array:np.array, threshold: float) -> np.array:
        width, height = array.shape

        newarray = copy(array)
        for i in range(width):
            for j in range(height):
                if array[i][j] <= threshold:
                    newarray[i][j] = 0
                else:
                    newarray[i][j] = 255
        return newarray


class AdaptiveGaussianThresholding:
    def __init__(self):
        super().__init__()

    def apply(self, array:np.array, kernel_size:int=5) -> np.array:
        width, height = array.shape

        newimage=np.asarray(array)
        for i in range(width-4):
            for j in range(height-4):
                gaussian_kernel=gkern(kernel_size)
                Txy=np.sum(np.sum(gaussian_kernel*array[i:(i+kernel_size), j:(j+kernel_size)]))

                if array[i,j] <= Txy:
                    newimage[i,j] = 0
                else:
                    newimage[i,j] = 255
        return newimage


class AdaptiveMeanThresholding:
    def __init__(self):
        super().__init__()

    def apply(self, array:np.array, kernel_size:int=5) -> np.array:
        width, height = array.shape

        newimage=np.asarray(array)
        for i in range(width-4):
            for j in range(height-4):
                Txy=np.mean(np.mean(array[i:(i+kernel_size), j:(j+kernel_size)]))
                #Txy=np.sum(np.sum(mean_kernel*array[i:(i+kernel_size), j:(j+kernel_size)]))

                if array[i,j] <= Txy:
                    newimage[i,j] = 0
                else:
                    newimage[i,j] = 255
        return newimage






def main():
    if __name__ == "main":
        import cv2
        image = cv2.imread("../../data/lena.jpg")    
        image = image[:,:,0]
        adap = AdaptiveGaussianThresholding()
        newimage = adap.apply(image)
        print(newimage)

        f, (ax1, ax2) = plt.subplots(1, 2, sharey=True)
        ax1.imshow(image)
        ax2.imshow(newimage)
        plt.show()


        amplitude=1
        gauss_image = np.ones((5,5))
        gauss_width,gauss_height=gauss_image.shape
        centerX = np.floor(gauss_width/2)
        centerY = np.floor(gauss_height/2)
        sigma=0.09

        gaussian=np.asarray(gauss_image)
        for ii in range(gauss_width):
            for jj in range(gauss_height):
                gaussian[ii,jj]=  amplitude * np.exp(-(((gauss_image[ii, jj]-centerX)**2)/2*sigma**2 + ((gauss_image[ii,jj]-centerY)**2)/2*sigma**2 ))
        print(gaussian)
        print(list(gaussian[0]))


main()



import cv2
image = cv2.imread("../data/lena.jpg")    
image = image[:,:,0]
#adap = AdaptiveGaussianThresholding()
#newimage1 = adap.apply(array=image, kernel_size=5)
#print(newimage1)

mean=AdaptiveMeanThresholding()
newimage2=mean.apply(array=image, kernel_size=5)

f, (ax1, ax2) = plt.subplots(1, 2, sharey=True)
#ax1.imshow(newimage1, cmap="gray")
ax2.imshow(newimage2)
plt.show()