import numpy as np
from copy import deepcopy
import random



class GaussianNoise():
    def __init__(self):
        super(GaussianNoise, self).__init__()

    def apply(self, array:np.array):
        new_array = array + np.random.randn(array.shape[0], array.shape[1])
        return np.clip(new_array, 0, 255)


class SaltAndPepperNoise():
    def __init__(self):
        super(SaltAndPepperNoise, self).__init__()

    def apply(self, array:np.array) -> np.array:

        # Getting the dimensions of the image
        row , col = array.shape
        
        # Randomly pick some pixels in the
        # image for coloring them white
        # Pick a random number between 300 and 10000
        number_of_pixels = random.randint(300, 10000)
        for i in range(number_of_pixels):
        
            # Pick a random y coordinate
            y_coord=random.randint(0, row - 1)
            
            # Pick a random x coordinate
            x_coord=random.randint(0, col - 1)
            
            # Color that pixel to white
            array[y_coord][x_coord] = 255
            
        # Randomly pick some pixels in
        # the image for coloring them black
        # Pick a random number between 300 and 10000
        number_of_pixels = random.randint(300 , 10000)
        for i in range(number_of_pixels):
        
            # Pick a random y coordinate
            y_coord=random.randint(0, row - 1)
            
            # Pick a random x coordinate
            x_coord=random.randint(0, col - 1)
            
            # Color that pixel to black
            array[y_coord][x_coord] = 0
            
        return array


class SpeckleNoise():
    def __init__(self):
        super(SpeckleNoise, self).__init__()

    def apply(self, array:np.array) -> np.array:
        width, height= array.shape
        mult_noise = np.random.rand(width, height)
        noisyimage=array*mult_noise
        return np.clip(noisyimage, 0, 255)


class PoissonNoise():
    def __init__(self):
        super(PoissonNoise, self).__init__()

    def apply(self, array:np.array, lam:np.array=5):
        new_array=array + np.random.poisson(lam=lam)
        return np.clip(new_array, 0, 255)


class UniformNoise():
    def __init__(self):
        super(UniformNoise, self).__init__()

    def apply(self, array:np.array, lam:np.array=5):
        new_array=array + np.random.uniform(0,1,array.shape)        
        return np.clip(new_array, 0, 255)


class RayleighNoise():
    def __init__(self):
        super(RayleighNoise, self).__init__()

    def apply(self, array:np.array, stdev:float=.2) -> np.array:
        print(array)
        noise = np.random.rayleigh(stdev, array.shape)
        new_image = array + noise
        return np.clip(new_image, 0, 255)
    

class GammaNoise():
    def __init__(self):
        super(GammaNoise, self).__init__()

    def apply(self, array:np.array, scale:float=1) -> np.array:
        noise = np.random.gamma(array.shape, scale)
        new_image = array + noise
        return np.clip(new_image, 0, 255)


class ExponentialNoise():
    def __init__(self):
        super(ExponentialNoise, self).__init__()

    def apply(array:np.array, scale:float=1) -> np.array:
        noise = np.random.exponential(scale=scale, size=array.shape)
        new_image = array + noise
        return np.clip(new_image, 0, 255)


class CauchyNoise():
    def __init__(self):
        super(CauchyNoise, self).__init__()

    def apply(array:np.array, scale:float=1) -> np.array:
        noise = np.random.standard_cauchy(array.shape)
        new_image = array + noise
        return np.clip(new_image, 0, 255)


class PinkNoise():
    def __init__(self):
        super(PinkNoise, self).__init__()

    def apply(array:np.array, scale:float=1) -> np.array:
        # generate some white noise
        whitenoise = np.random.uniform(0, 1, (256, 256))

        # fourier transform and shift low freq. to centre
        ft_arr = np.fft.fftshift(np.fft.fft2(whitenoise))

        # generate a frequency matrix
        _x, _y = np.mgrid[0:ft_arr.shape[0], 0:ft_arr.shape[1]]
        f = np.hypot(_x - ft_arr.shape[0] / 2, _y - ft_arr.shape[1] / 2)

        pink_ft_arr = ft_arr / f

        #remove singularities that show up due to having a zero-frequency component
        pink_ft_arr = np.nan_to_num(pink_ft_arr, nan=0, posinf=0, neginf=0)

        #convert the fourier space pink noise back into image space
        pinknoise = np.fft.ifft2(np.fft.ifftshift(pink_ft_arr)).real
        return array + pinknoise


class BrownianNoise():
    pass


class CorrelatedNoise():
    pass


class MonteCarloNoise():
    pass


class MoireNoise():
    pass


def main():
    import cv2
    import matplotlib.pyplot as plt

    image = cv2.imread("../data/lena.jpg")    
    image = image[:,:,0]
    width, height= image.shape


    g = GaussianNoise()
    gimage=g.apply(image)

    sap = SaltAndPepperNoise()
    sapimage=sap.apply(image)

    speckle=SpeckleNoise()
    speckle_image=speckle.apply(image)

    poisson=PoissonNoise()
    poisson_image=poisson.apply(image)

    uni=UniformNoise()
    uni_image=uni.apply(image)

    #ray=RayleighNoise()
    #print(image.shape)
    #rayleigh_image=ray.apply(image)
    print(image)
    gamma=GammaNoise()
    gamma_image=gamma.apply(image)

    #exp=ExponentialNoise()
    #exp_image=exp.apply(image)

    #cauchy=CauchyNoise()
    #cauchy_image=cauchy.apply(image)

    #pink=PinkNoise()
    #pink_image=pink.apply(image)





    fig, axs = plt.subplots(nrows=2,ncols=5, sharey=True)
    axs[0,0].imshow(gimage, cmap="gray")
    axs[0,1].imshow(sapimage, cmap="gray")
    axs[0,2].imshow(speckle_image, cmap="gray")
    axs[0,3].imshow(poisson_image, cmap="gray")
    axs[0,4].imshow(uni_image, cmap="gray")
    axs[1,0].imshow(rayleigh_image, cmap="gray")
    axs[1,1].imshow(gamma_image, cmap="gray")
    axs[1,2].imshow(exp_image, cmap="gray")
    axs[1,3].imshow(cauchy_image, cmap="gray")
    axs[1,4].imshow(pink_image, cmap="gray")
    axs[0,0].title.set_text("Gaussian noise")
    axs[0,1].title.set_text("Salt & Pepper")
    axs[0,2].title.set_text("Speckle noise")
    axs[1,0].title.set_text("Poisson noise")
    axs[1,1].title.set_text("Uniform noise")
    axs[1,2].title.set_text("Rayleigh noise")
    axs[2,0].title.set_text("Gamma noise")
    axs[2,1].title.set_text("Cauchy noise")
    axs[2,2].title.set_text("Pink noise")
    fig.subplots_adjust(wspace=-1.2, hspace=.6)
    plt.show()


    #plt.imshow(noisyimage)
    #plt.show()