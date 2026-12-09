
import numpy as np
import cv2
import matplotlib.pyplot as plt
from copy import copy



def gkern(l=5, sig=1.):
    """
    creates gaussian kernel with side length `l` and a sigma of `sig`
    """
    ax = np.linspace(-(l - 1) / 2., (l - 1) / 2., l)
    gauss = np.exp(-0.5 * np.square(ax) / np.square(sig))
    kernel = np.outer(gauss, gauss)
    return kernel / np.sum(kernel)



class MeanFilter:
    """
    Reduce image noise and smooth pixel intensity variations
    using a mean (average) filter.

    The Mean Filter is a spatial smoothing technique that replaces
    each pixel with the arithmetic average of the pixel values
    within a surrounding neighborhood defined by the kernel size.

    The filter uses a square kernel in which all pixels have equal
    weights. This reduces local intensity variations and suppresses
    high-frequency noise, producing a smoother image.

    The filtering operation is defined as:

        I_out(x, y) = (1 / K²) *
            sum(I(x+i, y+j))

    where I represents the input image, I_out represents the
    filtered image, K is the kernel size, and the summation
    covers the neighborhood surrounding each pixel.

    Args:
        image (np.array): Input grayscale or color image to be
            filtered.

        kernel_size (int, optional): Width and height of the
            square filtering kernel. Larger values produce
            stronger smoothing but may remove fine image details.
            Must be a positive odd integer. Default is 7.

    Returns:
        np.array: Smoothed image with reduced local intensity
            variations and noise, preserving the original image
            dimensions and typically its data type.

    Notes:
        - This is a linear spatial filtering operation.
        - All pixels within the kernel have equal weights.
        - The default kernel size is 7x7.
        - Larger kernels produce stronger smoothing and blur.
        - Smaller kernels preserve more fine image details.
        - Mean Filtering is effective for reducing random noise.
        - It can blur edges and remove small image structures.
        - It is generally less effective against salt-and-pepper
          noise than median filtering.
        - Border handling determines how neighborhoods are
          processed at image boundaries.
        - For color images, filtering is typically applied
          independently to each color channel.

    See Also:
        Thresholding, Enhancement, Edge detection.
    """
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
    """
    Reduce image noise and smooth intensity variations using
    a Gaussian-weighted spatial filter.

    Gaussian Filtering is a linear spatial filtering technique
    that applies a Gaussian kernel to an image through convolution.
    The kernel assigns higher weights to pixels near its center
    and progressively lower weights to pixels farther away.

    This produces a smoothing effect that reduces high-frequency
    image information, random noise, and small intensity variations
    while generally preserving edges better than a mean filter.

    The two-dimensional Gaussian function is defined as:

        G(x, y) = amplitude * exp(
            -(x² + y²) / (2 * sigma²)
        )

    where amplitude controls the peak value of the Gaussian
    function and sigma determines the spread of the Gaussian
    distribution.

    Args:
        image (np.array): Input grayscale or color image to be
            filtered.

        kernel_size (int, optional): Width and height of the
            square Gaussian kernel. Larger values include a wider
            neighborhood and can produce stronger smoothing.
            Must be a positive odd integer. Default is 15.

        amplitude (int, optional): Amplitude of the Gaussian
            function, controlling the peak kernel weight before
            normalization. Default is 255.

        sigma (float, optional): Standard deviation of the
            Gaussian distribution. Controls the spatial spread
            of the kernel. Larger values produce a broader
            Gaussian distribution and stronger smoothing.
            Default is 10.1.

    Returns:
        np.array: Gaussian-filtered image with reduced noise
            and smoother intensity variations, preserving the
            original image dimensions and typically its data type.

    Notes:
        - Gaussian Filtering is a linear spatial filtering operation.
        - The Gaussian kernel is symmetric around its center.
        - Pixels near the kernel center receive higher weights.
        - Pixels farther from the center receive lower weights.
        - Larger sigma values generally produce stronger smoothing.
        - Larger kernel sizes include a wider neighborhood.
        - The kernel is commonly normalized so that its weights
          sum to 1, preserving the average image intensity.
        - Amplitude has no effect on the normalized kernel if
          it is a uniform multiplicative scaling factor.
        - Excessive smoothing can remove fine image details
          and blur edges.
        - For color images, filtering is typically performed
          independently on each color channel.
        - Border handling determines how pixels near image
          boundaries are processed.

    See Also:
        Thresholding, Enhancement, Edge detection. 
    """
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
    """
    Remove image noise using a median-based spatial filter.

    Median Filtering is a nonlinear spatial filtering technique
    that replaces each pixel with the median intensity value
    of the pixels within its surrounding neighborhood.

    The algorithm extracts a local neighborhood defined by the
    kernel size, sorts its pixel intensity values, and selects
    the median value as the new intensity of the central pixel.

    This method is particularly effective at removing
    salt-and-pepper noise while preserving image edges better
    than linear smoothing filters such as Mean Filtering.

    The filtering operation is defined as:

        I_out(x, y) = median(
            I(x+i, y+j)
        )

    where I represents the input image, I_out represents the
    filtered image, and the neighborhood is determined by
    the kernel size.

    Args:
        image (np.array): Input grayscale or color image to be
            filtered.

        kernel_size (int): Width and height of the square
            filtering kernel. Larger values produce stronger
            noise reduction but may remove fine image details.
            Must be a positive odd integer greater than 1.

    Returns:
        np.array: Median-filtered image with reduced noise,
            preserving the original image dimensions and
            typically its data type.

    Notes:
        - Median Filtering is a nonlinear spatial filtering operation.
        - Each pixel is replaced by the median of its neighborhood.
        - It is particularly effective against salt-and-pepper noise.
        - It generally preserves edges better than Mean Filtering.
        - Larger kernel sizes provide stronger noise reduction.
        - Excessively large kernels may remove small structures
          and fine image details.
        - The kernel size must be an odd integer.
        - It requires uint8 input for kernel sizes greater
          than 5; for kernel sizes 3 and 5, uint8, uint16,
          and float32 are supported under its documented constraints.
        - Border pixels are handled using replicated border values.

    See Also:
        Thresholding, Enhancement, Edge detection.
    """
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

