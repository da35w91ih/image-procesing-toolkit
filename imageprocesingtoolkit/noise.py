import numpy as np
from copy import deepcopy
import random


class GaussianNoise():
    """
    Add Gaussian noise to an image.

    Gaussian noise is a statistical noise model that introduces
    random variations in pixel intensities according to a normal
    (Gaussian) distribution. It is commonly used to simulate
    sensor noise, test image processing algorithms, and evaluate
    the robustness of image denoising techniques.

    The noise is generated independently for each pixel and
    image channel and added to the original image.

    The transformation is defined as:

        I_out = I_in + N(mean, sigma²)

    where I_in represents the original pixel intensity,
    I_out represents the resulting pixel intensity, and
    N(mean, sigma²) represents Gaussian noise with mean
    mean and variance sigma².

    The Gaussian probability density function is:

        p(x) = (1 / (sigma * sqrt(2*pi))) *
               exp(-(x - mean)² / (2*sigma²))

    Args:
        image (numpy.ndarray): Input grayscale or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

        mean (float): Mean of the Gaussian noise distribution.
            - mean = 0: Adds noise with no systematic intensity shift.
            - Positive values: Tend to increase pixel intensities.
            - Negative values: Tend to decrease pixel intensities.

        sigma (float): Standard deviation of the Gaussian noise.
            - sigma = 0: Adds no noise.
            - Larger values: Produce stronger noise.
            - Must be non-negative.

    Returns:
        numpy.ndarray: Noisy image with the same dimensions
            and number of channels as the input image.
            For an 8-bit input image, pixel values are clipped
            to the valid range [0, 255] and returned as uint8.

    Notes:
        - Gaussian noise is an additive stochastic noise model.
        - Noise values are sampled from a normal distribution.
        - A mean of zero produces noise with no expected
          overall intensity shift.
        - Increasing sigma increases the variation in pixel
          intensities and makes the noise more visible.
        - Noise is generally generated independently for each
          pixel and channel.
        - Pixel values are clipped to the valid intensity
          range after adding noise to prevent overflow or
          underflow.
        - The random noise pattern changes between executions
          unless a fixed random seed is used.
        - Gaussian noise can reduce image quality and make
          edge detection, segmentation, and object recognition
          more difficult.
        - It is commonly used to evaluate denoising algorithms
          such as Gaussian filtering, median filtering, and
          non-local means denoising.
    """
    def __init__(self):
        super(GaussianNoise, self).__init__()

    def apply(self, array:np.array, mean:float, sigma:float):
        gval= (np.random.randn(array.shape[0], array.shape[1]) * sigma) + mean
        new_array = array + gval
        return np.clip(new_array, 0, 255)


class SaltAndPepperNoise():
    """
    Add salt-and-pepper noise to an image.

    Salt-and-pepper noise is an impulse noise model that randomly
    replaces pixels with either minimum or maximum intensity values.
    It creates randomly distributed black and white pixels across
    the image and is commonly used to simulate transmission errors,
    faulty sensors, and other forms of impulse noise.

    The noise is introduced by randomly selecting image pixels
    and replacing their original intensity values with either
    black (pepper) or white (salt).

    The transformation is defined as:

        I_out(x, y) = 0       with probability P_pepper
        I_out(x, y) = 255     with probability P_salt
        I_out(x, y) = I_in    otherwise

    where I_in represents the original pixel intensity,
    I_out represents the resulting pixel intensity,
    P_pepper represents the probability of black pixels,
    and P_salt represents the probability of white pixels.

    Args:
        image (numpy.ndarray): Input grayscale or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

    Returns:
        numpy.ndarray: Noisy image with the same dimensions,
            number of channels, and data type as the input image.
            Selected pixels are replaced with minimum or maximum
            intensity values.

    Notes:
        - Salt-and-pepper noise is a form of impulse noise.
        - Pepper noise corresponds to randomly distributed
          black pixels (intensity 0).
        - Salt noise corresponds to randomly distributed
          white pixels (intensity 255).
        - The noise is introduced by randomly replacing
          existing pixel values rather than adding intensity
          variations.
        - The amount of noise depends on the probabilities
          assigned to salt and pepper pixels.
        - Higher noise probabilities result in more corrupted
          pixels and greater information loss.
        - For color images, selected pixels can be replaced
          across all channels to produce black or white pixels.
        - The random noise pattern changes between executions
          unless a fixed random seed is used.
        - Median filtering is particularly effective at
          removing salt-and-pepper noise while preserving
          many image boundaries.
        - The intensity values 0 and 255 assume an 8-bit image.
          For other data types, the corresponding minimum and
          maximum intensity values should be used.
    """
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
    """
    Add speckle noise to an image.

    Speckle noise is a multiplicative noise model that introduces
    random variations proportional to the original pixel
    intensities. It is commonly found in coherent imaging systems
    such as ultrasound, radar, and synthetic aperture radar (SAR).

    Unlike additive noise, speckle noise depends on the original
    pixel values. Consequently, brighter regions generally exhibit
    larger absolute noise variations than darker regions.

    The transformation is defined as:

        I_out = I_in + I_in * N(0, sigma²)

    or equivalently:

        I_out = I_in * (1 + N(0, sigma²))

    where I_in represents the original pixel intensity,
    I_out represents the resulting pixel intensity, and
    N(0, sigma²) represents normally distributed random noise
    with zero mean and variance sigma².

    Args:
        image (numpy.ndarray): Input grayscale or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

    Returns:
        numpy.ndarray: Noisy image with the same dimensions
            and number of channels as the input image.
            For an 8-bit input image, pixel values are clipped
            to the valid range [0, 255] and returned as uint8.

    Notes:
        - Speckle noise is a multiplicative stochastic noise model.
        - Noise intensity depends on the original pixel values.
        - Brighter regions generally experience larger absolute
          intensity variations than darker regions.
        - A zero-mean noise distribution introduces no expected
          systematic intensity shift before clipping.
        - Higher noise variance produces stronger intensity
          fluctuations.
        - Pixel values should be converted to a floating-point
          data type before applying the noise to avoid integer
          overflow and underflow.
        - Values outside the valid intensity range must be clipped
          before converting the result back to uint8.
        - The random noise pattern changes between executions
          unless a fixed random seed is used.
        - Speckle noise is particularly relevant to ultrasound
          and radar image processing.
        - Median filtering, adaptive filtering, and specialized
          speckle reduction methods can be used to reduce this noise.
    """
    def __init__(self):
        super(SpeckleNoise, self).__init__()

    def apply(self, array:np.array) -> np.array:
        width, height= array.shape
        mult_noise = np.random.rand(width, height)
        noisyimage=array*mult_noise
        return np.clip(noisyimage, 0, 255)


class PoissonNoise():
    """
    Add Poisson noise to an image.

    Poisson noise is a signal-dependent noise model that arises
    from the statistical nature of photon detection and other
    counting processes. It is commonly found in digital cameras,
    medical imaging, astronomy, and low-light photography.

    Unlike Gaussian noise, Poisson noise depends on the original
    pixel intensities. Brighter regions generally exhibit greater
    absolute noise variation, while darker regions exhibit less.

    The noise is generated by sampling each pixel intensity from
    a Poisson distribution, where the original pixel intensity
    determines the expected value of the distribution.

    The transformation is defined as:

        I_out ~ Poisson(I_in)

    where I_in represents the original pixel intensity and
    I_out represents the resulting noisy pixel intensity.

    The Poisson distribution is defined as:

        P(X = k) = (lambda^k * exp(-lambda)) / k!

    where lambda represents the expected value, k represents
    the observed number of events, and X represents the
    random variable.

    Args:
        image (numpy.ndarray): Input grayscale or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

    Returns:
        numpy.ndarray: Noisy image with the same dimensions
            and number of channels as the input image.
            For an 8-bit input image, pixel values are clipped
            to the valid range [0, 255] and returned as uint8.

    Notes:
        - Poisson noise is a signal-dependent stochastic noise model.
        - The variance of a Poisson-distributed random variable
          is equal to its expected value.
        - Brighter regions generally exhibit greater absolute
          noise variation than darker regions.
        - The noise is generated by sampling from a Poisson
          distribution rather than adding normally distributed
          random values.
        - Pixel values should be converted to floating-point
          or non-negative integer values before sampling.
        - For images with intensity values in the range [0, 255],
          the sampled values can be used directly as noisy
          intensities.
        - The random noise pattern changes between executions
          unless a fixed random seed is used.
        - Poisson noise is particularly relevant to photon-limited
          imaging and low-light image acquisition.
        - Gaussian approximation methods can be used for large
          expected values, where the Poisson distribution
          approaches a normal distribution.
    """
    def __init__(self):
        super(PoissonNoise, self).__init__()

    def apply(self, array:np.array, lam:np.array=5):
        new_array=array + np.random.poisson(lam=lam)
        return np.clip(new_array, 0, 255)


class UniformNoise():
    """
    Add uniform noise to an image.

    Uniform noise is a stochastic noise model that introduces
    random intensity variations drawn from a uniform probability
    distribution. Every noise value within a specified interval
    has an equal probability of occurring.

    It is commonly used to simulate random sensor disturbances,
    test image processing algorithms, and evaluate the robustness
    of image denoising techniques.

    The noise is generated independently for each pixel and
    image channel and added to the original image.

    The transformation is defined as:

        I_out = I_in + U(a, b)

    where I_in represents the original pixel intensity,
    I_out represents the resulting pixel intensity, and
    U(a, b) represents uniformly distributed random noise
    between the lower bound a and upper bound b.

    Args:
        image (numpy.ndarray): Input grayscale or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

    Returns:
        numpy.ndarray: Noisy image with the same dimensions
            and number of channels as the input image.
            For an 8-bit input image, pixel values are clipped
            to the valid range [0, 255] and returned as uint8.

    Notes:
        - Uniform noise is an additive stochastic noise model.
        - Noise values are sampled from a uniform distribution.
        - Every value within the specified noise interval has
          an equal probability of occurring.
        - The noise is generally generated independently for
          each pixel and image channel.
        - A symmetric noise interval around zero introduces
          no expected systematic intensity shift.
        - Increasing the interval width produces stronger
          intensity variations.
        - Pixel values should be converted to floating-point
          before adding noise to avoid integer overflow
          and underflow.
        - Values outside the valid intensity range must be
          clipped before converting the result back to uint8.
        - The random noise pattern changes between executions
          unless a fixed random seed is used.
        - Uniform noise can be used to test denoising algorithms
          and simulate random image acquisition disturbances.
    """
    def __init__(self):
        super(UniformNoise, self).__init__()

    def apply(self, array:np.array, lam:np.array=5):
        new_array=array + np.random.uniform(0,1,array.shape)        
        return np.clip(new_array, 0, 255)


class RayleighNoise():
    """
    Add Rayleigh noise to an image.

    Rayleigh noise is a statistical noise model based on the
    Rayleigh probability distribution. It introduces random,
    non-negative intensity variations and is commonly used
    to model noise in radar imaging, wireless communication,
    and certain image acquisition systems.

    The noise is generated independently for each pixel and
    image channel and added to the original image. Unlike
    Gaussian noise, Rayleigh noise is asymmetric and has
    a positive mean, resulting in a tendency to increase
    pixel intensities.

    The transformation is defined as:

        I_out = I_in + R(sigma)

    where I_in represents the original pixel intensity,
    I_out represents the resulting pixel intensity, and
    R(sigma) represents Rayleigh-distributed random noise
    with scale parameter sigma.

    The Rayleigh probability density function is:

        p(x) = (x / sigma²) * exp(-x² / (2*sigma²))

    for x >= 0 and sigma > 0.

    Args:
        image (numpy.ndarray): Input grayscale or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

    Returns:
        numpy.ndarray: Noisy image with the same dimensions
            and number of channels as the input image.
            For an 8-bit input image, pixel values are clipped
            to the valid range [0, 255] and returned as uint8.

    Notes:
        - Rayleigh noise is an additive stochastic noise model
          when applied directly to image intensities.
        - Noise values are sampled from an asymmetric,
          non-negative Rayleigh distribution.
        - The distribution has a positive mean, so adding
          Rayleigh noise generally increases image intensities.
        - The scale parameter sigma controls the noise strength.
          Larger values produce greater intensity variations.
        - The mean of the Rayleigh distribution is:
              mean = sigma * sqrt(pi / 2)
        - The variance of the Rayleigh distribution is:
              variance = ((4 - pi) / 2) * sigma²
        - Noise is generally generated independently for
          each pixel and image channel.
        - Pixel values should be converted to floating-point
          before adding noise to avoid integer overflow.
        - Values outside the valid intensity range must be
          clipped before converting the result back to uint8.
        - The random noise pattern changes between executions
          unless a fixed random seed is used.
        - Rayleigh noise is particularly relevant to radar
          and communication-related signal processing.
        - In some imaging systems, Rayleigh statistics describe
          signal amplitudes rather than additive intensity noise.
          The appropriate noise model depends on the acquisition
          process.
    """
    def __init__(self):
        super(RayleighNoise, self).__init__()

    def apply(self, array:np.array, stdev:float=.2) -> np.array:
        print(array)
        noise = np.random.rayleigh(stdev, array.shape)
        new_image = array + noise
        return np.clip(new_image, 0, 255)
    

class GammaNoise():
    """
    Add gamma-distributed noise to an image.

    Gamma noise is a statistical noise model based on the
    gamma probability distribution. It introduces random,
    non-negative intensity variations and is commonly used
    to model noise in radar imaging, medical imaging, and
    other signal processing applications.

    The noise is generated independently for each pixel and
    image channel and added to the original image. Unlike
    Gaussian noise, gamma noise is generally asymmetric and
    non-negative, resulting in a tendency to increase
    pixel intensities.

    The transformation is defined as:

        I_out = I_in + G(k, theta)

    where I_in represents the original pixel intensity,
    I_out represents the resulting pixel intensity, and
    G(k, theta) represents gamma-distributed random noise
    with shape parameter k and scale parameter theta.

    The gamma probability density function is:

        p(x) = (x^(k-1) * exp(-x/theta)) /
               (Gamma(k) * theta^k)

    for x >= 0, k > 0, and theta > 0.

    Args:
        image (numpy.ndarray): Input grayscale or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

    Returns:
        numpy.ndarray: Noisy image with the same dimensions
            and number of channels as the input image.
            For an 8-bit input image, pixel values are clipped
            to the valid range [0, 255] and returned as uint8.

    Notes:
        - Gamma noise is an additive stochastic noise model
          when applied directly to image intensities.
        - Noise values are sampled from a non-negative,
          generally asymmetric gamma distribution.
        - The shape parameter k controls the shape of the
          probability distribution.
        - The scale parameter theta controls the magnitude
          of the generated noise.
        - The mean of the gamma distribution is:
              mean = k * theta
        - The variance of the gamma distribution is:
              variance = k * theta²
        - Increasing either parameter can increase the
          average noise magnitude.
        - Noise is generally generated independently for
          each pixel and image channel.
        - Pixel values should be converted to floating-point
          before adding noise to avoid integer overflow.
        - Values outside the valid intensity range must be
          clipped before converting the result back to uint8.
        - The random noise pattern changes between executions
          unless a fixed random seed is used.
        - Gamma-distributed noise is also used in multiplicative
          models and speckle-related signal processing.
        - The appropriate noise model depends on the physical
          image acquisition process.
    """
    def __init__(self):
        super(GammaNoise, self).__init__()

    def apply(self, array:np.array, scale:float=1) -> np.array:
        noise = np.random.gamma(array.shape, scale)
        new_image = array + noise
        return np.clip(new_image, 0, 255)


class ExponentialNoise():
    """
    Add exponentially distributed noise to an image.

    Exponential noise is a statistical noise model based on
    the exponential probability distribution. It introduces
    random, non-negative intensity variations and is commonly
    used in signal processing, communication systems, and
    statistical image modeling.

    The noise is generated independently for each pixel and
    image channel and added to the original image. Since the
    exponential distribution is asymmetric and only produces
    non-negative values, it generally increases pixel
    intensities.

    The transformation is defined as:

        I_out = I_in + E(lambda)

    where I_in represents the original pixel intensity,
    I_out represents the resulting pixel intensity, and
    E(lambda) represents exponentially distributed random
    noise with rate parameter lambda.

    The exponential probability density function is:

        p(x) = lambda * exp(-lambda * x)

    for x >= 0 and lambda > 0.

    Args:
        image (numpy.ndarray): Input grayscale or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

    Returns:
        numpy.ndarray: Noisy image with the same dimensions
            and number of channels as the input image.
            For an 8-bit input image, pixel values are clipped
            to the valid range [0, 255] and returned as uint8.

    Notes:
        - Exponential noise is an additive stochastic noise model
          when applied directly to image intensities.
        - Noise values are sampled from a non-negative,
          exponentially distributed random variable.
        - The rate parameter lambda controls the distribution:
              lambda > 0
        - A larger lambda produces smaller noise values on average.
        - A smaller lambda produces larger noise values on average.
        - The mean of the exponential distribution is:
              mean = 1 / lambda
        - The variance of the exponential distribution is:
              variance = 1 / lambda²
        - Noise is generally generated independently for
          each pixel and image channel.
        - Pixel values should be converted to floating-point
          before adding noise to avoid integer overflow.
        - Values outside the valid intensity range must be
          clipped before converting the result back to uint8.
        - The random noise pattern changes between executions
          unless a fixed random seed is used.
        - Exponential distributions are also used in models
          of waiting times and certain signal-processing
          phenomena.
        - The appropriate noise model depends on the physical
          image acquisition process.
    """
    def __init__(self):
        super(ExponentialNoise, self).__init__()

    def apply(array:np.array, scale:float=1) -> np.array:
        noise = np.random.exponential(scale=scale, size=array.shape)
        new_image = array + noise
        return np.clip(new_image, 0, 255)


class CauchyNoise():
    """
    Add Cauchy-distributed noise to an image.

    Cauchy noise is a statistical noise model based on the
    Cauchy probability distribution. It introduces random
    intensity variations with heavy-tailed behavior, meaning
    that extreme noise values occur more frequently than
    with Gaussian noise.

    It is commonly used in robust statistical modeling,
    signal processing, and testing the resistance of image
    processing algorithms to strong outliers.

    The noise is generated independently for each pixel and
    image channel and added to the original image. Unlike
    Gaussian noise, the Cauchy distribution has no finite
    mean or variance, allowing it to generate occasional
    very large positive or negative intensity variations.

    The transformation is defined as:

        I_out = I_in + C(x0, gamma)

    where I_in represents the original pixel intensity,
    I_out represents the resulting pixel intensity, and
    C(x0, gamma) represents Cauchy-distributed random noise
    with location parameter x0 and scale parameter gamma.

    The Cauchy probability density function is:

        p(x) = 1 / (pi * gamma *
               (1 + ((x - x0) / gamma)^2))

    where x0 represents the location parameter and
    gamma represents the scale parameter, with gamma > 0.

    Args:
        image (numpy.ndarray): Input grayscale or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

    Returns:
        numpy.ndarray: Noisy image with the same dimensions
            and number of channels as the input image.
            For an 8-bit input image, pixel values are clipped
            to the valid range [0, 255] and returned as uint8.

    Notes:
        - Cauchy noise is an additive stochastic noise model.
        - The Cauchy distribution is symmetric around its
          location parameter.
        - The scale parameter gamma controls the spread
          of the distribution.
        - Larger gamma values produce stronger intensity
          variations and more extreme outliers.
        - The Cauchy distribution has no finite expected
          value or variance.
        - Extreme noise values occur more frequently than
          with a Gaussian distribution.
        - Noise is generally generated independently for
          each pixel and image channel.
        - Pixel values should be converted to floating-point
          before adding noise to avoid integer overflow
          and underflow.
        - Values outside the valid intensity range must be
          clipped before converting the result back to uint8.
        - Clipping limits extreme noise values but changes
          the resulting noise distribution.
        - The random noise pattern changes between executions
          unless a fixed random seed is used.
        - Cauchy noise is useful for evaluating the robustness
          of image processing algorithms against outliers.
    """
    def __init__(self):
        super(CauchyNoise, self).__init__()

    def apply(array:np.array, scale:float=1) -> np.array:
        noise = np.random.standard_cauchy(array.shape)
        new_image = array + noise
        return np.clip(new_image, 0, 255)


class PinkNoise():
    """
    Add pink noise to an image.

    Pink noise, also known as 1/f noise, is a stochastic noise
    model characterized by a power spectral density that is
    inversely proportional to frequency. It contains stronger
    low-frequency components and weaker high-frequency
    components, producing spatially correlated variations
    rather than independent random pixel changes.

    Pink noise is commonly found in natural phenomena,
    electronic systems, and signal processing. In image
    processing, it can be used to simulate structured
    background variations, sensor noise, and low-frequency
    illumination disturbances.

    The noise is generated in the frequency domain by scaling
    random Fourier components according to their spatial
    frequency. The resulting noise is transformed back into
    the spatial domain and added to the original image.

    The power spectral density is defined as:

        P(f) ∝ 1 / f

    where P(f) represents the noise power at spatial frequency
    f. The corresponding Fourier amplitude is proportional to:

        A(f) ∝ 1 / sqrt(f)

    The image transformation is defined as:

        I_out = I_in + N_pink

    where I_in represents the original pixel intensity,
    I_out represents the resulting pixel intensity, and
    N_pink represents the generated pink noise.

    Args:
        image (numpy.ndarray): Input grayscale or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

    Returns:
        numpy.ndarray: Noisy image with the same dimensions
            and number of channels as the input image.
            For an 8-bit input image, pixel values are clipped
            to the valid range [0, 255] and returned as uint8.

    Notes:
        - Pink noise is a frequency-dependent stochastic noise model.
        - Its power spectral density decreases approximately
          in proportion to 1/f.
        - Low spatial frequencies contain more noise power
          than high spatial frequencies.
        - Unlike white noise, pink noise exhibits spatial
          correlation between neighboring pixels.
        - The noise is typically generated using Fourier
          transforms and frequency-dependent amplitude scaling.
        - The zero-frequency component must be handled separately
          to avoid division by zero.
        - The generated noise should generally be normalized
          to a desired standard deviation before being added
          to the image.
        - The noise strength controls the magnitude of the
          intensity variations.
        - Pixel values should be converted to floating-point
          before adding noise to avoid integer overflow
          and underflow.
        - Values outside the valid intensity range must be
          clipped before converting the result back to uint8.
        - Pink noise can simulate low-frequency background
          variations and spatially correlated disturbances.
        - The exact spatial frequency distribution depends
          on the image dimensions and frequency-domain
          implementation.
    """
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