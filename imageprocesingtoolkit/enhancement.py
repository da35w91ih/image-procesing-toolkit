import numpy as np
from copy import deepcopy, copy
import cv2

# histogram
def histogram(image):
    width, height = image.shape
    image=image.ravel()

    print(image.shape)
    hist=np.zeros((255,))
    for i in range(len(image)):
        val=image[i]
        #print(val)
        hist[val] = hist[val] + 1
        #print(hist)
    return hist/(width*height)


class HistogramEqualization:
    """
    Improve image contrast by redistributing pixel intensity values
    using histogram equalization.

    Histogram Equalization is an image enhancement technique that
    uses the cumulative distribution function (CDF) of an image's
    intensity histogram to create a mapping between original and
    equalized intensity values.

    The algorithm works by calculating the image histogram,
    computing its cumulative distribution, and mapping the original
    pixel intensities to a wider intensity range. This can improve
    global contrast, particularly in images where intensity values
    are concentrated within a narrow range.

    The method is commonly applied to grayscale images. For color
    images, equalization should generally be performed on a
    luminance or brightness channel to reduce unwanted color shifts.

    Args:
        image (numpy.ndarray): Input image. For OpenCV histogram
            equalization, the input must be an 8-bit, single-channel
            grayscale image (uint8).

    Returns:
        numpy.ndarray: Contrast-enhanced image with equalized
            intensity distribution.

    Notes:
        - OpenCV implementation: cv2.equalizeHist().
        - The input must be a grayscale uint8 image.
        - Histogram Equalization improves global contrast.
        - It can amplify image noise, especially in uniform or
          low-light regions.
        - It may over-enhance some regions or produce an unnatural
          appearance.
        - It does not preserve local contrast independently.
        - For color images, consider equalizing only the luminance
          channel.
        - CLAHE (Contrast Limited Adaptive Histogram Equalization)
          can be used when local contrast enhancement is required.

    See Also:
        Edge detection, Filtering. Feature Extraction
    """
    def __init__(self):
        super(HistogramEqualization, self).__init__()

    def apply(self, image:np.array , kernel_size:int=3) -> np.array:  
        width, height=image.shape      
        hist = histogram(image)

        # normalized histogram
        normHist=hist / 256

        # calculate cumulative distribution function
        cdf = np.cumsum(normHist)

        # Multiply the CDF by the maximum intensity value
        miv = cdf*np.argmax(hist)

        # Map the original pixel values to new intensity values
        L=256
        newimage=np.asarray(image)
        #for i in range(width):
        #    for j in range(height):
        #        #val=image[i,j]
        #print(hist)
        prob=[hist[i]/(width*height) for i in range(len(hist))]
        s_k = (256-1)*cdf
        

        newimage=deepcopy(image)
        for i in range(width):
            for j in range(height):
                val=image[i,j]*s_k[image[i,j]]
                newimage[i,j] = val
        return newimage


class CLAHE:
    """
    Enhance local image contrast using Contrast Limited Adaptive
    Histogram Equalization (CLAHE).

    CLAHE is an adaptive image enhancement technique that applies
    histogram equalization independently to small regions (tiles)
    of an image. Unlike standard Histogram Equalization, which
    enhances contrast globally, CLAHE improves local contrast and
    helps reveal details in regions with different brightness levels.

    The algorithm divides the image into tiles, calculates a
    histogram for each tile, and limits histogram amplification
    using a predefined clipping threshold. Excess histogram values
    are redistributed before equalization. Bilinear interpolation
    is then used to combine neighboring tile transformations and
    reduce visible boundaries between regions.

    Args:
        image (numpy.ndarray): Input image. For OpenCV's CLAHE
            implementation, the input must be an 8-bit, single-channel
            grayscale image (uint8).

        clip_limit (float, optional): Contrast limiting threshold.
            Controls the maximum histogram amplification. Higher
            values generally produce stronger contrast enhancement.
            Default is 2.0.

        tile_grid_size (tuple, optional): Number of tiles in the
            horizontal and vertical directions. Smaller tiles
            provide more localized enhancement, while larger tiles
            produce a more global effect. Default is (8, 8).

    Returns:
        numpy.ndarray: Locally contrast-enhanced image with the
            same dimensions and data type as the input image.

    Notes:
        - CLAHE improves local rather than global contrast.
        - Histogram clipping helps prevent excessive contrast
          amplification and noise enhancement.
        - Very high clipLimit values may amplify noise and produce
          unnatural image details.
        - Smaller tiles provide more localized contrast enhancement.
        - Larger tiles produce a result closer to global histogram
          equalization.

    See Also:
        Edge detection, Filtering. Feature Extraction
    """
    def __init__(self):
        super().__init__()

    def apply(self, image:np.array , tile_grid_size:tuple=(6,6), threshold:float=122) -> np.array:
        from thresholding import Thresholding
        th=Thresholding()

        # 1. Divide the image into small regions called tiles.
        width, height = image.shape
        sectionX=np.floor(width/tile_grid_size[0])
        sectionY=np.floor(width/tile_grid_size[1])

        tiles=[]
        for i in range(sectionX):
            for j in range(sectionY):
                img=image[i*(sectionX):(i+1)*sectionX, j*(sectionY):(j+1)*sectionY]
                tiles.append(img)

        # 2. Calculate the histogram for each tile.
        # 3. Apply a contrast limit (clip limit).
        # 4. Redistribute clipped histogram values across the intensity bins.
        # 5. Calculate the cumulative distribution function (CDF).
        tiles_hist=[]
        for i in range(len(tiles)):
            hist=histogram(tiles[i])

            # normalized histogram
            normHist=hist / 256
            
            thresh=th.apply(array=hist, threshold=threshold)
            thresh=np.min([hist, threshold])
            cdf = np.cumsum(normHist)
            tiles_hist.append()

        # 6. Interpolate between neighboring tiles to avoid visible boundaries.


class GammaCorrection:
    """
    Adjust image brightness and contrast using Gamma Correction.

    Gamma Correction is a nonlinear image enhancement technique
    that modifies pixel intensity values using a power-law
    transformation. It is commonly used to correct image brightness,
    improve visibility in dark regions, and compensate for
    nonlinear characteristics of cameras and display devices.

    The algorithm applies a power-law transformation to each pixel
    intensity:

        I_out = 255 * (I_in / 255) ** gamma

    where I_in is the original pixel intensity, I_out is the
    corrected intensity, and gamma controls the intensity
    transformation.

    Gamma values below 1 brighten the image and enhance darker
    regions, while values above 1 darken the image. A gamma value
    of 1 leaves the image unchanged.

    Args:
        image (numpy.ndarray): Input grayscale or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

        gamma (float): Gamma correction parameter controlling
            the nonlinear intensity transformation.
            - gamma < 1: Brightens the image.
            - gamma = 1: Leaves the image unchanged.
            - gamma > 1: Darkens the image.

    Returns:
        numpy.ndarray: Gamma-corrected image with adjusted pixel
            intensity values.

    Notes:
        - Gamma Correction is a point-wise intensity transformation.
        - The same transformation is applied independently to
          each pixel.
        - A lookup table (LUT) can improve computational efficiency
          by avoiding repeated power calculations.
        - Gamma values below 1 are useful for brightening dark
          images and revealing details in shadow regions.
        - Gamma values above 1 are useful for darkening overly
          bright images.
        - Gamma Correction does not perform local contrast
          enhancement.
        - Extreme gamma values may cause loss of image details
          through intensity saturation or compression.
        - For floating-point images, intensity normalization and
          the appropriate intensity range must be considered.

    See Also:
        Edge detection, Filtering. Feature Extraction
    """
    def __init__(self):
        super(GammaCorrection, self).__init__()

    def apply(self, image:np.array , gamma:int=2.2) -> np.array:
        table = np.array([((i / 255.0) ** gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        # apply gamma correction using the lookup table
        return cv2.LUT(image, table)


class Darkening:
    """
    Reduce image brightness by decreasing pixel intensity values.

    Darkening is an image enhancement technique that reduces the
    brightness of an image by modifying its pixel intensity values.
    It can be used to correct overexposed images, reduce excessive
    brightness, and improve the visual appearance of images with
    overly bright regions.

    The operation can be performed using intensity subtraction
    or multiplicative scaling.

    With intensity subtraction, a constant value is subtracted
    from each pixel:

        I_out = max(0, I_in - beta)

    I_out represents the resulting intensity, beta controls
    the subtraction amount, and alpha controls the brightness
    scaling.

    Args:
        image (numpy.ndarray): Input grayscale or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

        value (float or int): Darkening value.
            For subtraction-based darkening, a non-negative
            intensity value is subtracted from each pixel.

    Returns:
        numpy.ndarray: Darkened image with reduced pixel
            intensity values and the same dimensions as the input.

    Notes:
        - Darkening is a point-wise intensity transformation.
        - The same operation is applied independently to each pixel.
        - Pixel values must remain within the valid intensity range.
        - For uint8 images, values below 0 are clipped to 0.
        - Multiplicative darkening preserves zero-valued pixels
          and proportionally reduces brighter pixels.
        - Subtraction-based darkening reduces all pixel values
          by a constant amount.
        - Excessive darkening can remove details in shadow regions.
        - Darkening does not perform local contrast enhancement.

    See Also:
        Edge detection, Filtering. Feature Extraction
    """
    def __init__(self):
        super(Darkening, self).__init__()

    def apply(self, array:np.array , value:float) -> np.array:
        return array-value


class LowerContrast:
    """
    Modify image intensity values using a nonlinear power-law
    transformation.

    This method applies a power-law transformation to each pixel
    intensity by first normalizing the values to the range [0, 1],
    raising them to a specified exponent, and scaling them back
    to the original intensity range.

    The transformation is defined as:

        I_out = 255 * ((I_in / 255) ** factor)

    where I_in represents the original pixel intensity,
    I_out represents the transformed intensity, and factor
    controls the nonlinear intensity adjustment.

    A factor greater than 1 generally darkens the image by
    reducing pixel intensities, while a factor between 0 and 1
    brightens the image by increasing pixel intensities.

    Args:
        image (numpy.ndarray): Input grayscale or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

        factor (float): Exponent controlling the nonlinear
            intensity transformation.
            - factor > 1: Darkens the image.
            - factor = 1: Leaves the image unchanged.
            - 0 < factor < 1: Brightens the image.

    Returns:
        numpy.ndarray: Image with nonlinearly transformed pixel
            intensity values, preserving the original dimensions
            and typically the uint8 data type.

    Notes:
        - This operation is a power-law intensity transformation.
        - It is mathematically equivalent to Gamma Correction
          with gamma equal to factor.
        - The input intensities are normalized to [0, 1] before
          applying the exponent.
        - The transformed values are scaled back to [0, 255].
        - A factor greater than 1 reduces pixel intensities,
          particularly in brighter regions.
        - A factor between 0 and 1 increases pixel intensities,
          particularly in darker regions.
        - The transformation may change the image brightness
          and perceived contrast.
        - It does not guarantee uniform contrast reduction.
        - The factor must be greater than zero.
        - For floating-point images, the input intensity range
          must be normalized appropriately.

    See Also:
        Edge detection, Filtering, Feature Extraction
    """
    def __init__(self):
        super(LowerContrast, self).__init__()

    def apply(self, array:np.array , factor:float=0.5) -> np.array:
        return ((array/255)**factor)*255


class NonlinearLowerContrast:
    """
    Reduce image brightness and intensity range by multiplying
    pixel values by a scaling factor.

    This method adjusts image intensity values through
    multiplicative scaling. Each pixel value is multiplied
    by a constant factor, reducing the overall brightness
    and intensity range when the factor is between 0 and 1.

    The transformation is defined as:

        I_out = I_in * factor

    where I_in represents the original pixel intensity,
    I_out represents the resulting pixel intensity, and
    factor controls the amount of intensity scaling.

    Args:
        image (numpy.ndarray): Input grayscale or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

        factor (float): Intensity scaling factor.
            - 0 < factor < 1: Reduces brightness and intensity range.
            - factor = 1: Leaves the image unchanged.
            - factor > 1: Increases brightness and intensity range.

    Returns:
        numpy.ndarray: Image with scaled pixel intensity values,
            preserving the original dimensions and typically
            the uint8 data type.

    Notes:
        - This operation is a linear point-wise intensity
          transformation.
        - Every pixel is multiplied by the same scaling factor.
        - Factors between 0 and 1 reduce pixel intensities.
        - Larger reductions may cause loss of details in dark regions.
        - Values exceeding the valid intensity range must be clipped.
        - For uint8 images, floating-point conversion is recommended
          before multiplication to avoid unintended integer behavior.
        - This operation reduces the absolute intensity range but
          does not necessarily reduce normalized image contrast.

    See Also:
        Edge detection, Filtering, Feature Extraction
    """
    def __init__(self):
        super(NonlinearLowerContrast, self).__init__()

    def apply(self, array:np.array , factor:float=0.5) -> np.array:
        return array*factor
    

class Invertation:
    """
    Invert image pixel intensities to create a negative image.

    Image Inversion is an image processing technique that reverses
    the intensity values of each pixel. Bright pixels become dark,
    dark pixels become bright, and intermediate intensity values
    are mapped to their complementary values.

    For an 8-bit image, the transformation is defined as:

        I_out = 255 - I_in

    where I_in represents the original pixel intensity and
    I_out represents the inverted pixel intensity.

    The operation is applied independently to every pixel and
    every color channel, producing a negative representation
    of the original image.

    Args:
        image (numpy.ndarray): Input grayscale or color image.
            Typically an 8-bit image (uint8) with intensity values
            ranging from 0 to 255.

    Returns:
        numpy.ndarray: Image with inverted pixel intensities,
            preserving the original dimensions and data type.

    Notes:
        - This operation is a point-wise intensity transformation.
        - For 8-bit images, each pixel value is subtracted from 255.
        - Black pixels (0) become white (255).
        - White pixels (255) become black (0).
        - Intermediate intensity values are reversed accordingly.
        - For color images, inversion is applied independently
          to the blue, green, and red channels.
        - The operation preserves the image dimensions and
          typically preserves the uint8 data type.
        - For images with different bit depths, the maximum
          possible intensity value must be used instead of 255.

    See Also:
        Edge detection, Filtering, Feature Extraction.
    """
    def __init__(self):
        super(Invertation, self).__init__()

    def apply(self, array:np.array) -> np.array:
        return 255-array


class RaiseContrast:
    """
    Increase image contrast by expanding pixel intensity differences
    around a reference intensity.

    Contrast enhancement is an image processing technique that
    increases the visual difference between dark and bright regions.
    This makes image structures, edges, and details more distinguishable.

    The method applies a linear intensity transformation by shifting
    pixel values relative to a reference intensity, multiplying the
    differences by a contrast factor, and shifting the values back.

    The transformation is defined as:

        I_out = (I_in - 128) * factor + 128

    where I_in represents the original pixel intensity,
    I_out represents the resulting pixel intensity, and factor
    controls the amount of contrast adjustment.

    Args:
        image (numpy.ndarray): Input grayscale or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

        factor (float): Contrast scaling factor.
            - factor > 1: Increases contrast.
            - factor = 1: Leaves the image unchanged.
            - 0 < factor < 1: Reduces contrast.
            - factor = 0: Produces a uniform image with intensity 128.

    Returns:
        numpy.ndarray: Contrast-enhanced image with adjusted
            pixel intensity values, preserving the original
            dimensions and typically the uint8 data type.

    Notes:
        - This operation is a linear point-wise intensity
          transformation.
        - The reference intensity is 128 for an 8-bit image.
        - Pixel values below the reference intensity become darker
          when contrast is increased.
        - Pixel values above the reference intensity become brighter
          when contrast is increased.
        - Values outside the valid intensity range must be clipped
          to [0, 255].
        - High contrast factors may cause saturation and loss
          of details in very dark or bright regions.
        - The operation can be applied independently to grayscale
          or color channels.
        - The contrast factor should be positive for conventional
          contrast adjustment.

    See Also:
        Edge detection, Filtering, Feature Extraction.
    """
    def __init__(self):
        super(RaiseContrast, self).__init__()

    def apply(self, array:np.array, factor:float=2) -> np.array:
        return array*factor


class NonlinearRaiseContrast:
    """
    Enhance image intensity differences using a nonlinear
    power-law transformation.

    This method applies a nonlinear transformation to each pixel
    intensity by normalizing the values to the range [0, 1],
    raising them to a specified exponent, and scaling them back
    to the original intensity range.

    The transformation is defined as:

        I_out = 255 * ((I_in / 255) ** factor)

    where I_in represents the original pixel intensity,
    I_out represents the transformed pixel intensity, and
    factor controls the nonlinear intensity adjustment.

    A factor between 0 and 1 brightens the image, with darker
    intensity values generally receiving a stronger relative
    increase. A factor greater than 1 darkens the image and
    compresses higher intensity values toward lower values.

    Args:
        image (numpy.ndarray): Input grayscale or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

        factor (float): Exponent controlling the nonlinear
            intensity transformation.
            - 0 < factor < 1: Brightens the image.
            - factor = 1: Leaves the image unchanged.
            - factor > 1: Darkens the image.

    Returns:
        numpy.ndarray: Image with nonlinearly transformed pixel
            intensities, preserving the original dimensions and
            typically the uint8 data type.

    Notes:
        - This operation is a nonlinear point-wise intensity
          transformation.
        - The input intensities are normalized to [0, 1] before
          applying the power function.
        - The transformed values are scaled back to [0, 255].
        - Factors below 1 increase the relative intensity of
          darker pixels more strongly.
        - Factors above 1 reduce pixel intensities, particularly
          in brighter regions.
        - The transformation may change image brightness and
          perceived contrast.
        - It does not guarantee contrast enhancement for every
          image or intensity distribution.
        - The factor must be greater than zero.
        - Clipping and conversion to uint8 may be necessary to
          maintain the valid intensity range.

    See Also:
        Edge detection, Filtering, Feature Extraction.
    """
    def __init__(self):
        super(NonlinearRaiseContrast, self).__init__()

    def apply(self, array:np.array, factor:float=2) -> np.array:
        return ((array/255)**factor)*255



def main():
    import cv2
    from copy import deepcopy

    image = cv2.imread("../data/lena.jpg")    
    image = image[:,:,0]
    new_image=deepcopy(image)
    width, height = image.shape


    histeq=HistogramEqualization()
    histeq_image=histeq.apply(new_image)

    gammacorr=GammaCorrection()
    gamma_image=gammacorr.apply(new_image)

    dark=Darkening()
    dark_image=dark.apply(new_image, 21)

    lowContr=LowerContrast()
    low_contr_image=lowContr.apply(new_image)

    nonlinContr=NonlinearLowerContrast()
    nonlin_image=nonlinContr.apply(new_image)

    inv=Invertation()
    inv_image=inv.apply(new_image)

    raiseContr=RaiseContrast()
    raise_contr_img=raiseContr.apply(new_image,.2)

    nonlinContr=NonlinearLowerContrast()
    raise_contr_image=nonlinContr.apply(new_image,.4)



    #clahe=CLAHE()
    #clahe_image=clahe.apply(new_image)

    import matplotlib.pyplot as plt
    
    f, axs = plt.subplots(2,4,sharey=True)
    axs[0, 0].imshow(image, cmap="gray")
    axs[0, 1].imshow(histeq_image, cmap="gray")
    axs[0, 2].imshow(gamma_image, cmap="gray")
    axs[0, 3].imshow(dark_image, cmap="gray")
    axs[1, 0].imshow(low_contr_image, cmap="gray")
    axs[1, 1].imshow(nonlin_image, cmap="gray")
    axs[1, 2].imshow(inv_image, cmap="gray")
    axs[1, 3].imshow(raise_contr_img, cmap="gray")
    axs[0, 0].title.set_text("Image")
    axs[0, 1].title.set_text("Histogram Equalization")
    axs[0, 2].title.set_text("Gamma Correction")
    axs[0, 3].title.set_text("Darkening")
    axs[1, 0].title.set_text("Low contrast")
    axs[1, 1].title.set_text("Nonlinear low contrast")
    axs[1, 2].title.set_text("Inversion")
    axs[1, 3].title.set_text("Raise Contrast")
    plt.show()


main()