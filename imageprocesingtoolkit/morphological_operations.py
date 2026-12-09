import numpy as np
from PIL import Image
import typing
from copy import deepcopy

from thresholding import Thresholding

class Erosion:
  """
    Apply morphological erosion to an image using a structuring element.

    Erosion is a morphological image processing operation that
    shrinks foreground regions by removing pixels from their
    boundaries. It is commonly used to remove small foreground
    details, separate connected objects, and refine binary masks.

    The operation replaces each pixel with the minimum intensity
    value within its local neighborhood, as defined by the
    structuring element.

    The transformation is defined as:

        I_out(x, y) = min{ I_in(x+i, y+j) | (i, j) ∈ K }

    where I_in represents the original image, I_out represents
    the eroded image, and K represents the structuring element.

    Args:
        image (numpy.ndarray): Input binary, grayscale, or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

        kernel_size (int): Width and height of the square
            structuring element.
            - kernel_size = 1: Leaves the image unchanged.
            - Larger values: Produce stronger erosion.
            - Must be a positive integer.

    Returns:
        numpy.ndarray: Eroded image with the same dimensions
            and number of channels as the input image.

    Notes:
        - Erosion is a nonlinear morphological operation.
        - For binary images, foreground regions are reduced
          while background regions expand.
        - For grayscale images, each pixel is replaced by the
          minimum intensity value in its neighborhood.
        - The structuring element determines the shape and
          size of the neighborhood used for erosion.
        - This implementation uses a square structuring element.
        - Thin connections between objects may disappear
          after erosion.
        - Small foreground objects may be completely removed
          if the kernel is sufficiently large.
        - Repeated erosion progressively shrinks foreground regions.
        - For binary images, foreground pixels are conventionally
          represented by 255 and background pixels by 0.
        - Erosion is often combined with dilation to perform
          morphological opening and other image processing tasks.

    See Also:
        Thresholding, Segmentation. 
  """
  def __init__(self):
    super(Erosion, self).__init__()
  
  def apply(self, image:np.array, kernel_size:int=5) -> np.array:
    struct = np.ones((kernel_size, kernel_size))

    cp_image = deepcopy(image)

    th = Thresholding()
    image_th = th.apply(cp_image, 114)
    width, height = image_th.shape

    image=image/256
    new_image=deepcopy(image)
    for i in range(width-4):
      for j in range(height-4):
        var = image_th[i:(i+kernel_size),j:(j+kernel_size)]+struct
    #    var = np.append(var, [2])
    #    var = np.min(var)
        var = np.append(var, [0])
        var = np.max(var)


        #print(var)
        new_image[i,j] = var 
    return new_image


class Dilation:
  """
  Apply morphological dilation to an image using a structuring element.

    Dilation is a morphological image processing operation that
    expands foreground regions by adding pixels to their boundaries.
    It is commonly used to fill small gaps, connect nearby objects,
    enlarge foreground regions, and strengthen object structures.

    The operation replaces each pixel with the maximum intensity
    value within its local neighborhood, as defined by the
    structuring element.

    The transformation is defined as:

        I_out(x, y) = max{ I_in(x+i, y+j) | (i, j) ∈ K }

    where I_in represents the original image, I_out represents
    the dilated image, and K represents the structuring element.

    Args:
        image (numpy.ndarray): Input binary, grayscale, or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

        kernel_size (int): Width and height of the square
            structuring element.
            - kernel_size = 1: Leaves the image unchanged.
            - Larger values: Produce stronger dilation.
            - Must be a positive integer.

    Returns:
        numpy.ndarray: Dilated image with the same dimensions
            and number of channels as the input image.

    Notes:
        - Dilation is a nonlinear morphological operation.
        - For binary images, foreground regions expand while
          background regions shrink.
        - For grayscale images, each pixel is replaced by the
          maximum intensity value in its neighborhood.
        - The structuring element determines the shape and
          size of the neighborhood used for dilation.
        - This implementation uses a square structuring element.
        - Small gaps and holes in foreground regions may be filled.
        - Nearby objects may become connected if the kernel
          is sufficiently large.
        - Repeated dilation progressively expands foreground regions.
        - For binary images, foreground pixels are conventionally
          represented by 255 and background pixels by 0.
        - Dilation is often combined with erosion to perform
          morphological closing and other image processing tasks.

    See Also:
        Thresholding, Segmentation.
  """
  def __init__(self):
    super().__init__()
  
  def apply(self, image:np.array, kernel_size:int=5) -> np.array:
    struct = np.ones((kernel_size, kernel_size))

    cp_image = deepcopy(image)

    th = Thresholding()
    image_th = th.apply(cp_image, 114)
    width, height = image_th.shape

    image=image/256
    new_image=deepcopy(image)
    for i in range(width-4):
      for j in range(height-4):
        var = image_th[i:(i+kernel_size),j:(j+kernel_size)]+struct
        var = np.append(var, [255])
        var = np.min(var)
        new_image[i,j] = var 
    return new_image


class Opening:
  """
    Apply morphological opening to an image using a structuring element.

    Opening is a morphological image processing operation that
    removes small foreground details and noise while preserving
    larger object structures. It is particularly useful for
    eliminating small isolated objects, breaking narrow connections,
    and smoothing object boundaries.

    The operation consists of two consecutive morphological
    operations: erosion followed by dilation, using the same
    structuring element.

    The transformation is defined as:

        I_out = (I_in ⊖ K) ⊕ K

    where I_in represents the original image, K represents
    the structuring element, ⊖ denotes erosion, and ⊕ denotes
    dilation.

    Args:
        image (numpy.ndarray): Input binary, grayscale, or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

        kernel_size (int): Width and height of the square
            structuring element.
            - kernel_size = 1: Leaves the image unchanged.
            - Larger values: Remove larger foreground details.
            - Must be a positive integer.

    Returns:
        numpy.ndarray: Morphologically opened image with the same
            dimensions and number of channels as the input image.

    Notes:
        - Opening is a nonlinear morphological operation.
        - It consists of erosion followed by dilation.
        - Both operations use the same structuring element.
        - Small foreground objects and thin structures may be
          completely removed.
        - Narrow connections between larger objects may be broken.
        - Larger foreground regions are generally preserved,
          although their boundaries may be smoothed.
        - Opening can remove small bright details from grayscale
          images while preserving larger bright structures.
        - The structuring element determines which details
          are removed based on their size and shape.
        - Increasing the kernel size produces a stronger
          morphological opening.
        - Opening is commonly used to remove foreground noise
          before segmentation and object analysis.

    See Also:
      Thresholding, Segmentation.
  """
  def __init__(self):
    super(Opening, self).__init__()
  
  def apply(self, image:np.array, kernel_size:int=5) -> np.array:
    er=Erosion()
    erImage=er.apply(image=image, kernel_size=kernel_size)

    dil=Dilation()
    erDilImage=dil.apply(image=erImage, kernel_size=kernel_size)
    return erDilImage


class Closing:
  """
    Apply morphological closing to an image using a structuring element.

    Closing is a morphological image processing operation that
    fills small holes and gaps within foreground regions while
    connecting nearby objects. It is commonly used to close
    narrow breaks, fill small dark regions, and smooth object
    boundaries.

    The operation consists of two consecutive morphological
    operations: dilation followed by erosion, using the same
    structuring element.

    The transformation is defined as:

        I_out = (I_in ⊕ K) ⊖ K

    where I_in represents the original image, K represents
    the structuring element, ⊕ denotes dilation, and ⊖ denotes
    erosion.

    Args:
        image (numpy.ndarray): Input binary, grayscale, or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

        kernel_size (int): Width and height of the square
            structuring element.
            - kernel_size = 1: Leaves the image unchanged.
            - Larger values: Fill larger gaps and holes.
            - Must be a positive integer.

    Returns:
        numpy.ndarray: Morphologically closed image with the same
            dimensions and number of channels as the input image.

    Notes:
        - Closing is a nonlinear morphological operation.
        - It consists of dilation followed by erosion.
        - Both operations use the same structuring element.
        - Small holes and gaps in foreground regions may be filled.
        - Nearby foreground objects may become connected if
          the distance between them is sufficiently small.
        - Larger foreground structures are generally preserved,
          although their boundaries may be smoothed.
        - Closing can remove small dark details from grayscale
          images while preserving larger bright structures.
        - The structuring element determines which gaps and holes
          can be filled based on their size and shape.
        - Increasing the kernel size produces a stronger
          morphological closing.
        - Closing is commonly used to refine binary masks
          after segmentation.

    See Also:
      Thresholding, Segmentation.
  """
  def __init__(self):
    super(Closing, self).__init__()
  
  def apply(self, image:np.array, kernel_size:int=5) -> np.array:
    dil=Dilation()
    dilImage=dil.apply(image=image, kernel_size=kernel_size)


    er=Erosion()
    dilErImage=er.apply(image=dilImage)
    return dilErImage


class TopHat:
  """
    Apply the morphological top-hat transformation to an image.

    Top-hat is a morphological image processing operation that
    extracts small bright details and structures from an image.
    It is commonly used to highlight bright objects, correct
    uneven illumination, and enhance small features that are
    brighter than their surrounding regions.

    The operation calculates the difference between the original
    image and its morphological opening. Since opening removes
    small bright structures, subtracting the opened image from
    the original highlights these structures.

    The transformation is defined as:

        I_out = I_in - (I_in ∘ K)

    where I_in represents the original image, K represents
    the structuring element, and ∘ denotes morphological
    opening (erosion followed by dilation).

    Args:
        image (numpy.ndarray): Input grayscale or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

        kernel_size (int): Width and height of the square
            structuring element.
            - kernel_size = 1: Produces an image with zero
              top-hat response.
            - Larger values: Extract larger bright structures.
            - Must be a positive integer.

    Returns:
        numpy.ndarray: Top-hat transformed image with the same
            dimensions and number of channels as the input image.
            The output highlights bright structures that are
            removed by morphological opening.

    Notes:
        - Top-hat is a nonlinear morphological operation.
        - It is calculated by subtracting the opened image
          from the original image.
        - Small bright details are highlighted, while larger
          background structures are largely suppressed.
        - The structuring element determines the size and shape
          of the bright structures that can be extracted.
        - The kernel should generally be larger than the features
          that need to be highlighted.
        - Increasing the kernel size allows larger bright
          structures to contribute to the output.
        - Top-hat is particularly useful for correcting uneven
          illumination and enhancing small bright features.
        - For color images, the operation is typically applied
          to individual channels or to a luminance channel.
        - The output is a difference image and may have a much
          lower intensity range than the original image.

    See Also:
        Thresholding, Segmentation.
  """
  def __init__(self):
    super(TopHat, self).__init__()
  
  def apply(self, image:np.array, kernel_size:int=5) -> np.array:
      image_cp=deepcopy(image)

      th=Thresholding()
      imageTh=th.apply(image_cp, 121)

      # white top hat
      opening=Opening()
      openingImage=opening.apply(image=imageTh, kernel_size=kernel_size)
      whiteTopHat_image=np.logical_xor(imageTh, openingImage, out=openingImage)

      # black top hat
      closing=Closing()
      closingImage=closing.apply(image=imageTh, kernel_size=kernel_size)
      blackTopHat_image=np.logical_xor(closingImage, imageTh, out=imageTh)
      return whiteTopHat_image#, blackTopHat_image


class BlackHat:
  """
    Apply the morphological black-hat transformation to an image.

    Black-hat is a morphological image processing operation that
    extracts small dark details and structures from an image.
    It is commonly used to highlight dark objects, detect small
    dark features, and correct uneven illumination.

    The operation calculates the difference between the
    morphological closing of an image and the original image.
    Since closing fills small dark regions, subtracting the
    original image from the closed image highlights these regions.

    The transformation is defined as:

        I_out = (I_in • K) - I_in

    where I_in represents the original image, K represents
    the structuring element, and • denotes morphological
    closing (dilation followed by erosion).

    Args:
        image (numpy.ndarray): Input grayscale or color image.
            Typically an 8-bit image with intensity values ranging
            from 0 to 255.

        kernel_size (int): Width and height of the square
            structuring element.
            - kernel_size = 1: Produces an image with zero
              black-hat response.
            - Larger values: Extract larger dark structures.
            - Must be a positive integer.

    Returns:
        numpy.ndarray: Black-hat transformed image with the same
            dimensions and number of channels as the input image.
            The output highlights dark structures that are filled
            by morphological closing.

    Notes:
        - Black-hat is a nonlinear morphological operation.
        - It is calculated by subtracting the original image
          from its morphological closing.
        - Small dark details are highlighted, while larger
          background structures are largely suppressed.
        - The structuring element determines the size and shape
          of the dark structures that can be extracted.
        - The kernel should generally be larger than the features
          that need to be highlighted.
        - Increasing the kernel size allows larger dark
          structures to contribute to the output.
        - Black-hat is useful for detecting dark details on
          relatively bright backgrounds.
        - It can be used to correct uneven illumination and
          enhance dark features.
        - For color images, the operation is typically applied
          to individual channels or to a luminance channel.
        - The output is a difference image and may have a much
          lower intensity range than the original image.

    See Also:
        Thresholding, Segmentation.
    """
  def __init__(self):
    super(BlackHat, self).__init__()
  
  def apply(self, image:np.array, kernel_size:int=5) -> np.array:
      image_cp=deepcopy(image)

      th=Thresholding()
      imageTh=th.apply(image_cp, 121)

      closing=Closing()
      closingImage=closing.apply(image=image, kernel_size=kernel_size)
      new_image=np.logical_xor(closingImage, image, out=image)
      return new_image


def main():
  import cv2
  from thresholding import Thresholding
  import matplotlib.pyplot as plt
  from copy import deepcopy


  image = cv2.imread("../data/lena.jpg")    
  image = image[:,:,0]
  cp_image = deepcopy(image)

  th = Thresholding()
  image_th = th.apply(cp_image, 114)
  width, height = image_th.shape


  erosion=Erosion()
  erosionImage=erosion.apply(image=cp_image, kernel_size=5)

  dilation=Dilation()
  dilationImage=dilation.apply(image=cp_image, kernel_size=5)

  opening=Opening()
  openingImage=opening.apply(image=cp_image)

  closening=Closing()
  closeningImage=closening.apply(image=cp_image, kernel_size=5)

  tophat=TopHat()
  wthImage=tophat.apply(image=cp_image, kernel_size=5)

  blackhat=BlackHat()
  blackhatImg=blackhat.apply(image=cp_image, kernel_size=5)


  f, (ax1, ax2, ax3, ax4, ax5, ax6, ax7, ax8) = plt.subplots(1, 8, sharey=True)
  ax1.imshow(image)
  ax2.imshow(image_th, cmap="gray")
  ax3.imshow(erosionImage, cmap="gray")
  ax4.imshow(dilationImage, cmap="gray")
  ax5.imshow(openingImage, cmap="gray")
  ax6.imshow(closeningImage, cmap="gray")
  #ax7.imshow(wthImage, cmap="gray")
  #ax8.imshow(blackhatImg, cmap="gray")
  ax1.title.set_text("Original Image")
  ax2.title.set_text("Threshold")
  ax3.title.set_text("Erosion")
  ax4.title.set_text("Dilation")
  ax5.title.set_text("Opening")
  ax6.title.set_text("Closing")
  #ax7.title.set_text("Top Hat")
  #ax8.title.set_text("Black Hat")
  plt.show()


main()