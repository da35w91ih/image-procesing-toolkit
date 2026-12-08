import numpy as np
from PIL import Image
import typing
from copy import deepcopy

from thresholding import Thresholding

class Erosion:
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
  def __init__(self):
    super(Opening, self).__init__()
  
  def apply(self, image:np.array, kernel_size:int=5) -> np.array:
    er=Erosion()
    erImage=er.apply(image=image, kernel_size=kernel_size)

    dil=Dilation()
    erDilImage=dil.apply(image=erImage, kernel_size=kernel_size)
    return erDilImage


class Closing:
  def __init__(self):
    super(Closing, self).__init__()
  
  def apply(self, image:np.array, kernel_size:int=5) -> np.array:
    dil=Dilation()
    dilImage=dil.apply(image=image, kernel_size=kernel_size)


    er=Erosion()
    dilErImage=er.apply(image=dilImage)
    return dilErImage


class TopHat:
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