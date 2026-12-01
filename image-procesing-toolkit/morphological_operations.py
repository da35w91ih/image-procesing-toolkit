import numpy as np
from PIL import Image
import typing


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
  
  def apply(self, image:np.array, kernzel_size:int=5) -> np.array:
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
  closeningImage=closening.apply(image=cp_image, kernel_size=kernel_size)


  f, (ax1, ax2, ax3, ax4, ax5, ax6) = plt.subplots(1, 6, sharey=True)
  ax1.imshow(image)
  ax2.imshow(image_th, cmap="gray")
  ax3.imshow(erosionImage, cmap="gray")
  ax4.imshow(dilationImage, cmap="gray")
  ax5.imshow(openingImage, cmap="gray")
  ax6.imshow(closeningImage, cmap="gray")
  ax1.title.set_text("Original Image")
  ax2.title.set_text("Threshold")
  ax3.title.set_text("Erosion")
  ax4.title.set_text("Dilation")
  ax5.title.set_text("Opening")
  ax6.title.set_text("Closing")
  plt.show()


#main()