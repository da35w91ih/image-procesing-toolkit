#How It Works
#The image is probed with a small shape called a structuring element (a kernel, usually a square or circle). The kernel slides across the image like a convolution, but instead of a weighted sum, a non-linear rule is applied:
#Binary images: a pixel stays 1 only if all pixels under the kernel are 1; otherwise it is set to 0. In set terms, erosion is the set of all points where the structuring element completely fits inside the object.�
#Grayscale images: erosion is simply a local minimum filter — each output pixel is the minimum value in the neighborhood defined by the kernel


from PIL import Image
import typing

# matplotlib.pyplot as plt 

img = np.array(Image("lenna.jpg")) 
# in grayscale umwandeln


struct = np.array([
  [1,1,1], 
  [1,1,1], 
  [1,1,1]
])

def erosion(
  image: np.array, 
  struct: np.array):
    width, height, channel = image.shape() 
    w, h, c = struct.shape()
    
    new_image = []
    for i in range(width):
      for j in range(height):
        values = []
        for ii in range(w):
          for jj in range(h):
            x = image[i+ii, j+jj]*struct[ii, jj]
            values.append(x)
            
            if sum(values)/(w*h) ==1:
              new_image[i][j] = 1
            else:
              new_image[i][j] = 0
    return new_image