import numpy as np

G_x = np.array([
  [-1,0,1], 
  [-2, 0,2], 
  [-1, 0,1]
])

G_y = np.array([
  [-1,-2,-1], 
  [0,0,0],
  [1,2,1], 
])


def sobel_filter(array:np.array, kernel: np.array):
  width, height, channel = array.shape() 
  w, h, c = kernel.shape() 
  
  newarray = np.asarry(array)
  for i in range(width):
    for j in range(height):
      val = np.convolve(image[i+ii,j+jj), kernel) 
      newarray[i][j] = sum(val)