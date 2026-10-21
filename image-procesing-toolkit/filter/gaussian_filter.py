
import numpy as np
from PIL import Image 


width =100
height = 100

zeros = np.zeros(shape=(width,height))
image = np.asarray(Image.open('lenna.jpg'))

print(image.shape)

def gaussian_filter(
     image:np.array, 
     amplitude: int=10,
     sigma: float=0.4):
 width,height,channel=image.shape;
 centerX = np.floor(width/2)
 centerY = np.floor(height/2)
         
 img =np.copy(image)
 for i in range(width):
    for j in range(height):
        for k in range(channel):
            gauss = amplitude * np.exp(-((image[i, j,k]-centerX)**2)/2*sigma**2 + ((image[i,j,k]-centerY)**2)/2*sigma**2 )
            print(image[i,j,k])
            print(gauss)
                      
       #   img[i,j,k] = image[i,j,k]+gauss
    return img
      
newimage = gaussian_filter(image)
print(newimage)

diff = newimage-image

from matplotlib import pyplot as plt
plt.figure()
plt.imshow(newimage)
#plt.show(diff)
plt.show()