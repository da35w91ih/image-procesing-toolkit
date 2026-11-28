
import numpy as np
import cv2
import matplotlib.pyplot as plt
from copy import copy

sobel = np.array


GSobelx = np.array([[-1,0,1],
               [-2,0,2],
               [-1,0,1]])


GSobely = np.array([[-1,-2,-1],
               [0,0,0],
               [1,2,1]])


GPrewitx = np.array([[1,0,-1],
               [1,0,-1],
               [1,0,-1]])


GPrewity = np.array([[1,1,1],
               [0,0,0],
               [-1,-1,-1]])


GLaplacianx = np.array([[0,-1,0],
               [-1,4,-1],
               [0,-1,0]])


GLaplaciany = np.array([[-1,-1,-1],
               [-1,8,-1],
               [-1,-1,-1]])


class SobelEdgeDetection:
    def __init__(self):
        super().__init__()

    def apply(self, image:np.array , kernel_size:int=3) -> np.array:
        width, height = image.shape

        imageY=np.zeros((width,height))
        imageX=np.zeros((width,height))

        for i in range(width-2):
            for j in range(height-2):
                
                imageX[i,j] = np.sum(np.sum(image[i:(i+kernel_size), j:(j+kernel_size)]*GSobelx))
                imageY[i,j] = np.sum(np.sum(image[i:(i+kernel_size), j:(j+kernel_size)]*GSobely))

        G = np.sqrt(imageX**2 + imageY**2)
        return G


class PrewitEdgeDetection:
    def __init__(self):
        super().__init__()

    def apply(self, image:np.array , kernel_size:int=3) -> np.array:
        width, height = image.shape

        imageY=np.zeros((width,height))
        imageX=np.zeros((width,height))

        for i in range(width-2):
            for j in range(height-2):
                
                imageX[i,j] = np.sum(np.sum(image[i:(i+kernel_size), j:(j+kernel_size)]*GPrewitx))
                imageY[i,j] = np.sum(np.sum(image[i:(i+kernel_size), j:(j+kernel_size)]*GPrewity))

        G = np.sqrt(imageX**2 + imageY**2)
        return G


class LaplacianEdgeDetection:
    def __init__(self):
        super().__init__()

    def apply(self, image:np.array , kernel_size:int=3) -> np.array:
        from thresholding import thresholding
        width, height = image.shape

        imageY=np.zeros((width,height))
        imageX=np.zeros((width,height))
        
        for i in range(width-2):
            for j in range(height-2):
                
                imageX[i,j] = np.sum(np.sum(image[i:(i+kernel_size), j:(j+kernel_size)]*GLaplacianx))
                imageY[i,j] = np.sum(np.sum(image[i:(i+kernel_size), j:(j+kernel_size)]*GLaplaciany))
        imageX = np.diff(np.diff(imageX))
        imageY = np.diff(np.diff(imageY))
        
        G = imageX + imageY
        G = thresholding(G, 90)
        
        return G


class CannyEdgeDetection:
    def __init__(self):
        super().__init__()

    def apply(self, image:np.array , kernel_size:int=7) -> np.array:
        pass






kernel_size=3


import cv2
image = cv2.imread("../data/lena.jpg")    
image = image[:,:,0]
width, height = image.shape

print(width)
print(height)

sobel = SobelEdgeDetection()
newimage = sobel.apply(image)


prewit = PrewitEdgeDetection()
prewit = prewit.apply(image)


laplace = LaplacianEdgeDetection()
laplaceimg = laplace.apply(image)



f, (ax1,ax2) = plt.subplots(2,1, sharey=True)
#ax1.imshow(image)
#ax2.imshow(newimage)
#ax3.imshow(prewit)
ax1.imshow(laplaceimg, cmap="gray")
plt.show()