import numpy as np


class OtsuSegmentation:
    def __init__(self):
        super(OtsuSegmentation, self).__init__()

    def apply(self, image:np.array) -> np.array:
        pass




#Otsu Thresholding	Automatic binary threshold
#Adaptive Thresholding	Local threshold calculation
#K-means Clustering	Group similar pixels
#Watershed	Separate touching objects
#Region Growing	Expand connected regions
#Graph Cut	Foreground/background separation

import cv2
image = cv2.imread("../data/lena.jpg")    
image = image[:,:,0]



# calculate cumulative probablility