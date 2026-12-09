import numpy as np
import cv2
import matplotlib.pyplot as plt


class HarrisFeatureExtraction():
    def __init__(self):
        super().__init__()

    def apply(self, image:np.array):
        pass



class SIFTFeatureExtraction():
    def __init__(self):
        super().__init__()

    def apply(self, image:np.array):
        pass



class ORBFeatureExtraction():
    def __init__(self):
        super().__init__()

    def apply(self, image:np.array):
        pass


class HOGFeatureExtraction():
    def __init__(self):
        super().__init__()

    def apply(self, image:np.array):
        pass


import cv2
image = cv2.imread("../data/lena.jpg")    
image = image[:,:,0]
#adap = AdaptiveGaussianThresholding()
#newimage1 = adap.apply(array=image, kernel_size=5)
#print(newimage1)

# Take gaussian 
from filtering import GaussianFilter
gf=GaussianFilter()
gaussian_image=gf.apply(image, 5)

# Spatial derivative calculation
from edge_detection import SobelEdgeDetection
sobel=SobelEdgeDetection()
sobel, feat = sobel.apply(gaussian_image)

# Structure tensor setup
m11=np.sum(feat["I_x"]*feat["I_x"])
m22=np.sum(feat["I_y"]*feat["I_y"])
m12=np.sum(feat["I_x"]*feat["I_y"])
print(m11)

M = np.array([
    [m11, m12],
    [m12, m22]
])


# Harris response calculation
lambda_min = np.linalg.det(M)/np.trace(M)


#mean=HarrisFeatureExtraction()
#newimage2=mean.apply(array=image, kernel_size=5)

#f, (ax1, ax2) = plt.subplots(1, 2, sharey=True)
#ax1.imshow(newimage1, cmap="gray")
#ax2.imshow(newimage2)
#plt.show()