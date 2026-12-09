




import cv2
from thresholding import Thresholding
import matplotlib.pyplot as plt
from copy import deepcopy
import numpy as np

from typing import Dict, Tuple


image = cv2.imread("../data/lena.jpg")    
image = image[:,:,0]
cp_image = deepcopy(image)

th = Thresholding()
image_th = th.apply(cp_image, 114)
width, height = image_th.shape
#print(image_th)

f, (ax1, ax2) = plt.subplots(1, 2, sharey=True)
ax1.imshow(image)
ax2.imshow(image_th, cmap="gray")
plt.show()


def fourConnectivity(array:np.array, coordinate_center_pixel: Tuple) -> Dict:
    i, j = coordinate_center_pixel
    center = array[i][j]

    dict_four_connectivity = {
        "1": array[i-1][j],
        "2": array[i+1][j],
        "3": array[i][j-1],
        "4": array[i][j+1]
    }
    return dict_four_connectivity



def eightConnectivity(array:np.array, coordinate_center_pixel: Tuple) -> Dict:
    pass


values = fourConnectivity(image_th, (13,3))
print(values)

label = 0
label_array = np.zeros((width, height))
statusArray = np.zeros((width, height))
statusArray = np.array(statusArray, dtype=bool)
queue1=[]
queue2=[]
for i in range((width)-1):
    for j in range((height)-1):
        if image_th[i][j] == 0: 
            values_neighbours=fourConnectivity(image_th, (i,j))
            print(values_neighbours.get(str(i)) == 0)
            label_array[i][j] = label
            statusArray[j][j] = True

