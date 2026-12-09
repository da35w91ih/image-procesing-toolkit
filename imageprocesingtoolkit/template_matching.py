import numpy as np

def template_matching(frame:np.array, template:np.array) -> np.array:
    pass



import numpy as np
import cv2
import matplotlib.pyplot as plt 
from copy import deepcopy

# read video
cap = cv2.VideoCapture('../data/dragonfly_repeated.gif')
 
# retrieve the very first 
# frame from the video
_, frame = cap.read()
print(frame)
width, height = frame[:,:,0].shape
image=frame[:,:,0]

w=10
h=20
template=image[300:300+h, 250:250+w]

minSAD = 256
new_image=np.zeros_like(image)
for i in range(width-19):
    for j in range(height-9):
        SAD = 0.0
        for k in range(template.shape[0]):
            for l in range(template.shape[1]):
                p_SearchIMG=image[i+k,j+l]
                p_TemplateIMG=template[k,l]

                SAD += np.abs(p_SearchIMG - p_TemplateIMG)


        if minSAD > SAD:
            minSAD = SAD
            new_image[i,j]=SAD

plt.imshow(new_image, cmap="gray")
plt.show()