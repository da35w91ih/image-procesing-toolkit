import numpy as np
import gif2numpy
import numpy2gif
from numpy2gif import write_gif

from typing import List


def repeat_video(fname:str, repetitions:int=10) -> None:
    np_frames, extensions, image_specifications = gif2numpy.convert("../data/dragonfly.gif")
    num_frames=len(np_frames)

    images=[]
    for i in range(repetitions):
        for j in range(num_frames):
            frame=np_frames[j]
            images.append(frame)

    images=np.array(images)

    write_gif(images, "../data/dragonfly_repeated.gif", fps=1)
    write_gif(images[0], "one.gif")


def select_bounding_box(array:np.array) -> List[int]:
    pass


def histogram(image):
    width, height = image.shape
    image=image.ravel()

    print(image.shape)
    hist=np.zeros((256,))
    for i in range(len(image)):
        val=image[i]
        #print(val)
        hist[val] = hist[val] + 1
        #print(hist)
    return hist/(width*height)


def normalized_color(array:np.array) -> np.array:        
    histImageR=histogram(image[:,:,0])
    histImageG=histogram(image[:,:,1])
    histImageB=histogram(image[:,:,2])
    total = np.sum(image, axis=-1)

    newR=image[:,:,0]/total
    newG=image[:,:,1]/total
    newB=image[:,:,2]/total
    newImage=np.array([newR, newG, newB])
    newImage=np.transpose(newImage, (1, 2, 0))
    return newImage


import cv2
from copy import deepcopy
image = cv2.imread("../data/lena.jpg")    
new_image=deepcopy(image)
width, height, channels = image.shape

newImage=normalized_color(image)

import matplotlib.pyplot as plt
plt.imshow(newImage)
plt.show()