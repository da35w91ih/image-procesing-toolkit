import numpy as np


class FrameDifferencing():
    def __init__(self):
        super(FrameDifferencing, self).__init__()

    def apply(self, array:np.array) -> np.array:
        diff=[]
        for i in range(len(np_frames)-1):
            x = np_frames[i+1]-np_frames[i]
            diff.append(x)

        diff=np.array(diff)
        print(diff.shape)     
        return diff   


class RunningAverageBackgroundModel():
    def __init__(self):
        super(RunningAverageBackgroundModel, self).__init__()    

    def apply(self, array:np.array, alpha:float=0.2) -> np.array:
        diff=[]
        for i in range(1, len(array)):
            B_t=(alpha*array[i])+((1-alpha)*array[i-1])
            diff.append(B_t)
        diff=np.array(diff)
        return diff


class GaussianMixtureModel():
    def __init__(self):
        super(GaussianMixtureModel, self).__init__()    

    def apply(self, array:np.array, alpha:float=0.2) -> np.array:
        pass


class MOG2():
    def __init__(self):
        super(MOG2, self).__init_()

    def apply(self, array:np.array, alpha:float=0.2) -> np.array:
        pass


class KNNBackgroundSubtraction():
    def __init__(self):
        super(MOG2, self).__init_()

    def apply(self, array:np.array, alpha:float=0.2) -> np.array:
        pass


class ViBe():
    def __init__(self):
        super(MOG2, self).__init_()

    def apply(self, array:np.array, alpha:float=0.2) -> np.array:
        pass



import gif2numpy
import cv2

np_frames, extensions, image_specifications = gif2numpy.convert("../data/dfly.gif")
#cv2.imshow("test", np_frames[0])
#cv2.waitKey()



diff=FrameDifferencing()
diff=RunningAverageBackgroundModel()
diffImages=diff.apply(np_frames)


s = np.random.normal(100, 10**2, 1)


import matplotlib.pyplot as plt
matrix=diffImages #numpy.genfromtxt(path,delimiter=',') # Read the numpy matrix with images in the rows
c=matrix[0]
#c=c.reshape(415, 165) # this is the size of my pictures
im=plt.imshow(c)
for i in range(len(matrix)):
    row=matrix[i]#.reshape(415, 506) # this is the size of my pictures
    im.set_data(row)
    plt.pause(0.02)
plt.show()

