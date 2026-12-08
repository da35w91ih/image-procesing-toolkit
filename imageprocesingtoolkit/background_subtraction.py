import numpy as np


class FrameDifferencing():
    def __init__(self):
        super(FrameDifferencing, self).__init__()

    def apply(self, array:np.array) -> np.array:
        diff=[]
        for i in range(len(array)-1):
            x = array[i+1]-array[i]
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
        diff=np.array(diff)#/255
        return np.clip(diff, 0, 1)


class GaussianMixtureModel():
    def __init__(self):
        super(GaussianMixtureModel, self).__init__()    

    def apply(self, array:np.array, alpha:float=0.2) -> np.array:
        samples=len(array)
        print(array[0].shape)
        array=[array[i][:,:,0] for i in range(samples)] 
        frames=[array[i].ravel() for i in range(samples)]


        from sklearn.mixture import GaussianMixture
        gm = GaussianMixture(n_components=3, random_state=0).fit(frames)
        covar = np.array(gm.covariances_).diagonal()
        weights=gm.weights_
        R_k = weights/covar
        print("R_k")
        print(R_k)
        return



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


def main():
    import gif2numpy
    import cv2

    np_frames, extensions, image_specifications = gif2numpy.convert("../data/dragonfly.gif")
    #cv2.imshow("test", np_frames[0])
    #cv2.waitKey()




    diff=FrameDifferencing()
    diff=RunningAverageBackgroundModel()
    #diff=GaussianMixtureModel()
    diffImages=diff.apply(np_frames)
    #diffImages2=diff2.apply(np_frames)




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

    #repeat video

    size = 720*16//9, 720
    duration = 1
    fps = 14
    out = cv2.VideoWriter('../videos/dfly_runningAvrg.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (480, 480), False)
    for i in range((fps * duration)-2):
        data = diffImages[i,:,:,0] #np.random.randint(0, 256, size, dtype='uint8')
    out.write(data)
    out.release()


main()