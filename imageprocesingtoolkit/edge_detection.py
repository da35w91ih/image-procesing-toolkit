
import numpy as np
import cv2
import matplotlib.pyplot as plt
from copy import copy, deepcopy

GScharrx = np.array([[3,0,-3],
                    [10,0,-10],
                    [3,0,-3]]
                    )

GScharry = np.array([[3,10,3],
                    [0,0,0],
                    [-3,-10,-3]]
                    )


GRobertsx = np.array([[0,1],
                    [-1,0]]
                    )


GRobertsx = np.array([[1,0],
                    [0,-1]]
                    )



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

        newimage=deepcopy(image)
        for i in range(width-2):
            for j in range(height-2):
                
                imageX[i,j] = np.sum(np.sum(newimage[i:(i+kernel_size), j:(j+kernel_size)]*GSobelx))
                imageY[i,j] = np.sum(np.sum(newimage[i:(i+kernel_size), j:(j+kernel_size)]*GSobely))

        G = np.sqrt(imageX**2 + imageY**2)

        dictionary = {
            "I_x": imageX,
            "I_y": imageY
        }

        return G, dictionary


class PrewitEdgeDetection:
    def __init__(self):
        super().__init__()

    def apply(self, image:np.array , kernel_size:int=3) -> np.array:
        width, height = image.shape

        imageY=np.zeros((width,height))
        imageX=np.zeros((width,height))

        newimage=deepcopy(image)
        for i in range(width-2):
            for j in range(height-2):
                
                imageX[i,j] = np.sum(np.sum(newimage[i:(i+kernel_size), j:(j+kernel_size)]*GPrewitx))
                imageY[i,j] = np.sum(np.sum(newimage[i:(i+kernel_size), j:(j+kernel_size)]*GPrewity))

        G = np.sqrt(imageX**2 + imageY**2)

        dictionary = {
            "I_x": imageX,
            "I_y": imageY
        }
        return G, dictionary


class LaplacianEdgeDetection:
    def __init__(self):
        super().__init__()

    def apply(self, image:np.array , kernel_size:int=3) -> np.array:
        from thresholding import Thresholding
        width, height = image.shape

        imageY=np.zeros((width,height))
        imageX=np.zeros((width,height))

        newimage=deepcopy(image)
        for i in range(width-2):
            for j in range(height-2):
                
                imageX[i,j] = np.sum(np.sum(newimage[i:(i+kernel_size), j:(j+kernel_size)]*GLaplacianx))
                imageY[i,j] = np.sum(np.sum(newimage[i:(i+kernel_size), j:(j+kernel_size)]*GLaplaciany))
        imageX = np.diff(np.diff(imageX))
        imageY = np.diff(np.diff(imageY))
        
        G = imageX + imageY
        G = Thresholding().apply(G, 90)

        dictionary = {
            "I_x": imageX,
            "I_y": imageY
        }
        
        return G, dictionary


class CannyEdgeDetection:
    def __init__(self, array):
        super(CannyEdgeDetection, self).__init__()
        self.pos = [0, 0]
        self.arr = array

    def apply(self, image:np.array , kernel_size:int=7, edge_detector_operator="Sobel", threshhold:int=100) -> np.array:
        # Apply Gaussian filter to smooth the image in order to remove the noise
        from filtering import GaussianFilter
        newimage=deepcopy(image)
        
        gauss=GaussianFilter()
        newimage=gauss.apply(image=newimage, kernel_size=5)

        # Find the intensity gradients of the image
        if edge_detector_operator == "Sobel":
            sobel = SobelEdgeDetection()
            G, dicts = sobel.apply(image=newimage)
        elif edge_detector_operator == "Prewit":
            prewit = PrewitEdgeDetection()
            G, dicts = prewit.apply(image=newimage)

        # Apply gradient magnitude thresholding 
        from thresholding import Thresholding
        th = Thresholding()
        new_image = th.apply(G, threshhold)

        # Apply double threshold to determine potential edges
        from thresholding import DoubleThreshold
        dt = DoubleThreshold()
        low=67
        high=195
        newimage2=dt.apply(new_image, low, high) #TODO: image

        # Track edge by hysteresis
        def hysteresis_threshold(arr, high, low):
            import scipy
            high_im = arr*(arr >= high)
            low_im = arr*(arr >= low)

            possible_correct = low_im - high_im
            possible_correct[possible_correct < 0] = 0

            func = CannyEdgeDetection(array=arr)
            possible = 0

            for i in range(0,50):
                possible = scipy.ndimage.generic_filter(possible_correct, func.hysteresis_threshold, size=(3,3))
                func.high_im = possible + high_im

            hysteresis = possible + high_im
            return hysteresis

        edge_detector=hysteresis_threshold(newimage2, high, low) #new_image

        return edge_detector

    def update_coordinate(self):
        if (self.pos == [self.arr.shape[0],self.arr.shape[1]]):
            self.pos = [0,0]
        for axis in (1, 0):
            if self.pos[axis] < self.arr.shape[axis] - 1:
                self.pos[axis] += 1
                break
            else:
                self.pos[axis] = 0

    def hysteresis_threshold(self, possible_correct):
        if (possible_correct[4] > 0.5):
            possible_correct = possible_correct.reshape(3, 3)

            if (self.high_im[(self.pos[0]-1):(self.pos[0]+2),(self.pos[1]-1):(self.pos[1]+2)].sum() > 0.5):
                self.update_coordinate()
                return possible_correct[1, 1]
        
        self.update_coordinate()
        return 0



def main():
    kernel_size=3

    import cv2
    image = cv2.imread("../data/lena.jpg")    
    image = image[:,:,0]
    image_orig = deepcopy(image)
    width, height = image.shape

    sobel = SobelEdgeDetection()
    sobelimg, dictsobel = sobel.apply(image_orig)

    prewit = PrewitEdgeDetection()
    prewitimg, dictprewit = prewit.apply(image)

    laplace = LaplacianEdgeDetection()
    laplaceimg, _ = laplace.apply(image)

    canny = CannyEdgeDetection(array=image)
    cannyimg = canny.apply(image)
    print("test")
    print(cannyimg)
    print(cannyimg.shape)

    fig, axs = plt.subplots(nrows=3,ncols=3, sharey=True)
    axs[0,0].imshow(sobelimg, cmap="gray")
    axs[0,1].imshow(dictsobel["I_x"], cmap="gray")
    axs[0,2].imshow(dictsobel["I_y"], cmap="gray")
    axs[1,0].imshow(prewitimg, cmap="gray")
    axs[1,1].imshow(dictprewit["I_x"], cmap="gray")
    axs[1,2].imshow(dictprewit["I_y"], cmap="gray")
    axs[2,0].imshow(image, cmap="gray")
    axs[2,1].imshow(laplaceimg, cmap="gray")
    axs[2,2].imshow(cannyimg, cmap="gray")
    axs[0,0].title.set_text("Sobel")
    axs[0,1].title.set_text("Sobel I_x")
    axs[0,2].title.set_text("Sobel I_y")
    axs[1,0].title.set_text("Prewit")
    axs[1,1].title.set_text("Prewit I_x")
    axs[1,2].title.set_text("Prewit I_y")
    axs[2,0].title.set_text("Image")
    axs[2,1].title.set_text("Laplace")
    axs[2,2].title.set_text("Canny")
    fig.subplots_adjust(wspace=-1.2, hspace=.6)
    plt.show()


main()