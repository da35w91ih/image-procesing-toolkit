from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

from copy import copy, deepcopy


def gkern(l=5, sig=1.):
    """\
    creates gaussian kernel with side length `l` and a sigma of `sig`
    """
    ax = np.linspace(-(l - 1) / 2., (l - 1) / 2., l)
    gauss = np.exp(-0.5 * np.square(ax) / np.square(sig))
    kernel = np.outer(gauss, gauss)
    return kernel / np.sum(kernel)


# histogram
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


class Thresholding:
    def __init__(self):
        super().__init__()

    def apply(self, array:np.array, threshold: float) -> np.array:
        width, height = array.shape

        newarray = deepcopy(array)
        for i in range(width):
            for j in range(height):
                if array[i][j] <= threshold:
                    newarray[i][j] = 0
                else:
                    newarray[i][j] = 255
        return newarray


class AdaptiveGaussianThresholding:
    def __init__(self):
        super().__init__()

    def apply(self, array:np.array, kernel_size:int=5) -> np.array:
        width, height = array.shape

        newimage=deepcopy(array)
        for i in range(width-4):
            for j in range(height-4):
                gaussian_kernel=gkern(kernel_size)
                Txy=np.sum(np.sum(gaussian_kernel*array[i:(i+kernel_size), j:(j+kernel_size)]))

                if array[i,j] <= Txy:
                    newimage[i,j] = 0
                else:
                    newimage[i,j] = 255
        return newimage


class AdaptiveMeanThresholding:
    def __init__(self):
        super().__init__()

    def apply(self, array:np.array, kernel_size:int=5) -> np.array:
        width, height = array.shape

        newimage=deepcopy(array)
        for i in range(width-4):
            for j in range(height-4):
                Txy=np.mean(np.mean(array[i:(i+kernel_size), j:(j+kernel_size)]))
                #Txy=np.sum(np.sum(mean_kernel*array[i:(i+kernel_size), j:(j+kernel_size)]))

                if array[i,j] <= Txy:
                    newimage[i,j] = 0
                else:
                    newimage[i,j] = 255
        return newimage


class MinimumErrorThresholding:
    """Minimum Error Thresholding
    by Kittler, J. and Illingworth, J.
    
    Link1: https://de.scribd.com/document/412119940/Minimum-Error-Thresholding
    Link2: https://stackoverflow.com/questions/2055774/adaptive-thresholding-implementation-of-the-minimum-error-thresholding-method
    Link3: https://www.haralick.org/journals/improvement_kittler.pdf
    """
    def __init__(self):
        super().__init__()

    def apply(self, array:np.array) -> np.array:
        width, height = array.shape

        J = np.ones((256,))

        # calculate histogram
        imagehist = histogram(array)

        newimage=deepcopy(array)
        for t in range(255):
            # Split the hostogram at the threshold T
            hist1 = imagehist[:t]
            hist2 = imagehist[(t+1):]

            # Compute the number of pixels in the two classes.
            P1 = np.sum(hist1)
            P2 = np.sum(hist2)

            if (P1 > 0) and (P2 > 0):
                range1 = np.arange(0,t, t+1)
                range2 = np.arange(0,t, 256-t)

                # Compute the standard deviations of the classes.
                #mean1 = np.sum(hist1 * range1) / P1
                #mean2 = np.sum(hist2  * range2) / P2
                mean1 = np.sum(hist1) / P1
                mean2 = np.sum(hist1) / P2

                sigma1 = np.sqrt(np.sum(hist1 - mean1)**2) / P1
                sigma2 = np.sqrt(np.sum(hist2 - mean2)**2) / P2


                #Only compute the criterion function if both classes contain at least two intensity values.
                if (sigma1 > 0) and (sigma2 > 0):
                    #Compute the criterion function.
                    J[t] = 1 + 2 * (P1 * np.log(sigma1) + P2 * np.log(sigma2)) - 2 * (P1 * np.log(mean1) + P2 * np.log(mean2))
                    print(J)
        #plt.plot(hist1)
        #plt.plot(J)
        #plt.show()
        #minJ = np.min(J)
        #optimalThreshold = minJ - 0.5
        #print(optimalThreshold)


        #newimage=deepcopy(newimage)
        for i in range(width):
            for j in range(height):
                val = array[i,j]
                if array[i,j] <= J[val]:
                    newimage[i,j] = 0
                else:
                    newimage[i,j] = 255
        return newimage


class BradleyRothThresholding:
    def __init__(self):
        super().__init__()

    def apply(self, array:np.array, win_size: int=3, threshold:int=32) -> np.array:
        # Convert image to numpy array
        img = deepcopy(array)
        s = win_size
        t = threshold

        # Default window size is round(cols/8)
        if s is None:
            s = np.round(img.shape[1]/8)

        # Default threshold is 15% of the total
        # area in the window
        if t is None:
            t = 15.0

        # Compute integral image
        intImage = np.cumsum(np.cumsum(img, axis=1), axis=0)

        # Define grid of points
        (rows,cols) = img.shape[:2]
        (X,Y) = np.meshgrid(np.arange(cols), np.arange(rows))

        # Make into 1D grid of coordinates for easier access
        X = X.ravel()
        Y = Y.ravel()

        # Ensure s is even so that we are able to index into the image
        # properly
        s = s + np.mod(s,2)

        # Access the four corners of each neighbourhood
        x1 = X - s/2
        x2 = X + s/2
        y1 = Y - s/2
        y2 = Y + s/2

        # Ensure no coordinates are out of bounds
        x1[x1 < 0] = 0
        x2[x2 >= cols] = cols-1
        y1[y1 < 0] = 0
        y2[y2 >= rows] = rows-1

        # Ensures coordinates are integer
        x1 = x1.astype(int)
        x2 = x2.astype(int)
        y1 = y1.astype(int)
        y2 = y2.astype(int)

        # Count how many pixels are in each neighbourhood
        count = (x2 - x1) * (y2 - y1)

        # Compute the row and column coordinates to access
        # each corner of the neighbourhood for the integral image
        f1_x = x2
        f1_y = y2
        f2_x = x2
        f2_y = y1 - 1
        f2_y[f2_y < 0] = 0
        f3_x = x1-1
        f3_x[f3_x < 0] = 0
        f3_y = y2
        f4_x = f3_x
        f4_y = f2_y

        # Compute areas of each window
        sums = intImage[f1_y, f1_x] - intImage[f2_y, f2_x] - intImage[f3_y, f3_x] + intImage[f4_y, f4_x]

        # Compute thresholded image and reshape into a 2D grid
        out = np.ones(rows*cols, dtype=np.bool)
        out[img.ravel()*count <= sums*(100.0 - t)/100.0] = False

        # Also convert back to uint8
        out = 255*np.reshape(out, (rows, cols)).astype(np.uint8)

        # Return PIL image back to user
        return out


def softmax(values):

    # Computing element wise exponential value
    exp_values = np.exp(values)

    # Computing sum of these values
    exp_values_sum = np.sum(exp_values)

    # Returing the softmax output.
    return exp_values/exp_values_sum


def cross_entropy(y_pred, y_true):

    # computing softmax values for predicted values
    y_pred = softmax(y_pred)
    loss = 0
    
    # Doing cross entropy Loss
    for i in range(len(y_pred)):

        # Here, the loss is computed using the
        # above mathematical formulation.
        loss = loss + (-1 * y_true[i]*np.log(y_pred[i]))

    return loss


class MinimumCrossEntropyThresholding:
    def __init__(self):
        super().__init__()

    def apply(self, array:np.array, win_size: int=3, threshold:int=32) -> np.array:
        width, height = array.shape
        hist=histogram(array)
        hn=hist

        CE=np.zeros((255,))


        imEntropy=np.zeros((256,))
        for i in range(255):
            imEntropy[i]=imEntropy[i]+(i*hn[i]*np.log(i))
        #print(imEntropy)


        # MCE
        for t in range(255):
            # moyenne de Low range image
            lowValue= 0;
            lowSum= 0;
            for i in range(0,t):
                lowValue=lowValue+(i*hn[i])
                lowSum=lowSum+hn[i]

            if lowSum>0:
                lowValue=lowValue/lowSum
            else:
                lowValue=1

            # moyenne de High range image
            highValue= 0
            highSum= 0
            for i in range(t+1, 255):
                highValue=highValue+(i*hn[i])
                highSum=highSum+hn[i]

            if highSum>0:
                highValue=highValue/highSum
            else:
                highValue=1


            # Entropy of low range 
            lowEntropy=0
            for i in range(0,t):
                lowEntropy=lowEntropy+(i*hn[i]*np.log(lowValue))
            
            # Entropy of high range 
            highEntropy=0
            for i in range(t+1, 255):
                highEntropy=highEntropy+(i*hn[i]*np.log(highValue))

            
            # Cross Entropy 
            CE[t]=imEntropy - lowEntropy - highEntropy; 



        # choose the best threshold
        D_min =CE[0]
        entropie=D_min
        threshold = 0
        for t in range(2,255):
            entropie[t]=CE[t]
            if entropie(t)<D_min:
                D_min=entropie(t)
                threshold=t-1

        newimage = deepcopy(array)
        for i in range(width):
            for j in range(height):
                if array[i,j] <= threshold:
                    newimage[i,j] = 0
                else:
                    newimage[i,j] = 255
        return newimage


class DoubleThreshold():
    def __init__(self):
        super().__init__()

    def apply(self, array:np.array, threshold1:int, threshold2:int) -> np.array:
        width, height = array.shape

        image=deepcopy(array)
        for i in range(width):
            for j in range(height):
                if array[i,j] < threshold1:
                    image[i,j] = 3
                elif array[i,j] < threshold2:
                    image[i,j] = 2
                elif array[i,j] > threshold1 and array[i,j] < threshold2:
                    image[i,j] = 1  
        return image


class KapsursEntropyBasedThresholding():
    def __init__(self):
        super().__init__()

    def apply(self, array:np.array, threshold:int) -> np.array:
        width, height = array.shape
        pass


class OtsuThresholding():
    def __init__(self):
        super().__init__()

    def apply(self, array:np.array, threshold1:int) -> np.array:
        width, height = array.shape
        pass




def main():
    #if __name__ == "main":
    import cv2
    image = cv2.imread("../data/lena.jpg")    
    image = image[:,:,0]
    origImage=deepcopy(image)
    #adap = AdaptiveGaussianThresholding()
    #newimage1 = adap.apply(array=image, kernel_size=5)
    #print(newimage1)

    th=Thresholding()
    imageTH=th.apply(image, 90)


    amt=BradleyRothThresholding()
    imageAMT=amt.apply(image, win_size=3, threshold=47)

    met=MinimumCrossEntropyThresholding()
    imageMET=met.apply(origImage)

    agt=AdaptiveGaussianThresholding()
    imageAGT=agt.apply(image)


    double=DoubleThreshold()
    imagedouble=double.apply(array=image, threshold1=100, threshold2=140)


    f, (ax1,ax2, ax3, ax4, ax5, ax6) = plt.subplots(1,6, sharey=True)
    ax1.set_title("Thresholding Algorithms")
    ax1.imshow(origImage, cmap="gray")
    ax2.imshow(imageTH, cmap="gray")
    ax3.imshow(imageAMT, cmap="gray")
    ax4.imshow(imageAGT, cmap="gray")
    ax5.imshow(imagedouble, cmap="gray")
    ax6.imshow(imageMET, cmap="gray")
    #ax1.suptitle("Image")
    ax2.title.set_text("Vanilla")
    ax3.title.set_text("Bradley Roth")
    ax4.title.set_text("Adaptivke Gaussian")
    ax5.title.set_text("Double")
    ax6.title.set_text("Minimum Error")
    plt.show()


#main()



