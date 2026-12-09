import numpy as np
from copy import deepcopy, copy
import cv2

# histogram
def histogram(image):
    width, height = image.shape
    image=image.ravel()

    print(image.shape)
    hist=np.zeros((255,))
    for i in range(len(image)):
        val=image[i]
        #print(val)
        hist[val] = hist[val] + 1
        #print(hist)
    return hist/(width*height)


class HistogramEqualization:
    def __init__(self):
        super(HistogramEqualization, self).__init__()

    def apply(self, image:np.array , kernel_size:int=3) -> np.array:  
        width, height=image.shape      
        hist = histogram(image)

        # normalized histogram
        normHist=hist / 256

        # calculate cumulative distribution function
        cdf = np.cumsum(normHist)

        # Multiply the CDF by the maximum intensity value
        miv = cdf*np.argmax(hist)

        # Map the original pixel values to new intensity values
        L=256
        newimage=np.asarray(image)
        #for i in range(width):
        #    for j in range(height):
        #        #val=image[i,j]
        #print(hist)
        prob=[hist[i]/(width*height) for i in range(len(hist))]
        s_k = (256-1)*cdf
        

        newimage=deepcopy(image)
        for i in range(width):
            for j in range(height):
                val=image[i,j]*s_k[image[i,j]]
                newimage[i,j] = val
        return newimage


class CLAHE:
    def __init__(self):
        super().__init__()

    def apply(self, image:np.array , tile_grid_size:tuple=(6,6), threshold:float=122) -> np.array:
        from thresholding import Thresholding
        th=Thresholding()

        # 1. Divide the image into small regions called tiles.
        width, height = image.shape
        sectionX=np.floor(width/tile_grid_size[0])
        sectionY=np.floor(width/tile_grid_size[1])

        tiles=[]
        for i in range(sectionX):
            for j in range(sectionY):
                img=image[i*(sectionX):(i+1)*sectionX, j*(sectionY):(j+1)*sectionY]
                tiles.append(img)

        # 2. Calculate the histogram for each tile.
        # 3. Apply a contrast limit (clip limit).
        # 4. Redistribute clipped histogram values across the intensity bins.
        # 5. Calculate the cumulative distribution function (CDF).
        tiles_hist=[]
        for i in range(len(tiles)):
            hist=histogram(tiles[i])

            # normalized histogram
            normHist=hist / 256
            
            thresh=th.apply(array=hist, threshold=threshold)
            thresh=np.min([hist, threshold])
            cdf = np.cumsum(normHist)
            tiles_hist.append()

        # 6. Interpolate between neighboring tiles to avoid visible boundaries.


class GammaCorrection:
    def __init__(self):
        super(GammaCorrection, self).__init__()

    def apply(self, image:np.array , gamma:int=2.2) -> np.array:
        table = np.array([((i / 255.0) ** gamma) * 255
            for i in np.arange(0, 256)]).astype("uint8")
        # apply gamma correction using the lookup table
        return cv2.LUT(image, table)


class Darkening:
    def __init__(self):
        super(Darkening, self).__init__()

    def apply(self, array:np.array , value:float) -> np.array:
        return array-value


class LowerContrast:
    def __init__(self):
        super(LowerContrast, self).__init__()

    def apply(self, array:np.array , factor:float=0.5) -> np.array:
        return ((array/255)**factor)*255


class NonlinearLowerContrast:
    def __init__(self):
        super(NonlinearLowerContrast, self).__init__()

    def apply(self, array:np.array , factor:float=0.5) -> np.array:
        return array*factor
    

class Invertation:
    def __init__(self):
        super(Invertation, self).__init__()

    def apply(self, array:np.array) -> np.array:
        return 255-array


class RaiseContrast:
    def __init__(self):
        super(RaiseContrast, self).__init__()

    def apply(self, array:np.array, factor:float=2) -> np.array:
        return array*factor


class NonlinearRaiseContrast:
    def __init__(self):
        super(NonlinearRaiseContrast, self).__init__()

    def apply(self, array:np.array, factor:float=2) -> np.array:
        return ((array/255)**factor)*255



def main():
    import cv2
    from copy import deepcopy

    image = cv2.imread("../data/lena.jpg")    
    image = image[:,:,0]
    new_image=deepcopy(image)
    width, height = image.shape


    histeq=HistogramEqualization()
    histeq_image=histeq.apply(new_image)

    gammacorr=GammaCorrection()
    gamma_image=gammacorr.apply(new_image)

    dark=Darkening()
    dark_image=dark.apply(new_image, 21)

    lowContr=LowerContrast()
    low_contr_image=lowContr.apply(new_image)

    nonlinContr=NonlinearLowerContrast()
    nonlin_image=nonlinContr.apply(new_image)

    inv=Invertation()
    inv_image=inv.apply(new_image)

    raiseContr=RaiseContrast()
    raise_contr_img=raiseContr.apply(new_image,.2)

    nonlinContr=NonlinearLowerContrast()
    raise_contr_image=nonlinContr.apply(new_image,.4)



    #clahe=CLAHE()
    #clahe_image=clahe.apply(new_image)

    import matplotlib.pyplot as plt
    
    f, axs = plt.subplots(2,4,sharey=True)
    axs[0, 0].imshow(image, cmap="gray")
    axs[0, 1].imshow(histeq_image, cmap="gray")
    axs[0, 2].imshow(gamma_image, cmap="gray")
    axs[0, 3].imshow(dark_image, cmap="gray")
    axs[1, 0].imshow(low_contr_image, cmap="gray")
    axs[1, 1].imshow(nonlin_image, cmap="gray")
    axs[1, 2].imshow(inv_image, cmap="gray")
    axs[1, 3].imshow(raise_contr_img, cmap="gray")
    axs[0, 0].title.set_text("Image")
    axs[0, 1].title.set_text("Histogram Equalization")
    axs[0, 2].title.set_text("Gamma Correction")
    axs[0, 3].title.set_text("Darkening")
    axs[1, 0].title.set_text("Low contrast")
    axs[1, 1].title.set_text("Nonlinear low contrast")
    axs[1, 2].title.set_text("Inversion")
    axs[1, 3].title.set_text("Raise Contrast")
    plt.show()


main()