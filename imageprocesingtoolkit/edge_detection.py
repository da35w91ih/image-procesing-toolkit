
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
    """
    Detects edges and object boundaries in images using the Sobel
    operator, a gradient-based image processing technique.

    The Sobel operator estimates the first-order derivatives of
    image intensity in the horizontal and vertical directions.
    It uses two convolution kernels (Sobel X and Sobel Y) to
    highlight intensity changes along the respective axes.

    The resulting horizontal and vertical gradients are combined
    to calculate the overall gradient magnitude, indicating the
    strength of edges at each pixel. The gradient direction can
    also be calculated to determine the orientation of detected
    edges.

    When to use:
        - When detecting object boundaries and contours.
        - When identifying horizontal and vertical edges.
        - When extracting structural features from images.
        - When preparing images for contour detection.
        - When analyzing changes in image intensity.
        - When performing basic feature extraction.

    Applications:
        - Object detection and recognition.
        - Image segmentation and analysis.
        - Shape and contour detection.
        - Lane and road boundary detection.
        - Document image processing.
        - Industrial quality inspection.
        - Medical image analysis.
        - Feature extraction for computer vision applications.

    Args:
        image (numpy.ndarray): Input image. For OpenCV histogram
            equalization, the input must be an 8-bit, single-channel
            grayscale image (uint8).

    Returns:
        numpy.ndarray: Contrast-enhanced image with equalized
            intensity distribution.

    Notes:
        - Uses two convolution kernels to calculate horizontal
          and vertical image gradients.
        - Detects edges based on changes in pixel intensity.
        - The gradient magnitude represents edge strength.
        - The gradient direction describes edge orientation.
        - Larger kernel sizes provide stronger smoothing but may
          reduce the precision of edge localization.
        - Sensitive to image noise and may produce false edges.
        - Applying Gaussian smoothing before edge detection can
          reduce noise sensitivity.
        - Does not inherently distinguish meaningful object
          boundaries from other intensity variations.
        - Computationally efficient and suitable for real-time
          image processing.

    See Also:
        Morphological operations, Filtering
    """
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
    """
    Detects edges and object boundaries in images using the Prewitt
    operator, a gradient-based image processing technique.

    The Prewitt operator estimates the first-order derivatives of
    image intensity in the horizontal and vertical directions.
    It applies two convolution kernels (Prewitt X and Prewitt Y)
    to identify intensity changes along the respective axes.

    The horizontal and vertical gradients are combined to calculate
    the overall gradient magnitude, representing the strength of
    detected edges. The gradient direction can also be calculated
    to determine the orientation of edges.

    When to use:
        - When detecting object boundaries and contours.
        - When identifying horizontal and vertical edges.
        - When extracting structural features from images.
        - When performing basic edge detection with simple kernels.
        - When preparing images for segmentation and feature extraction.
        - When analyzing intensity transitions in images.

    Applications:
        - Object detection and recognition.
        - Image segmentation and analysis.
        - Shape and contour detection.
        - Document image processing.
        - Industrial quality inspection.
        - Lane and road boundary detection.
        - Medical image analysis.
        - Basic computer vision and feature extraction.

    Args:
        image (numpy.ndarray): Input image. For OpenCV histogram
            equalization, the input must be an 8-bit, single-channel
            grayscale image (uint8).

    Returns:
        numpy.ndarray: Contrast-enhanced image with equalized
            intensity distribution.

    Notes:
        - Uses two convolution kernels to calculate horizontal
          and vertical image gradients.
        - Detects edges based on changes in pixel intensity.
        - Uses equally weighted neighboring pixels in its kernels.
        - The gradient magnitude represents edge strength.
        - The gradient direction describes edge orientation.
        - Computationally simple and efficient.
        - Generally more sensitive to noise than more advanced
          edge detection techniques.
        - Does not inherently distinguish meaningful object
          boundaries from other intensity variations.
        - Applying Gaussian smoothing before edge detection can
          help reduce noise sensitivity.
        - Provides less sophisticated noise handling than
          multi-stage methods such as Canny Edge Detection.

    See Also:
        Morphological Operations, Filtering
    """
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
    """
    Detects edges and object boundaries in images using the Laplacian
    operator, a second-order derivative-based image processing technique.

    The Laplacian operator calculates the second-order spatial
    derivatives of image intensity in both horizontal and vertical
    directions. These derivatives are combined to highlight regions
    where the image intensity changes rapidly.

    Unlike gradient-based operators such as Sobel and Prewitt, the
    Laplacian operator is isotropic and detects intensity transitions
    independently of edge orientation. Edges can be identified by
    detecting zero-crossings or thresholding the Laplacian response.

    When to use:
        - When detecting edges in multiple orientations.
        - When identifying rapid intensity changes.
        - When extracting object boundaries and image structures.
        - When detecting fine details and small image features.
        - When performing edge-based image analysis.
        - When enhancing image details using second-order derivatives.

    Applications:
        - Object boundary and contour detection.
        - Image segmentation and analysis.
        - Medical image processing.
        - Industrial quality inspection.
        - Document image analysis.
        - Texture and feature extraction.
        - Image sharpening and detail enhancement.
        - Preprocessing for computer vision applications.

    Args:
        image (numpy.ndarray): Input image. For OpenCV histogram
            equalization, the input must be an 8-bit, single-channel
            grayscale image (uint8).

    Returns:
        numpy.ndarray: Contrast-enhanced image with equalized
            intensity distribution.

    Notes:
        - Uses second-order spatial derivatives to detect intensity
          transitions.
        - Detects edges independently of their orientation.
        - Can highlight fine details and small image structures.
        - More sensitive to image noise than first-order gradient
          operators such as Sobel and Prewitt.
        - Applying Gaussian smoothing before edge detection can
          reduce noise sensitivity.
        - Edge detection can be performed using zero-crossing
          detection or thresholding of the Laplacian response.
        - The resulting Laplacian image may contain positive and
          negative values.
        - Appropriate data types should be used to preserve
          negative gradient responses.
        - Does not inherently distinguish meaningful object
          boundaries from noise or texture variations.

    See Also:
        Morphological Operations, Filtering
    """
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
    """
    Detects edges and object boundaries in images using the Canny
    edge detection algorithm, a multi-stage edge detection technique.

    The algorithm identifies significant intensity transitions
    while reducing noise and suppressing weak or irrelevant edges.

    Canny Edge Detection consists of five main processing stages:
        1. Noise reduction using Gaussian smoothing.
        2. Gradient calculation to determine edge strength and direction.
        3. Non-maximum suppression to thin detected edges.
        4. Double thresholding to classify strong, weak, and irrelevant
           edge responses.
        5. Edge tracking by hysteresis to retain weak edges connected
           to strong edges and discard isolated responses.

    The resulting edge map highlights significant image boundaries
    while minimizing noise, thick edges, and disconnected edge segments.

    When to use:
        - When accurate and well-defined edge detection is required.
        - When detecting object boundaries and contours.
        - When extracting structural features from images.
        - When identifying thin and connected edges.
        - When processing images containing moderate amounts of noise.
        - When preparing images for segmentation and object recognition.

    Applications:
        - Object detection and recognition.
        - Image segmentation and contour extraction.
        - Lane and road boundary detection.
        - Industrial quality inspection.
        - Medical image analysis.
        - Document and character recognition.
        - Shape analysis and feature extraction.
        - Robotics and autonomous navigation.

    Args:
        image (numpy.ndarray): Input image. For OpenCV histogram
            equalization, the input must be an 8-bit, single-channel
            grayscale image (uint8).

    Returns:
        numpy.ndarray: Contrast-enhanced image with equalized
            intensity distribution.

    Notes:
        - Uses Gaussian smoothing to reduce image noise.
        - Calculates image gradients to determine edge strength
          and orientation.
        - Applies non-maximum suppression to obtain thin edges.
        - Uses two thresholds to distinguish strong and weak edges.
        - Hysteresis thresholding preserves weak edges connected
          to strong edges.
        - The lower and upper thresholds strongly influence the
          detection sensitivity.
        - A low threshold may introduce false edges, while a high
          threshold may cause relevant edges to be missed.
        - Generally provides better edge localization and continuity
          than simple gradient-based operators.
        - Computationally more expensive than basic operators
          such as Sobel and Prewitt.
        - Does not inherently distinguish meaningful object
          boundaries from other significant intensity transitions.

    See Also:
        Morphological Operations, Filtering
    """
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