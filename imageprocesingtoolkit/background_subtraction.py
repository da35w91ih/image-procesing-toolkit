import numpy as np


class FrameDifferencing():
    """
    Detects motion and changes between consecutive video frames using
    pixel-wise frame differencing.

    This technique calculates the absolute difference between two
    successive frames to highlight regions where pixel intensities
    have changed. Optionally, thresholding can be applied to suppress
    minor variations and emphasize significant motion.

    When to use:
        - When detecting moving objects in video sequences.
        - When monitoring scenes with relatively static backgrounds.
        - When performing basic motion detection in real-time systems.
        - When identifying changes between consecutive video frames.

    Applications:
        - Video surveillance and security monitoring.
        - Moving object detection and tracking.
        - Traffic and vehicle monitoring.
        - Gesture and human activity recognition.
        - Industrial automation and monitoring.
        - Real-time video analysis.

    Args:
        image (numpy.ndarray): Input image. For OpenCV histogram
            equalization, the input must be an 8-bit, single-channel
            grayscale image (uint8).

    Returns:
        numpy.ndarray: Contrast-enhanced image with equalized
            intensity distribution.

    Notes:
        - Works best with a stationary camera and stable background.
        - Sensitive to illumination changes, shadows, and image noise.
        - Camera movement can lead to false motion detections.
        - Requires consecutive frames with compatible dimensions
          and formats.
        - Computationally efficient and suitable for real-time
          applications.

    See Also:
        Optical Flow, Motion Analysis
    """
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
    """
    Estimates and continuously updates a background model from a
    video stream using a running average of consecutive frames.

    The algorithm maintains a background image that is updated
    over time by incorporating information from newly captured
    frames. Each incoming frame is compared with the current
    background model to identify foreground objects and moving
    regions.

    The background is updated using a weighted average, allowing
    the model to adapt gradually to changes in the scene while
    preserving relatively stable background information.

    When to use:
        - When detecting foreground objects in video streams.
        - When monitoring scenes with relatively stable cameras.
        - When tracking moving objects against a changing background.
        - When adapting to gradual environmental changes.
        - When performing continuous background estimation.

    Applications:
        - Video surveillance and security monitoring.
        - Pedestrian and vehicle detection.
        - Traffic monitoring and analysis.
        - People counting and occupancy detection.
        - Industrial automation and object monitoring.
        - Real-time foreground segmentation.
        - Motion analysis in video streams.

    Args:
        image (numpy.ndarray): Input image. For OpenCV histogram
            equalization, the input must be an 8-bit, single-channel
            grayscale image (uint8).

    Returns:
        numpy.ndarray: Contrast-enhanced image with equalized
            intensity distribution.

    Notes:
        - Works best with a stationary camera.
        - Gradually adapts to changes in the background.
        - The learning rate controls how quickly the background
          model adapts to new frames.
        - A high learning rate enables faster adaptation but may
          cause slowly moving objects to become part of the
          background.
        - A low learning rate provides more stable background
          estimation but adapts slowly to environmental changes.
        - Sudden illumination changes can cause false foreground
          detections.
        - Requires careful initialization of the background model.

    See Also:
        Optical Flow, Motion Analysis
    """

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
    """
    Detects foreground objects in video sequences using a Gaussian
    Mixture Model (GMM) to estimate and model the background.

    The algorithm represents each pixel's intensity or color
    distribution over time using a mixture of multiple Gaussian
    distributions. These distributions model different background
    appearances, allowing the algorithm to handle dynamic scenes
    and gradual changes in the environment.

    Incoming video frames are compared against the Gaussian
    distributions of the background model. Pixels that do not
    sufficiently match the background distributions are classified
    as foreground. The model is continuously updated to adapt to
    changes in the scene.

    When to use:
        - When detecting moving objects in continuous video streams.
        - When dealing with dynamic or periodically changing backgrounds.
        - When multiple background appearances occur at the same pixel.
        - When monitoring scenes with gradual illumination changes.
        - When performing robust foreground segmentation.

    Applications:
        - Video surveillance and security monitoring.
        - Pedestrian and vehicle detection.
        - Traffic monitoring and analysis.
        - People counting and occupancy detection.
        - Object detection in dynamic environments.
        - Industrial automation and monitoring.
        - Real-time foreground segmentation.
        - Motion detection in outdoor environments.

    Args:
        image (numpy.ndarray): Input image. For OpenCV histogram
            equalization, the input must be an 8-bit, single-channel
            grayscale image (uint8).

    Returns:
        numpy.ndarray: Contrast-enhanced image with equalized
            intensity distribution.

    Notes:
        - Models each pixel using multiple Gaussian distributions.
        - Can handle dynamic backgrounds, such as moving leaves,
          flowing water, and repetitive background motion.
        - Adapts to gradual illumination and background changes.
        - The number of Gaussian components influences the model's
          ability to represent different background appearances.
        - Learning rate controls how quickly the model adapts.
        - Sudden illumination changes can still cause false
          foreground detections.
        - Newly stationary objects may eventually be incorporated
          into the background model.
        - Requires more computational resources than simple
          frame differencing or running average methods.

    See Also:
        Optical Flow, Motion Analysis
    """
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
    """
    Detects foreground objects in video sequences using the MOG2
    (Mixture of Gaussians 2) adaptive background subtraction algorithm.

    MOG2 models the background of each pixel using a mixture of
    Gaussian distributions. It continuously updates these
    distributions based on incoming video frames to adapt to
    changes in the scene.

    Each pixel is classified as either background or foreground
    depending on how well its observed intensity or color matches
    the modeled Gaussian distributions. The algorithm can also
    detect shadows and classify them separately from foreground
    objects.

    When to use:
        - When detecting moving objects in continuous video streams.
        - When working with dynamic or periodically changing backgrounds.
        - When multiple background appearances occur at the same pixel.
        - When gradual illumination changes need to be accommodated.
        - When foreground segmentation is required in real-time applications.
        - When shadow detection is beneficial.

    Applications:
        - Video surveillance and security monitoring.
        - Pedestrian and vehicle detection.
        - Traffic monitoring and analysis.
        - People counting and occupancy detection.
        - Object detection in outdoor environments.
        - Industrial automation and monitoring.
        - Real-time foreground segmentation.
        - Motion analysis and video processing.

    Args:
        image (numpy.ndarray): Input image. For OpenCV histogram
            equalization, the input must be an 8-bit, single-channel
            grayscale image (uint8).

    Returns:
        numpy.ndarray: Contrast-enhanced image with equalized
            intensity distribution.

    Notes:
        - Uses multiple Gaussian distributions to model each pixel's
          background behavior.
        - Automatically adapts the number of Gaussian components
          according to the observed pixel distributions.
        - Supports shadow detection through the detectShadows option.
        - Shadow pixels are typically assigned a separate grayscale
          value in the output mask.
        - The learning rate controls how quickly the model adapts
          to changes in the environment.
        - A high learning rate enables faster adaptation but can
          cause stationary foreground objects to become background.
        - A low learning rate provides more stable background
          estimation but adapts more slowly.
        - Dynamic backgrounds can be handled more effectively than
          with simple frame differencing or running average methods.
        - Sudden illumination changes and camera movement can still
          produce false foreground detections.
        - Requires more computational resources than simpler
          background subtraction techniques.

    See Also:
        Optical Flow, Motion Analysis
    """
    def __init__(self):
        super(MOG2, self).__init_()

    def apply(self, array:np.array, alpha:float=0.2) -> np.array:
        pass


class ViBe():
    """
    Detects foreground objects in video sequences using ViBe
    (Visual Background Extractor), a sample-based background
    subtraction algorithm.

    ViBe models the background of each pixel using a collection
    of previously observed pixel values stored in a sample
    background model. Incoming pixel values are compared against
    these samples to determine whether they belong to the
    background or foreground.

    If a pixel value sufficiently matches a specified number
    of background samples within a predefined distance threshold,
    it is classified as background. Otherwise, it is classified
    as foreground.

    The background model is continuously updated by incorporating
    new observations and occasionally updating neighboring pixels.
    This allows the algorithm to adapt to gradual environmental
    changes and dynamic backgrounds.

    When to use:
        - When performing real-time foreground detection.
        - When working with dynamic or changing backgrounds.
        - When computational efficiency and low memory usage
          are important.
        - When detecting moving objects in continuous video streams.
        - When background adaptation is required without complex
          statistical modeling.

    Applications:
        - Video surveillance and security monitoring.
        - Pedestrian and vehicle detection.
        - Traffic monitoring and analysis.
        - People counting and occupancy detection.
        - Motion detection in outdoor environments.
        - Industrial automation and monitoring.
        - Real-time video segmentation.
        - Embedded vision and resource-constrained systems.

    Args:
        image (numpy.ndarray): Input image. For OpenCV histogram
            equalization, the input must be an 8-bit, single-channel
            grayscale image (uint8).

    Returns:
        numpy.ndarray: Contrast-enhanced image with equalized
            intensity distribution.

    Notes:
        - Uses a non-parametric, sample-based background model.
        - Does not require Gaussian distributions or complex
          statistical calculations.
        - Each pixel is represented by a set of previously observed
          intensity or color samples.
        - Background classification depends on the number of
          matching samples and a predefined distance threshold.
        - Randomized model updates help maintain background
          diversity and adaptability.
        - Neighboring pixels may also be updated to improve
          spatial consistency.
        - Requires relatively little memory and computational power.
        - Can handle gradual illumination changes and dynamic
          backgrounds.
        - Sudden illumination changes, camera movement, and
          camouflage can still affect detection accuracy.
        - Stationary foreground objects may eventually be
          incorporated into the background model.

    See Also:
        Optical Flow, Motion Analysis
    """

    def __init__(self):
        super(MOG2, self).__init_()

    def apply(self, array:np.array, alpha:float=0.2) -> np.array:
        pass

class KNNBackgroundSubtraction():
    def __init__(self):
        super(MOG2, self).__init_()

    def apply(self, array:np.array, alpha:float=0.2) -> np.array:
        pass



def main():
    #import gif2numpy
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


#main()