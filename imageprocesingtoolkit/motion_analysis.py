import numpy as np
import cv2
#import gif2numpy

from typing import List


def coordinat_chooser(event,x,y,flags,param):
    global go , x_min , y_min, x_max , y_max

    # when you click the right button it is gonna give variables some coordinates
    if event==cv2.EVENT_RBUTTONDOWN:
        
        # if current coordinate of x lower than the x_min it will be new x_min , same rules apply for y_min 
        x_min=min(x,x_min) 
        y_min=min(y,y_min)

         # if current coordinate of x higher than the x_max it will be new x_max , same rules apply for y_max
        x_max=max(x,x_max)
        y_max=max(y,y_max)

        # draw rectangle
        cv2.rectangle(frame,(x_min,y_min),(x_max,y_max),(0,255,0),1)


    """
        if you didn't like your rectangle (maybe if you made some misscliks),  reset the coordinates with the middle button of your mouse
        if you press the middle button of your mouse coordinates will reset and you can give new 2-point pair for your rectangle
    """
    if event==cv2.EVENT_MBUTTONDOWN:
        print("reset coordinate  data")
        x_min,y_min,x_max,y_max=36000,36000,0,0


    cv2.namedWindow('coordinate_screen')
    # Set mouse handler for the specified window, in this case, "coordinate_screen" window
    cv2.setMouseCallback('coordinate_screen',coordinat_chooser)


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


class MeanShiftTracking:
    def __init__(self):
        super(MeanShiftTracking, self).__init__()

    def apply(self, array:List[np.array], track_window:List[int]) -> List[int]:
        (r, p, s, q) = track_window
        print(array.shape)

        mean_shift_vector=lambda x_i,x: np.sum(np.e**(-np.linalg.norm(x_i,x)*x_i))/np.sum(np.exp(-np.linalg.norm(x_i, x)))

        #for i in range(len(array)):
        #Window = array[0][p:p + q, r:r + s]

        # Feature extraction: Calculate a color histogram of the selected object
        histImageR=histogram(array[:,:,0])
        histImageG=histogram(array[:,:,1])
        histImageB=histogram(array[:,:,2])

        #histWindow=[histogram(array[p:p + q, r:r + s, j]) for j in range(3)]

        #Back projection: Compare the histogram with the pixels in the next frame
        #histImage2=[histogram(array[i+1][:,:,j]) for j in range(3)]
        #histWindow2=[histogram(array[p:p + q, r:r + s,j]) for j in range(3)]

        #Probability distribution: Generate a probability map showing where similar pixels are concentrated.
        #bp=cv2.calcBackProject([histWindow, histWindow2], [0], roi, [0, 180],1)

        #print(bp)
        #Mean Shift iteration: Move the tracking window toward the region with the highest probability density.
        #for i in range

        mean_shift_vectorX=mean_shift_vector(bp, frame)
        print(mean_shift_vectorX)
        #mean_shift_vectorY= 

class CamShiftTracking:
    pass


class KernelBasedObjectTracking:
    pass


class EnsembleTracking:
    pass


class KalmanFilter:
    pass


class ParticleFilter:
    pass


    
# hue dict 
hue_dict={ "red":[[[0, 100, 100]],[10, 255, 255]],
           "orange":[[10, 100, 100],[20, 255, 255]],
           "yellow":[[20, 100, 100],[30, 255, 255]],
           "green":[[50, 100, 100],[70, 255, 255]],
           "blue":[[110,50,50],[130,255,255]],
           "violet":[[140, 50, 50],[170, 255, 255]]}




import numpy as np
import cv2
 

# read video
cap = cv2.VideoCapture('../data/dragonfly_repeated.gif')
 
# retrieve the very first 
# frame from the video
_, frame = cap.read()
print(frame)
# set the region for the
# tracking window p, q, r, s
# put values according to yourself
p, q, r, s = 50, 150, 460, 400
track_window = (r, p, s, q)
 
    
# create the region of interest
r_o_i = frame[p:p + q, r:r + s]

# converting BGR to HSV format
hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
 
# apply mask on the HSV frame
mask = cv2.inRange(hsv, 
                   np.array((0., 61., 33.)),
                   np.array((180., 255., 255.)))

# get histogram for hsv channel
roi = cv2.calcHist([hsv], [0], mask, 
                   [180], [0, 180])

# normalize the retrieved values
cv2.normalize(roi, roi, 0, 255, 
              cv2.NORM_MINMAX)
 
# termination criteria, either 15 
# iteration or by at least 2 pt
termination = (cv2.TERM_CRITERIA_EPS | 
               cv2.TERM_CRITERIA_COUNT
               , 15, 2 )




fps=2
out = cv2.VideoWriter('../videos/dragonfly_meanShift.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (480, 480), False)
out = cv2.VideoWriter('../data/output.avi', -1, 20.0, (640,480))

while(True):
    _, frame = cap.read()

    cv2.putText(frame,f"detected color : red" , (25,25),cv2.FONT_HERSHEY_SIMPLEX ,1,(255,255,255),1)
 
    frame = cv2.resize(frame, 
                       (1280, 720), 
                       fx = 0, 
                       fy = 0, 
                       interpolation = cv2.INTER_CUBIC)
 
    # convert BGR to HSV format
    hsv = cv2.cvtColor(frame, 
                       cv2.COLOR_BGR2HSV)
    
    bp = cv2.calcBackProject([hsv], 
                             [0], 
                             roi, 
                             [0, 180], 
                             1)

    print("test")
    print(frame.shape)
    # applying meanshift to get the new region
    #_, track_window = cv2.meanShift(bp, track_window, termination)
    #print()
    twin=MeanShiftTracking().apply(bp, track_window)

 
    # Draw track window on the frame
    x, y, w, h = track_window
    vid = cv2.rectangle(frame, (x, y), 
                        (x + w, y + h), 
                        255, 2)
    
    # show results
    cv2.imshow('tracker', frame)

    out.write(frame)

    k = cv2.waitKey(1) & 0xff
    if k == ord('q'):
        break   
out.release()
cap.release()




# destroy all opened windows
cv2.destroyAllWindows()