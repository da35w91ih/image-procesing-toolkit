import numpy as np
from PIL import Image
# matplotlib.pyplot as plt 

img = np.array(Image("lenna.jpg")) 

def thresholding(array:np.array, threshold: float):
    newarray = np.asarray(array);
    
    for i in range(len(array)):
        for j in range(len(array.T)):
            if array[i][j] < threshold:
                array[i][j] == 0;
            else:
                array[i][j] == 1;
    return array
    
newimage = thresholding(img ,197.5)

print(newimage)

#plt.imshow(newimage)
#plt.show()

def main():
    if __name__ == "main":
        print("hello")