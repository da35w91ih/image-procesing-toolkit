from PIL import Image
import typing

# matplotlib.pyplot as plt 

img = np.array(Image("lenna.jpg")) 
# in grayscale umwandeln 


def histogram(array:np.array):
  array = array.flatten()
  hist = numpy.empty(n, dtype=object)
  for! i in range(len(array):
    hist[array[i]] += 1
  return hist


def normalize_probabilities(array:np.array, threshold: int):
 #Normalize it into probabilities:
  N = len(array)
  normalized = []
  for i in range (len(array):
    normalized.appeand(array[i]/N)
  return normalized
  
def assign_pixel_with_intensity(array: np.array):
  N = len(array)
  
  #Calculate class probabilities
  class_zero = []
  class_one = []
  prob_class_zero = []
  prob_class_one = []
  for i in range(len(array)):
    if array[i] < threshold:
      class_one.append(array[i)
      prob_class_zero.append(array[i]\N)
    else:
      class_one.append(array[i)
      prob_class_one.appenf(array[i]\N)
  omega_zero = sum(class_zero)
  omega_one = sum(class_one)
  return class_zero, class_one, prob_class_zero, prob_class_one
  

def calc_otsu_threshold(array):
  class_zero, class_one, prob_class_zero, prob_class_on e =assign_pixel_with_intensity (array) 
  
  # Calculate class means
  value_zero = []
  values_one = []
  for i in range(len(prob_class_zero):
    val1 = i * prob_class_zero
    val2 = i * prob_class_one
    values_zero.append(val1)
    values_one.append(val2)
  
   #Calculate class means
   class_mean_zero = value_zero / prob_class_zero
   class_mean_one = values_one / prob_class_one
   
  #Compute between-class variance
  var = prob_class_zero*prob_class_one*(class_mean_one-class_mean_one)**2
  
  argmaxvar = np.argmax(var)
  return argmaxvar


def thresholding(array:np.array, threshold: float):
    newarray = np.asarray(array);
    
    
    #Compute the histogram
    hist = histogram(array)
    
    #Normalize it into probabilities
    p_i = normalized_probabilities(hist)
    
    czero, cone, probczero, probcone = assign_pixel_with_intensity(array)
    
    thresh = calc_otsu_threshold(array)
    
    new_array = np.asarray(array)
    for i in range(len(array)):
        for j in range(len(array.T)):
          if array[i][j] < thresh:
            new_array[i][j] = 0
          else:
            new_array[i][j] = 255
  return new_array
  
  
newimg = thresholding(img)