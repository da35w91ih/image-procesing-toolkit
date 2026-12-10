# 🖼️ Image Processing Library

<span style="color:red">Still work on progress</span>

![image info](static/title_page1.jpg)


A comprehensive image processing library providing a collection of classical computer vision and digital image processing algorithms. The package offers implementations of commonly used techniques for image enhancement, filtering, edge detection, morphological processing, feature extraction, segmentation, thresholding, and image registration.

Whether you are working on computer vision applications, image analysis, or experimenting with digital image processing techniques, this library provides a collection of fundamental algorithms in one place.

## ✨ Features


### 0. Noise
# Overview of Image Noise Types

| No. | Noise Type | Description | Characteristics |
|---:|---|---|---|
| 1 | Gaussian Noise | Random noise following a normal probability distribution. | Additive, normally distributed |
| 2 | Salt-and-Pepper Noise | Random pixels replaced with minimum (black) or maximum (white) intensity values. | Sparse, impulsive |
| 3 | Gamma Noise | Noise following a Gamma probability distribution. | Non-negative, asymmetric |
| 4 | Speckle Noise | Interference-based noise commonly found in ultrasound and SAR images. | Multiplicative, signal-dependent |
| 5 | Poisson Noise | Random fluctuations caused by photon or particle counting. | Signal-dependent, discrete |
| 6 | Exponential Noise | Noise following an exponential probability distribution. | Non-negative, right-skewed |
| 7 | Rayleigh Noise | Noise following a Rayleigh probability distribution. | Non-negative, asymmetric |
| 8 | Uniform Noise | Random noise values uniformly distributed within a specified interval. | Additive, bounded |
| 9 | Cauchy Noise | Noise following a Cauchy probability distribution. | Heavy-tailed, extreme outliers |
| 10 | Pink Noise (1/f Noise) | Noise with power spectral density inversely proportional to frequency. | Frequency-dependent, stronger low-frequency components |


### 1. Edge Detection

![image info](static/edge_detection.png)

Algorithms for identifying boundaries, contours, and intensity transitions within images.

- **Canny Edge Detection** – Detects edges using gradient analysis, non-maximum suppression, and hysteresis thresholding.
- **Laplacian** – Detects edges by computing the second-order spatial derivative of an image.
- **Prewitt** – Detects horizontal and vertical edges using Prewitt convolution kernels.
- **Sobel** – Detects edges using gradient approximations in horizontal and vertical directions.

### 2. Morphological Operations

![image info](static/morphological_operations.png)

Shape-based image processing operations commonly applied to binary and grayscale images.

- **Opening** – Removes small objects and noise while preserving larger structures.
- **Closing** – Fills small holes and connects nearby objects.
- **Erosion** – Shrinks foreground regions and removes small structures.
- **Dilation** – Expands foreground regions and fills small gaps.

### 3. Image Enhancement

![image info](static/enhancement.png)

Techniques for improving image contrast, brightness, and visual quality.

- **CLAHE (Contrast Limited Adaptive Histogram Equalization)** – Enhances local contrast by equalizing image regions independently while limiting noise amplification through contrast clipping.
- **Gamma Correction** – Adjusts image brightness using a nonlinear intensity transformation, allowing shadows and highlights to be brightened or darkened without uniformly changing all pixel values.
- **Histogram Equalization** – Improves global image contrast by redistributing intensity values across the available range, making details more visible in poorly contrasted images.
- **Darkening** – Reduces the overall brightness of an image by decreasing pixel intensity values, making the image appear darker while preserving its original color relationships.
- **Lower Contrast** – Reduces the difference between bright and dark regions by compressing the intensity range, resulting in a softer and more uniform appearance.
- **Nonlinear Lower Contrast** – Reduces contrast using a nonlinear intensity transformation, selectively compressing tonal differences while preserving important details in specific brightness regions.
- **Inversion** – Reverses the intensity values of an image by converting bright pixels into dark ones and dark pixels into bright ones, producing a negative-like visual effect.
- **Raise Contrast** – Increases the difference between bright and dark regions by expanding the intensity range, making image details and structures more distinguishable.
- **Raise Nonlinear Contrast** – Enhances contrast through a nonlinear intensity transformation, selectively increasing tonal differences in certain brightness ranges to emphasize details while maintaining other regions.

&#x20;Share


### 4. Feature Extraction

Algorithms for detecting and describing distinctive image features.

- **Harris Corner Detection** – Detects corners based on local intensity variations.
- **SIFT (Scale-Invariant Feature Transform)** – Extracts scale- and rotation-invariant keypoints and descriptors.
- **ORB (Oriented FAST and Rotated BRIEF)** – Provides efficient keypoint detection and binary descriptors.
- **HOG (Histogram of Oriented Gradients)** – Extracts shape and appearance features based on local gradient orientations.

### 5. Image Filtering

![image info](static/filtering.png)


Filtering techniques for noise reduction, smoothing, and image preprocessing.

- **Gaussian Filter** – Smooths images using a Gaussian kernel.
- **Median Filter** – Reduces impulse noise while preserving edges.
- **Mean Filter** – Smooths images by averaging neighboring pixel values.

### 6. Image Segmentation

Methods for dividing an image into meaningful regions or clusters.

- **Otsu Segmentation** – Separates foreground and background using an automatically determined threshold.
- **Adaptive Thresholding** – Computes local thresholds to handle varying illumination.
- **K-Means Clustering** – Groups pixels into clusters based on their feature similarity.

### 7. Thresholding

![image info](static/thresholding.png)
 
A collection of global and local thresholding algorithms for converting grayscale images into binary representations.

- **Adaptive Thresholding** – Determines thresholds based on local image neighborhoods.
- **Adaptive Mean Thresholding** – Calculates local thresholds using the mean intensity of neighboring pixels.
- **Minimum Error Thresholding** – Determines an optimal threshold by minimizing classification error.
- **Bradley-Roth Thresholding** – Uses local integral image statistics to perform adaptive binarization.
- **Minimum Cross-Entropy Thresholding** – Determines a threshold by minimizing cross-entropy between the original and segmented image distributions.
- **Double Thresholding** – Uses two threshold values to classify pixels into different intensity regions.
- **Kapur's Entropy-Based Thresholding** – Determines an optimal threshold by maximizing the entropy of foreground and background classes.
- **Otsu Thresholding** – Automatically determines a global threshold by maximizing between-class variance.

### 8. Image Registration

Techniques for aligning two or more images of the same scene or object.

- Image alignment and geometric transformation.
- Feature-based matching and correspondence.
- Estimation of transformations between images.
- Image-to-image alignment for comparison and analysis.

### Motion analysis
Motion Analysis explores different approaches to identifying movement between consecutive video frames. The project implements fundamental motion detection techniques and provides visual representations of detected changes over time.


<video src="videos/dfly_framediff.mp4" width="320" height="240" controls></video>


Techniques for differencing two or more images of the same scene or object:
- **Frame Differencing** – Detect motion by calculating pixel-wise differences between consecutive frames.


## 🛠️ Installation

Clone the repository:

```bash
git clone https://github.com/da35w91ih/image-processing-toolkit.git
```

Navigate to the project directory:

```bash
cd image-processing-toolkit
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

If the package supports installation through pip, you can also use:

```bash
pip install .
```

## 🚀 Usage

Import the desired algorithms from the package and apply them to your images.

The following examples illustrate the intended usage. Adapt the imports and function names to match the actual implementation.

### Example: Edge Detection

```python
   
image = image[:,:,0]
image_orig = deepcopy(image)
width, height = image.shape

sobel = SobelEdgeDetection()
sobelimg, _ = sobel.apply(image_orig)

f, (ax1,ax2) = plt.subplots(1,2, sharey=True)
ax1.imshow(image, cmap="gray")
ax2.imshow(sobelimg, cmap="gray")
plt.show()
```

### Example: Image Enhancement

```python
image = image[:,:,0]
image_orig = deepcopy(image)
width, height = image.shape

sobel = GammaCorrection()
gamma = sobel.apply(image_orig)

f, (ax1,ax2) = plt.subplots(1,2, sharey=True)
ax1.imshow(image, cmap="gray")
ax2.imshow(gamma, cmap="gray")
plt.show()
```

### Example: Morphological Operations

```python
image = image[:,:,0]
image_orig = deepcopy(image)
width, height = image.shape

opening = Opening()
opening_img = opening.apply(image_orig)

f, (ax1,ax2) = plt.subplots(1,2, sharey=True)
ax1.imshow(image, cmap="gray")
ax2.imshow(opening_img, cmap="gray")
plt.show()
```

### Example: Image Filtering

```python
image = image[:,:,0]
image_orig = deepcopy(image)
width, height = image.shape

mean = MeanFilter()
mean_img = mean.apply(image_orig)

f, (ax1,ax2) = plt.subplots(1,2, sharey=True)
ax1.imshow(image, cmap="gray")
ax2.imshow(mean_img, cmap="gray")
plt.show()
```

### Example: Thresholding

```python
image = image[:,:,0]
image_orig = deepcopy(image)
width, height = image.shape

doubleth = DoubleThreshold()
threshold_img = doubleth.apply(image_orig)

f, (ax1,ax2) = plt.subplots(1,2, sharey=True)
ax1.imshow(image, cmap="gray")
ax2.imshow(threshold_img, cmap="gray")
plt.show()
```

### Example: Feature Extraction

```python
image = image[:,:,0]
image_orig = deepcopy(image)
width, height = image.shape

harris = HarrisFeatureExtraction()
harris_img = harris.apply(image_orig)

f, (ax1,ax2) = plt.subplots(1,2, sharey=True)
ax1.imshow(image, cmap="gray")
ax2.imshow(harris_img, cmap="gray")
plt.show()
```

*Note: These examples use illustrative module and function names. Replace them with the actual API provided by the package.*

## 📦 Dependencies

The package may use the following libraries, depending on the implementation:

- [NumPy](https://numpy.org/) – Numerical computations and array operations.
- [OpenCV](https://opencv.org/) – Image processing and computer vision operations.
- [SciPy](https://scipy.org/) – Scientific and numerical computing.
- [Matplotlib](https://matplotlib.org/) – Image visualization and plotting.
- [scikit-image](https://scikit-image.org/) – Image processing and feature extraction.

## 🧪 Testing

Run the test suite using:

```bash
pytest
```

## 🎯 Applications

This library can be used for:

- Digital image processing education and research.
- Computer vision prototyping.
- Image enhancement and restoration.
- Object and feature detection.
- Image segmentation and classification preprocessing.
- Document image processing and binarization.
- Image alignment and comparison.

## 🤝 Contributing

Contributions are welcome!

If you would like to contribute:

1. Fork the repository.
2. Create a new feature branch.
3. Implement your changes.
4. Add or update tests.
5. Submit a pull request.

Please ensure that new algorithms are documented and include appropriate examples where possible.

## 📄 License

This project is licensed under the [MIT License](LICENSE).

## 👨‍💻 Author

**Your Name**

- GitHub: [@da35w91ih](https://github.com/da35w91ih)

---

⭐ If you find this project useful, consider giving it a star on GitHub!