import cv2
import numpy as np
import matplotlib.pyplot as plt
import math

img = cv2.imread('algiers.jpg', cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError("Image file not found. Please check the path and filename.")

cv2.imshow("Original image", img)

# Gauss function

sigma = 1.4
def gauss(x,y):
    return(1/(2*math.pi*sigma**2) * math.exp(-(x*x + y*y)/(2*sigma**2)))

kernel = np.zeros((7,7))
som = 0
for i in range(-3,4):
    for j in range (-3,4):
        val = gauss(i,j)
        kernel[i+3,j+3] = val
        som += val

kernel = kernel / som

print(kernel)

img_gauss = cv2.filter2D(img, cv2.CV_8U, kernel)
cv2.imshow("Gauss Image", img_gauss)

#Laplacian filters (edge detection)

kernel = np.array([
    [0, 1, 0], #[0, -1, 0], #[-1, -1, -1],
    [1, -4, 1], #[-1, 4, -1], #[-1, 8, -1],
    [0, 1, 0] #[0, -1, 0] #[-1, -1, -1]
])

lap = cv2.filter2D(img, cv2.CV_32F, kernel)
img_sharp = img.astype(np.float32) + lap
img_sharp = np.clip(img_sharp, 0, 255).astype(np.uint8)

cv2.imshow("Result", img_sharp)

kernel2 = np.array([
    [0, -1, 0],
    [-1, 4, -1],
    [0, -1 , 0]
])

lap2 = cv2.filter2D(img, cv2.CV_32F, kernel2)
img_sharp2 = img.astype(np.float32) + lap2
img_sharp2 = np.clip(img_sharp2, 0, 255).astype(np.uint8)

cv2.imshow("Result 2", img_sharp2)

# Sharpening filters

kernel3 = np.array([
    [0, 1, 0], #[0, -1, 0], #[-1, -1, -1]
    [1, -3, 1], #[-1, 5, -1], #[-1, 9, -1]
    [0, 1, 0] #[0, -1, 0], #[-1, -1, -1]
])

lap3 = cv2.filter2D(img, cv2.CV_32F, kernel3)
img_sharp3 = img.astype(np.float32) 
img_sharp3 = np.clip(img_sharp3, 0, 255).astype(np.uint8)

cv2.imshow("Result 3", img_sharp3)


cv2.waitKey(0)

