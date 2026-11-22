import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread('green.jpg',cv2.IMREAD_COLOR)

if img is None:
    raise FileNotFoundError("Image file not found. Please check the path and filename.")

gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
cv2.imshow("gray", gray)

# Créer bruit aléatoire
noise = np.random.normal(0,25,gray.shape)

# Appliquer bruit à l'image 
noisy = gray.astype(np.float32) + noise
noisy = np.clip(noisy,0, 255).astype(np.uint8)

# Afficher bruit et image
cv2.imshow("noise", noise)
cv2.imshow("noisy", noisy)

def blur_image(value):
    k = 2 * value + 1
    mean_filtered = cv2.blur(noisy,(k,k)) 
    cv2.imshow("Blur", mean_filtered)

cv2.namedWindow("Blur")
cv2.createTrackbar("Kernel size", "Blur",2,20,blur_image)
blur_image(2)

# mean (moyenne normale) gauss (moyenne pondérée)

def gauss_blur_image(value):
    k = 2 * value + 1
    gaussian = cv2.GaussianBlur(noisy, (k, k), 0)
    cv2.imshow("GaussianBlur", gaussian)


cv2.namedWindow("GaussianBlur")
cv2.createTrackbar("Kernel size", "GaussianBlur", 1, 20, gauss_blur_image)

gauss_blur_image(2)

# Filtre median : conserve mieux les contours

def median_blur_image(value):
    k = 2*value+1
    median = cv2.medianBlur(noisy, k)
    cv2.imshow("MedianBlur", median)

cv2.namedWindow("MedianBlur")
cv2.createTrackbar("Kernel size", "MedianBlur", 1, 20, median_blur_image)

median_blur_image(2)

# Histogram (Fréquence des niveaux de gris)

hist = cv2.calcHist([gray],[0],None,[256],[0,256])

# rendre image plus sombre: img_dark = img / 2

gray2 = (gray/2).astype(np.uint8)

hist2 = cv2.calcHist([gray2], [0], None, [256], [0, 256])

# rendre image plus claire: img_bright = img + 128

gray3 = (gray/2+127).astype(np.uint8)

hist3 = cv2.calcHist([gray3], [0], None, [256], [0, 256])

# Equalizing, Normalizing, CLAHE

gray = (gray/2+50).astype(np.uint8)

hist = cv2.calcHist([gray],[0],None,[256],[0,256])

gray_equ = cv2.equalizeHist(gray)

gray_min, g_max = gray.min(), gray.max()
#gray_norm = ([gray.astype(np.float32) - gray_min] / (g_max - gray_min) * 255).astype(np.uint8)
gray_norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

gray_clahe = clahe.apply(gray)

hist2 = cv2.calcHist([gray_equ],[0],None,[256],[0,256])

hist3 = cv2.calcHist([gray_norm],[0],None,[256],[0,256])

hist4 = cv2.calcHist([gray_clahe],[0],None,[256],[0,256])

# Display all histograms

# First window: Original, Darkened and Brightened Histograms

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.plot(hist)
plt.title("Image Histogram")
plt.xlabel("Intensity")
plt.ylabel("Frequency")
plt.xlim(0, 255)

plt.subplot(1, 3, 2)
plt.plot(hist2)
plt.title("Darkened Image Histogram")
plt.xlabel("Intensity")
plt.ylabel("Frequency")
plt.xlim(0, 255)

plt.subplot(1, 3, 3)
plt.plot(hist3)
plt.title("Brightened Image Histogram")
plt.xlabel("Intensity")
plt.ylabel("Frequency")
plt.xlim(0, 255)

plt.tight_layout()

# Second window: Equalized, Normalized and CLAHE Histograms

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.plot(hist2)
plt.title("Equalized Image Histogram")
plt.xlabel("Intensity")
plt.ylabel("Frequency")
plt.xlim(0, 255)

plt.subplot(1, 3, 2)
plt.plot(hist3)
plt.title("Normalized Image Histogram")
plt.xlabel("Intensity")
plt.ylabel("Frequency")
plt.xlim(0, 255)

plt.subplot(1, 3, 3)
plt.plot(hist4)
plt.title("CLAHE Image Histogram")
plt.xlabel("Intensity")
plt.ylabel("Frequency")
plt.xlim(0, 255)

plt.figure(figsize=[10,5])
plt.plot(hist)
plt.plot(hist2)
plt.plot(hist3)
plt.plot(hist4)
plt.title("Image Histogram Comparaison (Blue = Original | Orange = Equalized | Green = Normalized | Red = CLAHE)")
plt.xlabel("Intensity")
plt.ylabel("Frequency")
plt.xlim(0, 255)

plt.tight_layout()
plt.show()

