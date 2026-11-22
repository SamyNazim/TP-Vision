
import cv2
import numpy as np
import matplotlib.pyplot as plt

th = 0
type_th = 0

img = cv2.imread('algiers.jpg', cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError("Image file not found. Please check the path and filename.")

cv2.imshow("Original image", img)

# Gradient

def gradient(img, norm=True):
    img = img.astype(np.float32)

    gradX = np.zeros_like(img)
    gradY = np.zeros_like(img)

    gradX[:, 1:] = img[:, 1:] - img[:, :-1]
    gradY[1:, :] = img[1:, :] - img[:-1, :]

    grad = np.sqrt(gradX**2 + gradY**2)

    if norm:
        grad = cv2.normalize(grad, None, 0, 255, cv2.NORM_MINMAX)
    else:
        grad = np.clip(grad, 0, 255)

    return grad.astype(np.uint8)


grad_img_withNorm = gradient(img, norm=True)
cv2.imshow("Gradient with normalization", grad_img_withNorm)

# Sobel

def sobel(img, norm=True):

    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)

    magnitude = cv2.magnitude(gx.astype(np.float32),
                              gy.astype(np.float32))

    if not norm:
        return magnitude

    else:
        return cv2.normalize(magnitude, None, 0, 255,
                             cv2.NORM_MINMAX).astype(np.uint8)


sobel_img = sobel(img, norm=True)
cv2.imshow("Sobel", sobel_img)

# Thresholding

def afficher():

    imgRes = np.zeros_like(img)

    cv2.threshold(img, th, 255, type_th, imgRes)

    cv2.imshow("img", imgRes)


def change_th(x):

    global th

    th = x
    afficher()


def change_type(x):

    global type_th

    type_th = x
    afficher()


afficher()

cv2.createTrackbar("thresh", "img", 0, 255, change_th)
cv2.createTrackbar("type", "img", 0, 4, change_type)

cv2.waitKey(0)
cv2.destroyAllWindows()
