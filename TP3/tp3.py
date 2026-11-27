import cv2
import numpy as np

reference = cv2.imread("ref1.jpg")
scene = cv2.imread("scene1.jpg")

if reference is None:
    raise FileNotFoundError("reference.jpg not found")

if scene is None:
    raise FileNotFoundError("scene.jpg not found")

ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
scene_gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)

ref_float = np.float32(ref_gray)

print(ref_float)

# Part 1: Corner Harris detection

harris = cv2.cornerHarris(ref_float,2,3,0.04)
ref_harris = reference.copy()
threshold = 0.01*harris.max()
ref_harris[harris>threshold] = [0,0,255]

cv2.imshow("ref",reference)
cv2.imshow("ref_harris",ref_harris)
