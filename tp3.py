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

#print(ref_float)

# Part 1: Corner Harris detection

harris = cv2.cornerHarris(ref_float,2,3,0.04)
ref_harris = reference.copy()
threshold = 0.01*harris.max()
ref_harris[harris>threshold] = [0,0,255]

cv2.imshow("ref",reference)
cv2.imshow("ref_harris",ref_harris)

cv2.waitKey(0)

# Part 2: SIFT detection

sift = cv2.SIFT_create()

# kp: key points
kp_ref, des_ref = sift.detectAndCompute(ref_gray,None)
kp_scene, des_scene = sift.detectAndCompute(scene_gray,None)

print("Ref keypoints:", len(kp_ref))
print("Scene keypoints:", len(kp_scene))
print("Descriptor keypoints:", des_ref.shape)

ref_features = cv2.drawKeypoints(reference,kp_ref,None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
scene_features = cv2.drawKeypoints(scene,kp_scene,None,flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS
)

cv2.imshow("ref",ref_features)
cv2.imshow("ref_harris",scene_features)

cv2.waitKey(0)

# Part 3: ORB Detection

orb = cv2.ORB_create(nfeatures=1000)

orb_kp_ref, orb_des_ref = \
    orb.detectAndCompute(ref_gray,None)

orb_kp_scene, orb_des_scene = \
    orb.detectAndCompute(scene_gray,None)

print("ORB reference:", len(orb_kp_ref))
print("ORB scene:", len(orb_kp_scene))

#ref_features = cv2.drawKeypoints(reference,orb_kp_ref,None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
#scene_features = cv2.drawKeypoints(scene,orb_kp_scene,None,flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)

#cv2.imshow("ref",ref_features)
#cv2.imshow("ref_harris",scene_features)

#cv2.waitKey(0)

# Part 4: SIFT Brute-Force Matching (can use ORB too)

bf = cv2.BFMatcher(cv2.NORM_L2,crossCheck=True)

matches = bf.match(des_ref, des_scene)
matches = sorted(matches,key=lambda x: x.distance)

matched = cv2.drawMatches(
    reference,kp_ref,scene,kp_scene,matches[:50],None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

cv2.imshow("SIFT_Matched with Brute Force",matched)
cv2.waitKey(0)

# Part 5 : RAtio test

bf = cv2.BFMatcher()

knn_matches = bf.knnMatch(des_ref,des_scene,k=2)

good_matches = []
for m, n in knn_matches:
    if m.distance < 0.75*n.distance:
        good_matches.append(m)

print("Good matches:",len(good_matches))

# Visualisation 

good_image = cv2.drawMatches(
    reference,kp_ref,scene,kp_scene,good_matches,None,
    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
)

cv2.imshow("SIFT_matched with Ratio",good_image)
cv2.waitKey(0)


# Part 6 : Estimate Homography

if len(good_matches) >= 4:
    src_pts = np.float32([
        kp_ref[m.queryIdx].pt for m in good_matches
    ]).reshape(-1, 1, 2)

    dst_pts = np.float32([
        kp_scene[m.trainIdx].pt for m in good_matches
    ]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(
        src_pts, dst_pts, cv2.RANSAC, 5.0
    )
else:
    print("Not enough matches.")

# Draw matches after Homography

if H is not None and mask is not None:

    inlier_matches = [
        good_matches[i]
        for i in range(len(good_matches)) 
        if mask[i][0] == 1
    ]

    print("Inlier matches:",  len(inlier_matches))
    inlier_image = cv2.drawMatches(
        reference, kp_ref, scene, kp_scene, inlier_matches, None, matchColor=(0, 255, 0), singlePointColor=(0, 0, 255), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    cv2.imshow("Matches After Homography (Inliers)", inlier_image)
    cv2.waitKey(0)

# Part 7: Count Inliers

if mask is not None:
    inliers = int(mask.sum())
    print("Number of inliers:", inliers)
    print("Total good matches:", len(good_matches))

ratio = (inliers / len(good_matches))
print("inlier ratio:", ratio)

# Part 8: Locate the Object

h, w = ref_gray.shape

corners = np.float32([
    [0,0],
    [w,0],
    [w,h],
    [0,h]
]).reshape(-1, 1, 2)

projected = cv2.perspectiveTransform(corners, H)

scene_result = scene.copy()
cv2.polylines(
    scene_result,
    [np.int32(projected)],
    True,
    (0, 255, 0),
    3,
)
cv2.imshow("SIFT Scene Result", scene_result)
cv2.waitKey(0)
cv2.destroyAllWindows()