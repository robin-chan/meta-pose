import cv2
import numpy as np

def PnP_ransac(K, kpts_h, kpts3d, D=None, conf_thresh=0.3):
    """Perspective-n-Point algorithm with RANSAC sheme for outliers
    See also https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html
    
    Inputs:
    K: (3, 3) camera intrinsic parameters
    kpts_h: (N, 3) homogeneous keypoints
    kpts3d: (N, 3) 3D model keypoints
    D: (N) confidence of each detected keypoint
    
    Returns:
    R: (3, 3) rotation matrix
    t: (3) translation vector
    """

    # Prepare model and image points
    if D is None:
        conf_idx = [i for i in range(len(kpts_h))]
    else:    
        conf_idx = (D > conf_thresh)

    if np.sum(conf_idx) > 3:
        # Prepare model and image points
        model_points = np.array(kpts3d, dtype=np.double)[conf_idx]
        image_points = kpts_h[conf_idx, :2].astype(np.double)

        # Solve Perspective-n-Point problem with RANSAC for outliers
        _, rvec, tvec, _ = cv2.solvePnPRansac(objectPoints=model_points, 
                                              imagePoints=image_points, 
                                              cameraMatrix=K, 
                                              distCoeffs=np.zeros((4,1)), 
                                              flags=cv2.SOLVEPNP_P3P) 

        R, _ = cv2.Rodrigues(rvec)
        t = tvec.reshape([3])
    
    else:
        # If not enough confident keypoints, use simple solution
        R = np.eye(3)
        W = (np.linalg.inv(K) @ kpts_h.T).T
        t = W.mean(axis=0) * np.std(kpts3d, axis=0).mean() / (np.std(W, axis=0).mean() + 1e-12)
    
    return R, t


def PnP(K, image_points, objectPoints):
    """Perspective-n-Point algorithm
    
    Inputs:
    K: (3, 3) camera intrinsic parameters
    image_points: (N, 2) image keypoints
    objectPoints: (N, 3) 3D model keypoints

    Returns:
    R: (3, 3) rotation matrix
    t: (3) translation vector
    """

    objectPoints = np.array(objectPoints, dtype=np.double)
    image_points = np.array(image_points, dtype=np.double)

    _, rvec, tvec, _ = cv2.solvePnPGeneric(objectPoints=objectPoints, 
                                           imagePoints=image_points, 
                                           cameraMatrix=K, 
                                           distCoeffs=np.zeros((4,1)))

    R, _ = cv2.Rodrigues(rvec[0])
    t = tvec[0].reshape([3])
    
    return R, t


def P3P(K, image_points, model_points):

    model_points = np.array(model_points, dtype=np.double)
    image_points = np.array(image_points, dtype=np.double)

    _, rvec, tvec, pnp_loss = cv2.solvePnPGeneric(objectPoints=model_points,
                                                  imagePoints=image_points,
                                                  cameraMatrix=K,
                                                  distCoeffs=np.zeros((4,1)),
                                                  flags=cv2.SOLVEPNP_P3P)

    if pnp_loss is None:
        pnp_loss = [np.inf]
        R = np.eye(3)
        kpts_h = np.hstack([image_points, np.ones([len(image_points), 1])]).astype(np.double)
        W = (np.linalg.inv(K) @ kpts_h.T).T
        t = W.mean(axis=0) * np.std(model_points, axis=0).mean() / (np.std(W, axis=0).mean() + 1e-12)

    else:
        R, _ = cv2.Rodrigues(rvec[0])
        t = tvec[0].reshape([3])
    
    return R, t