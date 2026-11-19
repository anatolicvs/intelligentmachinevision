from typing import Tuple, List
import numpy as np
import matplotlib.pyplot as plt
import cv2

# Chessboard size constants
SQUARE_SIZE = 0.0205
NUM_CORNERS_X = 9
NUM_CORNERS_Y = 7

def generate_chessboard_3D_world_coordinates(
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes 3D points of chessboard cross-junctions in the world 
    coordinate frame. The order of the points in the output arrays 
    should be left-to-right, top-to-bottom.

    Returns:
        X_world: (NUM_CORNERS_X * NUM_CORNERS_Y,) array of world 
                 points along the x-axis.
        Y_world: (NUM_CORNERS_X * NUM_CORNERS_Y,) array of world 
                 points along the y-axis.
        Z_world: (NUM_CORNERS_X * NUM_CORNERS_Y,) array of world 
                 points along the z-axis.
    """
    ##### YOUR CODE STARTS HERE #####
    # A chessboard is a ruler that the camera can see: every inner corner has a known position.
    # We glue the world frame to the board (Section 6.5.2: the world origin lies on the plane, so
    # Z_W = 0 for every corner). Origin = bottom-left inner corner, X to the right, Y up.
    # The corners are listed row by row: left-to-right in a row, and the top row (largest Y) first.
    x = SQUARE_SIZE * np.arange(NUM_CORNERS_X)        # 9 column positions: 0, 1, ..., 8 squares [m]
    y = SQUARE_SIZE * np.arange(NUM_CORNERS_Y)[::-1]  # 7 row positions, reversed: the top row comes first [m]
    X_grid, Y_grid = np.meshgrid(x, y)                # both (7, 9): one array row for one board row
    X_world = X_grid.flatten()                        # row-major order: X runs fast, Y changes every 9 points
    Y_world = Y_grid.flatten()
    Z_world = np.zeros_like(X_world)                  # the board is flat, so every corner has Z_W = 0
    ###### YOUR CODE ENDS HERE ######

    # Sanity check the order is correct
    if (X_world[0] > X_world[-1] or Y_world[0] < Y_world[-1]):
        raise ValueError("Check that order of the coordinates is correct")
    
    return X_world, Y_world, Z_world

def generate_chessboard_2D_pixel_coordinates(img_path: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes 2D pixel coordinates chessboard cross-junctions. The order 
    of the points in the output arrays should be left-to-right, 
    top-to-bottom.

    Args:
        img_path: path to image.

    Returns:
        u_meas: (NUM_CORNERS_X * NUM_CORNERS_Y,) array of pixel 
                coordinates along the x-axis.
        v_meas: (NUM_CORNERS_X * NUM_CORNERS_Y,) array of pixel 
                coordinates along the y-axis.
    """
    img = cv2.imread(img_path, 0)

    ##### YOUR CODE STARTS HERE #####
    # OpenCV finds the 9 x 7 inner corners (the points where four squares meet) in the image.
    # It returns them row by row, but it can start at the top-left or at the bottom-right corner.
    # Point i must be the same physical corner as world point i. So we sort the grid like the world
    # points: left-to-right (u grows) and top-to-bottom (v grows, because v points down in an image).
    found, corners = cv2.findChessboardCorners(img, (NUM_CORNERS_X, NUM_CORNERS_Y))
    if not found:
        raise ValueError("No {} x {} chessboard in {}".format(NUM_CORNERS_X, NUM_CORNERS_Y, img_path))
    grid = corners.reshape(NUM_CORNERS_Y, NUM_CORNERS_X, 2).astype(float)  # grid[row, column] = (u, v)
    if grid[0, 0, 0] > grid[0, -1, 0]:  # the first row runs right-to-left: mirror the columns
        grid = grid[:, ::-1]
    if grid[0, 0, 1] > grid[-1, 0, 1]:  # the first row is the bottom row: mirror the rows
        grid = grid[::-1]
    u_meas = grid[:, :, 0].flatten()    # pixel column of each corner, same order as X_world
    v_meas = grid[:, :, 1].flatten()    # pixel row of each corner, same order as Y_world
    ###### YOUR CODE ENDS HERE ######
    
    return u_meas, v_meas

def compute_homography(
    u: np.ndarray,
    v: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
) -> np.ndarray:
    """
    Computes homography matrix, which is required to transform 3D world 
    coordinates to 2D pixel coordinates.

    Args:
        u: (N,) pixel x-coordinates.
        v: (N,) pixel y-coordinates.
        X: (N,) 3D world x-coordinates.
        Y: (N,) 3D world y-coordinates.
    
    Returns:
        Homography matrix, M, with shape (3, 3).
    """
    ##### YOUR CODE STARTS HERE #####
    # The homography H is the 3 x 3 table that sends a board point P = [X, Y, 1] to a pixel (u, v).
    # Each corner gives two equations that are linear in the 9 entries of H (Eq. 6.20, Section 6.5.1):
    # u * (h3 . P) - (h1 . P) = 0 and v * (h3 . P) - (h2 . P) = 0. We stack them as A h = 0 (Eq. 6.22).
    # The unit vector h with the smallest |A h| is the last right singular vector of A (Eq. 6.23, Example 6.5.1).
    P = np.column_stack([X, Y, np.ones_like(X)])  # (N, 3): one row [X, Y, 1] for each corner
    O = np.zeros_like(P)                          # (N, 3) block of zeros
    A = np.vstack([
        np.hstack([-P, O, u[:, None] * P]),       # N rows [-P, 0, u P] for the u equations
        np.hstack([O, -P, v[:, None] * P]),       # N rows [0, -P, v P] for the v equations
    ])                                            # (2N, 9); h = [h1, h2, h3] holds the rows of H
    _, _, Vt = np.linalg.svd(A)                   # the rows of Vt are the right singular vectors
    M = Vt[-1].reshape(3, 3)                      # smallest singular value is last; |h| = 1 holds already
    return M
    ###### YOUR CODE ENDS HERE ######
    
def compute_intrinsics(homographies: List[np.ndarray]) -> np.ndarray:
    """
    Computes camera intrinsics from a list of homographies.
    
    Args:
        homographies: List of (3, 3) homography matrices, one per calibration image.
    
    Returns:
        Camera intrinsic matrix, K, with shape (3, 3).
    """
    def v(M, i, j):
        return np.array(
            [
                M[0, i] * M[0, j],
                M[0, i] * M[1, j] + M[1, i] * M[0, j],
                M[1, i] * M[1, j],
                M[2, i] * M[0, j] + M[0, i] * M[2, j],
                M[2, i] * M[1, j] + M[1, i] * M[2, j],
                M[2, i] * M[2, j],
            ]
        )

    V = np.array(
        [v(M, 0, 1) for M in homographies] \
            + [v(M, 0, 0) - v(M, 1, 1) for M in homographies]
    )

    ##### YOUR CODE STARTS HERE #####
    # Each image gives two rows of V (Eq. 6.31, Section 6.5.2): the board axes r1 and r2 must be
    # perpendicular and equally long. All images share one camera, so one vector b solves V b = 0 (Eq. 6.32).
    # b holds the 6 different entries of the symmetric matrix B = K^-T K^-1 (Eq. 6.29).
    # Step 1: the SVD gives the unit vector b with the smallest |V b| (Eq. 6.33). Step 2: Eq. 6.34 turns b into K.
    _, _, Vt = np.linalg.svd(V)                   # V is (2N, 6); it needs N >= 3 images
    B11, B12, B22, B13, B23, B33 = Vt[-1]         # b, in the order of Eq. 6.29
    v0 = (B12 * B13 - B11 * B23) / (B11 * B22 - B12**2)          # image center, pixel row
    lam = B33 - (B13**2 + v0 * (B12 * B13 - B11 * B23)) / B11    # free scale of b (b is known up to scale)
    alpha = np.sqrt(lam / B11)                                   # focal length in pixels along u
    beta = np.sqrt(lam * B11 / (B11 * B22 - B12**2))             # focal length in pixels along v
    gamma = -B12 * alpha**2 * beta / lam                         # skewness
    u0 = gamma * v0 / beta - B13 * alpha**2 / lam                # image center, pixel column
    K = np.array([
        [alpha, gamma, u0],
        [0.0, beta, v0],
        [0.0, 0.0, 1.0],
    ])                                            # camera matrix, layout of Eq. 6.11 (Section 6.4.1)
    return K
    ###### YOUR CODE ENDS HERE ######
    
def compute_extrinsics(K: np.ndarray, H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes camera extrinsics from a homography and intrinsics.

    Args:
        K: (3, 3) camera intrinsic matrix.
        H: (3, 3) homography matrix.
    
    Returns:
        R: (3, 3) camera extrinsic rotation matrix.
        t: (3, 1) camera extrinsic translation vector.
    """
    ##### YOUR CODE STARTS HERE #####
    # H = K [r1 r2 t] up to an unknown scale (Eq. 6.27). Multiply by K^-1 to remove the camera,
    # then divide by the length of the first column, because r1 must have length 1 (Eq. 6.35).
    # r3 is the cross product of r1 and r2. Noise makes [r1 r2 r3] not exactly a rotation,
    # so the SVD replaces it with the nearest true rotation R = U V^T (Eq. 6.36, Section 6.5.2).
    KinvM = np.linalg.inv(K) @ H                   # columns: s*r1, s*r2, s*t with one unknown scale s
    if KinvM[2, 2] < 0:                            # s < 0 puts the board behind the camera (t_z < 0):
        KinvM = -KinvM                             # H and -H are the same homography, so flip the sign
    r1 = KinvM[:, 0] / np.linalg.norm(KinvM[:, 0])  # board X axis, seen from the camera
    r2 = KinvM[:, 1] / np.linalg.norm(KinvM[:, 1])  # board Y axis, seen from the camera
    r3 = np.cross(r1, r2)                          # board Z axis: right-handed third axis
    t = (KinvM[:, 2] / np.linalg.norm(KinvM[:, 0])).reshape(3, 1)  # camera origin to board origin [m]
    Q = np.column_stack([r1, r2, r3])              # close to a rotation, but r1 . r2 is not exactly 0
    U, _, Vt = np.linalg.svd(Q)                    # Q = U S V^T
    R = U @ Vt                                     # set all singular values to 1: nearest rotation
    ###### YOUR CODE ENDS HERE ######

    return R, t

def transform_world_to_pixel(
    K: np.ndarray, 
    R: np.ndarray, 
    t: np.ndarray, 
    P: np.ndarray
) -> np.ndarray:
    """
    Transforms 3D point in world coordinates to homogenous point in pixel 
    coordinates.

    Note: Recall the convention, where R, t are the rotation and 
    translation of the world frame with respect to the camera frame (not 
    vice versa!)

    Args:
        K: (3, 3) camera intrinsic matrix.
        R: (3, 3) camera extrinsic rotation matrix.
        t: (3, 1) camera extrinsic translation vector.
        P: (3,) 3D point in world coordinates.

    Returns:
        p: (3,) homogenous point in pixel coordinates.
    """
    ##### YOUR CODE STARTS HERE #####
    # The full camera model in one line (Eq. 6.17, Section 6.4.3): p^h = K [R t] P_W^h.
    # First [R t] moves the point from the world frame into the camera frame: P_C = R P + t (Eq. 6.15).
    # Then K turns the camera-frame point into pixels. The result is homogeneous: p = (s u, s v, s),
    # where s is the depth Z_C. The caller divides by the third entry to get (u, v).
    P_cam = R @ P + np.reshape(t, 3)  # (3,) point in the camera frame; t may be (3, 1) or (3,)
    p = K @ P_cam                     # (3,) homogeneous pixel
    return p
    ###### YOUR CODE ENDS HERE ######