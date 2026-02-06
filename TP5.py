import cv2 as cv
import sys
from matplotlib import pyplot as plt 
import math
import numpy as np

def dilatation(img, se):
    height, width = img.shape
    height_1, width_1 = se.shape
    cy, cx = height_1 // 2, width_1 // 2
    out = np.zeros_like(img)
    for i in range(height):
        for j in range(width):
            maxv = 0
            for m in range(height_1):
                for n in range(width_1):
                    if se[m][n] == 0:
                        continue
                    x = i + (m - cy)
                    y = j + (n - cx)
                    if 0 <= x < height and 0 <= y < width:
                        if img[x, y] > maxv:
                            maxv = img[x, y]

            out[i][j] = maxv
    
    return out


def erosion(img, se):
    height, width = img.shape
    height_1, width_1 = se.shape
    cy, cx = height_1 // 2, width_1 // 2
    out = np.zeros_like(img)
    for i in range(height):
        for j in range(width):
            minv = 255
            for m in range(height_1):
                for n in range(width_1):
                    if se[m][n] == 0:
                        continue
                    x = i + (m - cy)
                    y = j + (n - cx)
                    if 0 <= x < height and 0 <= y < width:
                        if img[x, y] < minv:
                            minv = img[x, y]

            out[i][j] = minv
    return out
def fermeture(img, se):
    img_dil = dilatation(img, se)
    img_ero = erosion(img_dil, se)
    return img_ero

def ouverture(img, se):
    img_ero = erosion(img, se)
    img_dil = dilatation(img_ero, se)
    return img_dil

def morphologicalGradient(img, se):
    img_ero = erosion(img, se)
    img_dil = dilatation(img, se)
    img_dil = img_dil.astype(np.int16)
    img_ero = img_ero.astype(np.int16)
    grad = img_dil - img_ero
    grad = np.clip(grad, 0, 255).astype(np.uint8)
    return grad

if __name__ == "__main__":
    img = cv.imread(r"bin\cas5.png",cv.IMREAD_GRAYSCALE)
    se = cv.imread(r"bin\morphoCross.png",cv.IMREAD_GRAYSCALE)
    img_dil = dilatation(img, se)
    img_ero = erosion(img, se)
    plt.figure(figsize=(10,5))
    plt.subplot(1,3,1)
    plt.title("Original")
    plt.imshow(img, cmap='gray')
    plt.axis('off')

    plt.subplot(1,3,2)
    plt.title("Dilatation")
    plt.imshow(img_dil, cmap='gray')
    plt.axis('off')

    plt.subplot(1,3,3)
    plt.title("Erosion")
    plt.imshow(img_ero, cmap='gray')
    plt.axis('off')

    plt.show()
    img_fer = fermeture(img, se)
    img_ouv = ouverture(img, se)

    plt.figure(figsize=(10,5))
    plt.subplot(1,3,1)
    plt.title("Original")
    plt.imshow(img, cmap='gray')
    plt.axis('off')

    plt.subplot(1,3,2)
    plt.title("Fermeture")
    plt.imshow(img_fer, cmap='gray')
    plt.axis('off')

    plt.subplot(1,3,3)
    plt.title("Ouverture")
    plt.imshow(img_ouv, cmap='gray')
    plt.axis('off')

    plt.show()

    img_grad = morphologicalGradient(img, se)

    plt.figure(figsize=(10,5))
    plt.subplot(1,2,1)
    plt.title("Original")
    plt.imshow(img, cmap='gray')
    plt.axis('off')

    plt.subplot(1,2,2)
    plt.title("Gradient morphologique")
    plt.imshow(img_grad, cmap='gray')
    plt.axis('off')

    plt.show()