# Eigenfaces: Visualizing Faces Through Eigenvectors

**A Written Report for CS 3101N — Discrete Structures III**

**Submitted to:** Katrina B. Fuentes, Ph.D.<br>
**Submitted by:** Khugo Sebastian E. Auditor<br>
**Class Schedule:** 2 CS 3101N TTh 7:30–9:00 am

**University of San Carlos**

---

## I. Introduction

Biometric authentication is widely used in devices and applications to protect user data and control access, and face recognition is one of its most common forms (Duda et al., 2001). A face scanner captures an image of the user, extracts facial features, and builds a profile that the system compares against new images. Numerically, a digital image is a matrix of pixel intensities, which can be flattened into a single vector.

This representation is large. A 64 × 64 grayscale image becomes a vector in 4,096-dimensional space, and images used in real systems are much bigger (Gonzalez & Woods, 2018). Comparing faces pixel by pixel is expensive and sensitive to noise, and much of the data is redundant because neighboring pixels are strongly correlated. The central problem is how to represent a face with far fewer numbers while keeping what makes it distinguishable from other faces.

Linear algebra offers a way to do this. An eigenvector of a matrix is a direction the matrix only stretches, never rotates, and its eigenvalue is the stretch factor. When applied to the covariance matrix of a set of face images, the eigenvectors with the largest eigenvalues point along the directions in which faces vary the most. Sirovich and Kirby (1987) first used this idea to describe faces compactly, and Turk and Pentland (1991) extended it to face recognition. Displayed as images, these eigenvectors look like ghostly faces, which is why they are called eigenfaces. Any face can then be approximated as the average face plus a weighted sum of a few eigenfaces, so a 4,096-value image can be stored in a few dozen numbers.

Eigenvalues and eigenvectors are often taught as abstract computations on small matrices, which makes their purpose hard to see. Eigenfaces close that gap, because every eigenvector can be displayed and interpreted as an image.

This report explains how the eigenvectors and eigenvalues of a covariance matrix extract the main components of a face dataset, and how projecting onto those components compresses and reconstructs faces. The process is demonstrated in a Jupyter notebook using the Olivetti faces dataset (Samaria & Harter, 1994) in the Python library scikit-learn (Pedregosa et al., 2011). Deep-learning-based recognition, robustness to lighting and pose, and ethical and privacy concerns are outside the scope of this report. Section II covers the data representation, the mathematics of PCA, and the notebook results.

---

## II. Main Discussion

This section entails the theoretical and mathematical framework underlying the eigenface approach, tracing the pipeline from raw image data to compression and reconstruction.

### 2.1 Representing Faces as Data

To analyze faces computationally, each grayscale image is represented as a matrix of pixel intensity values, which is flattened into a high-dimensional vector. In this study, facial data is drawn from the Olivetti faces dataset available via scikit-learn, consisting of 400 images of 40 individuals. These images are processed and manipulated within a Jupyter notebook environment to prepare the data for principal component analysis (PCA) and eigenface construction.

A grayscale digital image is a grid of pixel intensities. In the Olivetti faces dataset (AT&T Laboratories Cambridge, as distributed in scikit-learn), each image is 64 × 64 pixels, so every face contains 4,096 pixels. Each pixel stores a brightness value, scaled in scikit-learn between 0 (black) and 1 (white). A face is therefore a 64 × 64 matrix of numbers. Figure 2.1.1 shows a small 3 × 3 patch of pixels alongside its numeric matrix.

**Source Code 2.1.1.** *Initializing and Printing 3×3 Matrix*

```python
# Figure 2.1.1: 3x3 patch and its matrix
patch = images[0][30:33, 30:33]
fig, ax = plt.subplots(figsize=(3, 3))
ax.imshow(patch, cmap="gray", vmin=0, vmax=1)
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{patch[i, j]:.2f}", ha="center", va="center", color="red")
ax.set_title("3x3 pixel patch")
ax.axis("off")
plt.show()
```

> **Figure 2.1.1.** *3 × 3 pixel grid and its matrix representation.* Each cell shows the grayscale intensity value (0–1) of that pixel.

To apply linear algebra to many faces at once, each matrix is flattened into a single vector by placing its rows end to end. A 64 × 64 image becomes a vector $\mathbf{x} \in \mathbb{R}^{4096}$. For example, the 3 × 3 patch in Figure 2.1.1 becomes a 9 × 1 vector. This means each face is a single point in a 4,096-dimensional space, and two faces are similar if their points lie close together.

The dataset contains 400 images: 10 photographs each of 40 different people. Stacking the flattened faces as rows gives the data matrix $\mathbf{X}$ of size 400 × 4,096. Each row is one face, and each column is one pixel position tracked across all faces. In the notebook, `X.shape` returned `(400, 4096)`, which matches this description. Figure 2.1.2 shows a sample of the faces stored in $\mathbf{X}$.

**Source Code 2.1.2.** *Subplotting of Pixels and Printing of Output*

```python
print("Flattened patch (9x1):\n", patch.flatten().reshape(-1, 1))

# Figure 2: sample faces
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for ax, i in zip(axes.ravel(), range(0, 400, 40)):    # one face per person
    ax.imshow(images[i], cmap="gray")
    ax.set_title(f"Person {y[i]}", fontsize=8)
    ax.axis("off")
plt.suptitle("Sample faces from the Olivetti dataset")
plt.tight_layout()
plt.show()
```

> **Figure 2.1.2.** *Sample faces from the Olivetti dataset.* A 2 × 5 grid showing one face per person for 10 of the 40 individuals.

This matrix is large, and most of its 1.6 million entries are redundant, since neighboring pixels tend to have similar values. The challenge is to find a much smaller set of numbers that still captures how faces differ from one another. Before extracting those patterns, the data must first be centered around the average face, as discussed in Section 2.2.

---

### 2.2 Preprocessing: The Mean Face and Centering

Principal component analysis describes how data varies around its average (Jolliffe & Cadima, 2016), so the average must be removed first. Given the $n = 400$ flattened faces $\mathbf{x}_1, \dots, \mathbf{x}_n$, the mean face is:

$$\boldsymbol{\mu} = \frac{1}{n} \sum_{i} \mathbf{x}_i$$

This is the pixel-by-pixel average over all faces, a vector in $\mathbb{R}^{4096}$. Each face is then centered by subtracting it:

$$\tilde{\mathbf{x}}_i = \mathbf{x}_i - \boldsymbol{\mu}$$

Stacking the centered faces gives the centered data matrix $\tilde{\mathbf{X}}$ (400 × 4,096). Every column of $\tilde{\mathbf{X}}$ now has a mean of zero.

A small example shows the idea. Take three "faces" with two pixels each: (4, 6), (6, 10), and (8, 8). The mean is $\boldsymbol{\mu} = (6, 8)$, so the centered faces are (−2, −2), (0, 2), and (2, 0). Each column now sums to zero, and the points are the same cloud shifted so that its center sits at the origin.

**Source Code 2.2.1** *Mean Face Centering, Verification, and Plotting*

```python
# ---- Hand example (use in the text, no figure) ----
A = np.array([[4, 6], [6, 10], [8, 8]], dtype=float)
mu_A = A.mean(axis=0)
A_centered = A - mu_A
print("Mean:", mu_A)
print("Centered:\n", A_centered)
print("Column sums:", A_centered.sum(axis=0))

# ---- Mean face and centering ----
mean_face = X.mean(axis=0)             # (4096,)
X_centered = X - mean_face             # (400, 4096)

# ---- Verification (quote these outputs in the report) ----
pca = PCA(n_components=100).fit(X)
print("Matches sklearn mean:", np.allclose(mean_face, pca.mean_))
print("Max |column mean| after centering:", np.abs(X_centered.mean(axis=0)).max())
print("Distance raw:       ", np.linalg.norm(X[0] - X[1]))
print("Distance centered:", np.linalg.norm(X_centered[0] - X_centered[1]))
idx = 0
lim = np.abs(X_centered[idx]).max()
```

```python
# ==================== FIGURE 2.2.1 ====================
# Original face, mean face, centered face

fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
axes[0].imshow(X[idx].reshape(64, 64), cmap="gray", vmin=0, vmax=1)
axes[0].set_title("Original face")
axes[1].imshow(mean_face.reshape(64, 64), cmap="gray", vmin=0, vmax=1)
axes[1].set_title("Mean face")
axes[2].imshow(X_centered[idx].reshape(64, 64), cmap="gray", vmin=-lim, vmax=lim)
axes[2].set_title("Centered face\n(gray = same as average)")
for ax in axes:
    ax.axis("off")
plt.tight_layout()
plt.show()
```

> **Figure 2.2.1.** *Original face, mean face, and centered face.* The mean face is blurry and symmetric because averaging cancels what is unique to each person and keeps only what faces share: the position of the eyes, nose, and mouth. In the centered face, gray means "same as the average," bright means "brighter than the average," and dark means "darker than the average." Centered values can be negative, so they no longer represent brightness directly. They represent how this face differs from the typical face.

Centering matters because without it, the direction of greatest variation would simply point toward the mean face itself, instead of describing how faces differ from one another. Centering also keeps the differences between faces unchanged: the distance between any two faces is the same before and after subtraction. Section 2.3 uses $\tilde{\mathbf{X}}$ to build the covariance matrix.

---

### 2.3 The Covariance Matrix

#### 2.3.1 Definition

The covariance matrix measures how pixels vary together across faces. For the centered data matrix $\tilde{\mathbf{X}}$ ($n \times d$, with $n = 400$ faces and $d = 4{,}096$ pixels):

$$\mathbf{C} = \frac{1}{n-1} \tilde{\mathbf{X}}^T \tilde{\mathbf{X}}$$

- Entry $C_{jk}$ is the covariance between pixel $j$ and pixel $k$. A large positive value means the two pixels tend to brighten and darken together.
- Diagonal entries $C_{jj}$ are the variances of individual pixels.
- $\mathbf{C}$ is a 4,096 × 4,096 matrix.

#### 2.3.2 Key Properties

1. **Symmetric** ($\mathbf{C} = \mathbf{C}^T$), since $C_{jk} = C_{kj}$. By the spectral theorem (Larson, 2017), its eigenvalues are real, and its eigenvectors are mutually orthogonal. This is why the eigenfaces will form an orthogonal basis.

2. **Positive semi-definite.** Every eigenvalue is $\geq 0$, which fits the fact that each eigenvalue will measure a variance.

#### 2.3.3 Hand Example

Using the centered "faces" from Section 2.2, (−2, −2), (0, 2), and (2, 0):

$$\mathbf{C} = \frac{1}{2} \begin{bmatrix} 8 & 4 \\ 4 & 8 \end{bmatrix} = \begin{bmatrix} 4 & 2 \\ 2 & 4 \end{bmatrix}$$

The off-diagonal 2 shows the two pixels move together. This example continues in Section 2.5.

#### 2.3.4 Computational Note

$\mathbf{C}$ has $4{,}096^2 \approx 16.8$ million entries, but its rank is at most $n - 1 = 399$, so at most 399 eigenvalues are nonzero. This allows a shortcut:

- If $\mathbf{v}$ is an eigenvector of the small 400 × 400 matrix $\tilde{\mathbf{X}}\tilde{\mathbf{X}}^T$ with eigenvalue $\lambda$, then $\tilde{\mathbf{X}}^T\mathbf{v}$ is an eigenvector of $\tilde{\mathbf{X}}^T\tilde{\mathbf{X}}$ with the same $\lambda$ (Turk & Pentland, 1991).
- In practice, scikit-learn avoids forming $\mathbf{C}$ and uses the SVD of $\tilde{\mathbf{X}}$, which gives the same result.

#### 2.3.5 Source Code and Visualization

**Source Code 2.3.1.** *Initialization, Heat Map Visualization and Covariance Construction*

```python
# ---------- 2.3.3 Hand example ----------
A = np.array([[4, 6], [6, 10], [8, 8]], dtype=float)
A_c = A - A.mean(axis=0)
C_A = A_c.T @ A_c / (len(A) - 1)
print("Hand example covariance:\n", C_A)     # [[4, 2], [2, 4]]

# ---------- 2.3.1 Covariance matrix ----------
C = X_centered.T @ X_centered / (n - 1)      # (4096, 4096)

# ---------- 2.3.2 Verify properties (quote outputs in report) ----------
print("C shape:", C.shape)
print("Symmetric:", np.allclose(C, C.T))
print("Matches np.cov:", np.allclose(C, np.cov(X.T), atol=1e-5))
print("Rank (<= 399):", np.linalg.matrix_rank(C))

# ---------- 2.3.4 Small-matrix shortcut check ----------
L = X_centered @ X_centered.T / (n - 1)      # (400, 400)
top_small = np.linalg.eigvalsh(L)[::-1][:5]
pca = PCA(n_components=5).fit(X)
print("Top 5 eigenvalues (400x400 trick):", top_small)
print("Top 5 eigenvalues (sklearn PCA):  ", pca.explained_variance_)
```

```python
# ==================== FIGURE 2.3.1 ====================
# Covariance matrix heatmap (4096 x 4096)
plt.figure(figsize=(6, 5))
plt.imshow(C, cmap="viridis")
plt.colorbar(label="Covariance")
plt.title("Covariance matrix of the face data")
plt.xlabel("Pixel index"); plt.ylabel("Pixel index")
plt.show()

# ==================== FIGURE 2.3.2 ====================
# Covariance of one pixel (left eye region) with all pixels
row, col = 17, 16
p = row * 64 + col
plt.figure(figsize=(5, 4.5))
plt.imshow(C[p].reshape(64, 64), cmap="viridis")
plt.scatter([col], [row], c="red", s=40, label="Chosen pixel")
plt.colorbar(label="Covariance")
plt.legend(loc="lower right")
plt.title("Covariance of one pixel with all pixels")
plt.axis("off")
plt.show()
```

> **Figure 2.3.1.** *Covariance matrix of the face data.* A 4,096 × 4,096 heatmap showing how every pixel co-varies with every other pixel.

> **Figure 2.3.2.** *Covariance of one pixel (left eye region) with all other pixels.* The bright spots around the eyes show that the chosen pixel's brightness is most correlated with the eye regions across all faces.

---

### 2.4 Eigenvectors, Eigenvalues, and Eigenfaces

#### 2.4.1 Definition

An eigenvector of $\mathbf{C}$ is a direction that $\mathbf{C}$ only stretches and never rotates. The eigenvalue is the stretch factor:

$$\mathbf{C}\mathbf{v} = \lambda\mathbf{v}$$

Eigenvalues come from the characteristic equation:

$$\det(\mathbf{C} - \lambda\mathbf{I}) = 0$$

For the covariance matrix, each eigenvector is a direction in pixel space. Its eigenvalue $\lambda$ is the variance of the faces along that direction. Sorting by eigenvalue from largest to smallest ranks the directions by how much they explain about how faces differ. The eigenvectors of the face covariance matrix, displayed as 64 × 64 images, are called **eigenfaces**.

#### 2.4.2 Hand Example

Using:

$$\mathbf{C} = \begin{bmatrix} 4 & 2 \\ 2 & 4 \end{bmatrix}$$

from Section 2.3:

$$\det(\mathbf{C} - \lambda\mathbf{I}) = (4 - \lambda)^2 - 4 = \lambda^2 - 8\lambda + 12 = (\lambda - 6)(\lambda - 2) = 0$$

so $\lambda_1 = 6$ and $\lambda_2 = 2$.

- For $\lambda_1 = 6$, $(\mathbf{C} - 6\mathbf{I})\mathbf{v} = 0$ reduces to $v_1 = v_2$, giving $\mathbf{u}_1 = (1, 1)/\sqrt{2}$.
- For $\lambda_2 = 2$, $(\mathbf{C} - 2\mathbf{I})\mathbf{v} = 0$ reduces to $v_1 = -v_2$, giving $\mathbf{u}_2 = (1, -1)/\sqrt{2}$.

Checks:

- $\mathbf{u}_1 \cdot \mathbf{u}_2 = 0$, so the eigenvectors are orthogonal, as the symmetry of $\mathbf{C}$ predicts.
- $\lambda_1 + \lambda_2 = 8 = \text{trace}(\mathbf{C})$, the total variance.
- The first direction captures $6/8 = 75\%$ of the variance.

> **Figure 2.4.1.** *The three centered points with the two eigenvector directions drawn.* The red arrow ($\mathbf{u}_1$, $\lambda = 6$) points along the direction of maximum spread; the blue arrow ($\mathbf{u}_2$, $\lambda = 2$) is perpendicular to it.

#### 2.4.3 Eigenfaces

For the face data, the shortcut from Section 2.3 gives the eigenvectors. Take the eigenvectors $\mathbf{v}$ of the 400 × 400 matrix $\tilde{\mathbf{X}}\tilde{\mathbf{X}}^T/(n-1)$, map each to $\tilde{\mathbf{X}}^T\mathbf{v}$, and normalize to unit length. The result matches the eigenvectors of the 4,096 × 4,096 matrix $\mathbf{C}$. Figure 2.4.2 shows the first 12 eigenfaces. The first ones capture broad patterns such as overall lighting and face shape. Later ones capture finer details around the eyes, mouth, and hairline.

> **Figure 2.4.2.** *The top 12 eigenfaces.* Displayed as 64 × 64 grayscale images with their corresponding eigenvalues. Eigenface #1 ($\lambda = 18.04$) captures the most variance (overall brightness/lighting), with each subsequent eigenface capturing progressively finer facial features.

#### 2.4.4 How Many Components Matter?

The fraction of variance kept by the top $k$ eigenfaces is:

$$\frac{\lambda_1 + \dots + \lambda_k}{\lambda_1 + \dots + \lambda_d}$$

Figure 2.4.3 plots the eigenvalues and this cumulative fraction. The eigenvalues drop quickly, so a small number of eigenfaces holds most of the variance. In this dataset, **k = 66** components keep 90% and **k = 123** keep 95%.

> **Figure 2.4.3.** *Eigenvalue (scree) plot and cumulative variance.* Left panel: scree plot showing the first 50 eigenvalues dropping sharply. Right panel: cumulative variance explained, with dashed lines at 90% (k = 66) and 95% (k = 123).

---

### 2.5 Projection and Reconstruction

#### 2.5.1 Projection

Let $\mathbf{u}_1, \dots, \mathbf{u}_k$ be the top $k$ eigenfaces. A face $\mathbf{x}$ is described by its weights, one dot product with each eigenface:

$$w_j = \mathbf{u}_j \cdot (\mathbf{x} - \boldsymbol{\mu}), \quad \text{for } j = 1, \dots, k$$

This is an orthogonal projection of the centered face onto the subspace spanned by the eigenfaces. The face is now represented by $k$ numbers instead of 4,096.

#### 2.5.2 Reconstruction

The face is rebuilt from the weights:

$$\hat{\mathbf{x}} = \boldsymbol{\mu} + w_1\mathbf{u}_1 + w_2\mathbf{u}_2 + \dots + w_k\mathbf{u}_k$$

In words, a face is the average face plus a weighted combination of eigenfaces.

#### 2.5.3 Hand Example

Use only $\mathbf{u}_1 = (1, 1)/\sqrt{2}$ ($k = 1$) on the three points from Section 2.2, where $\boldsymbol{\mu} = (6, 8)$:

| Original x | Centered | Weight $w_1$ | Reconstruction $\hat{\mathbf{x}}$ | Error |
|:---:|:---:|:---:|:---:|:---:|
| (4, 6) | (−2, −2) | $-2\sqrt{2}$ | (4, 6) | 0 |
| (6, 10) | (0, 2) | $\sqrt{2}$ | (7, 9) | $\sqrt{2}$ |
| (8, 8) | (2, 0) | $\sqrt{2}$ | (7, 9) | $\sqrt{2}$ |

The first point lies exactly on the $\mathbf{u}_1$ axis, so it is rebuilt perfectly. The other two lose their component along $\mathbf{u}_2$. The total squared error is $2 + 2 = 4$, which equals $(n - 1) \cdot \lambda_2 = 2 \cdot 2$. In general, **the variance lost equals the sum of the discarded eigenvalues**.

#### 2.5.4 Reconstruction of Faces

Figure 2.5.1 rebuilds one face with $k = 5$, 20, 50, and 100 eigenfaces. At $k = 5$, only the rough outline appears, and by $k = 50$ to 100, the face is recognizable and close to the original. Figure 2.5.2 plots the reconstruction error against $k$.

> **Figure 2.5.1.** *Reconstruction of one face at different k.* Five panels showing the original face alongside reconstructions at k = 5, 20, 50, and 100. Detail progressively sharpens as more eigenfaces are included.

> **Figure 2.5.2.** *Mean squared reconstruction error vs. k.* The error drops steeply for the first ~20 components, then diminishes more gradually. At k = 50, the MSE is already very low.

#### 2.5.5 Compression

Storing a face as $k$ weights instead of 4,096 pixels gives a compression ratio of $4{,}096 / k$. At $k = 50$, that is about **82 times smaller**. The mean face and the $k$ eigenfaces are stored once and shared by all faces.

> **Output:** `Compression ratio at k=50: 81.92`

---

## III. Conclusions

In conclusion of this report, the results showed that 400 face images can be described with far fewer numbers using linear algebra. Each 64 × 64 image was flattened into a vector in $\mathbb{R}^{4096}$, centered by subtracting the mean face, and used to build a covariance matrix. Its eigenvectors, the eigenfaces, point along the directions in which faces vary most. The eigenvalues, on the other hand, measure how much variance each direction carries. Due to the covariance matrix being symmetric, the eigenfaces are orthogonal to each other, so any face can be projected onto them and rebuilt as the mean face plus a weighted sum.

During the analysis, 66 eigenfaces kept 90% of the variance and 123 kept 95%. Reconstructions at $k = 50$ were already recognizable, which cuts storage per face from 4,096 values to 50, about 82 times smaller than the average. This ratio leaves out shared eigenfaces. Counting them, the whole dataset shrinks about 7 times to $k = 50$. The 2×2 hand example showed the same rule at a small scale, where the variance lost is equivalent to the eigenvalues discarded.

In spite of these conclusions drawn from the analysis, there are certain limitations to it. Upon experimentation, I noticed that eigenfaces are sensitive to lighting and pose, and I tested reconstruction on the same faces used to build them. Furthermore, the study could add the recognition step itself, compare it with SVD-based or deep-learning approaches, and look at the privacy concerns of face recognition.

---

## IV. References

- Duda, R. O., Hart, P. E., & Stork, D. G. (2001). *Pattern classification* (2nd ed.). John Wiley & Sons.

- Gonzalez, R. C., & Woods, R. E. (2018). *Digital image processing* (4th ed.). Pearson.

- Jolliffe, I. T., & Cadima, J. (2016). Principal component analysis: A review and recent developments. *Philosophical Transactions of the Royal Society A: Mathematical, Physical and Engineering Sciences*, 374(2065), Article 20150202. [https://doi.org/10.1098/rsta.2015.0202](https://doi.org/10.1098/rsta.2015.0202)

- Larson, R. (2017). *Elementary linear algebra* (8th ed.). Cengage Learning.

- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

- Samaria, F. S., & Harter, A. C. (1994). Parameterisation of a stochastic model for human face identification. In *Proceedings of the 2nd IEEE Workshop on Applications of Computer Vision* (pp. 138–142). IEEE. [https://doi.org/10.1109/ACV.1994.341300](https://doi.org/10.1109/ACV.1994.341300)

- Sirovich, L., & Kirby, M. (1987). Low-dimensional procedure for the characterization of human faces. *Journal of the Optical Society of America A*, 4(3), 519–524.

- Turk, M., & Pentland, A. (1991). Face recognition using eigenfaces. In *Proceedings of IEEE Computer Society Conference on Computer Vision and Pattern Recognition* (pp. 586–591). IEEE.
