# Eigenfaces and Dual-Covariance PCA Visualizer

An interactive academic tool for low-rank facial manifold reconstruction, subspace energy compaction, and alignment sensitivity analysis using Principal Component Analysis (PCA).

Live Demonstration:
https://wheyyydant-prism-facial-recog-frontend-demo-eigenfaces-qvry5y.streamlit.app/

## Overview

The standard formulation of Principal Component Analysis on image data operates on high-dimensional vectors. For an image of size 64x64 pixels, each face is represented as a vector in R^4096. Calculating the sample covariance matrix directly would require computing an N by N matrix (4096 by 4096), which demands significant computational resources.

This project implements the dual-covariance method (also known as the snapshot method or Sirovich-Kirby technique) where M << N (50 training faces vs 4096 pixels). Instead of computing the full spatial covariance, we solve an M by M eigenvalue problem:

    L = (A @ A.T) / M

where A is the centered data matrix of shape (M, N). The resulting eigenvectors v_i are mapped back into the pixel domain:

    u_i = (A.T @ v_i) / ||A.T @ v_i||

yielding orthonormal basis vectors known as Eigenfaces.

## Key Features

1. Orthonormal Basis Visualization:
Displays the empirical mean face and the top 6 principal eigenfaces with independent contrast normalization for visual clarity.

2. Interactive Low-Rank Reconstruction:
Reconstructs any of the 10 held-out test faces at rank k chosen via continuous slider. Shows input image, reconstruction, and a pixel-level absolute error heatmap with dynamic scaling.

3. Spatial Misalignment Stress Test:
Applies a rigid translation (+4, +4 pixels) to evaluate the spatial sensitivity of linear subspace projections. Demonstrates that linear PCA cannot compensate for translational misalignment without spatial invariant front-ends.

4. Energy Compaction and Monotonic Error Curves:
Plots cumulative explained variance alongside benchmark test-set Mean Squared Error across all ranks k from 1 to 50.

5. Editorial Academic Theme:
Clean dark mode interface with high-contrast typography, borderless metric readouts, and zero decorative elements.

## Mathematical Formulation

1. Mean Center:
   Psi = (1 / M) * sum(Gamma_i)
   A_i = Gamma_i - Psi

2. Dual Covariance Matrix:
   L = (1 / M) * (A @ A.T)
   L * v_i = lambda_i * v_i

3. Pixel-Domain Basis Vectors:
   u_i = (A.T @ v_i) / norm(A.T @ v_i)

4. Subspace Projection and Reconstruction:
   omega_k = U_k.T @ (Gamma - Psi)
   Gamma_hat_k = Psi + U_k @ omega_k

5. Reconstruction Error:
   MSE(k) = (1 / N) * ||Gamma - Gamma_hat_k||^2

## Project Structure

demo_eigenfaces.py
Interactive Streamlit application containing the complete pipeline and dark mode UI.

frontend_demo_eigenfaces.py
Mirror of the main demonstration script.

requirements.txt
Minimal dependency list for local execution and Streamlit Community Cloud deployment.

prism_2026_research_paper_eigenfaces_low_rank_reconstruction.tex
LaTeX source of the accompanying academic research paper.

## Installation and Local Execution

Prerequisites:
Python 3.8 or higher.

Install dependencies:
pip install -r requirements.txt

Run the web application:
streamlit run demo_eigenfaces.py

The application will launch in your default web browser at http://localhost:8501.

## Deployment on Streamlit Community Cloud

1. Fork or push this repository to GitHub.
2. Sign in to Streamlit Community Cloud (https://share.streamlit.io).
3. Click New App and select this repository.
4. Set Main file path to demo_eigenfaces.py.
5. Click Deploy.
