"""demo_eigenfaces.py

Academic/Editorial interactive companion for Eigenfaces via Dual-Covariance PCA.
Theme: Clean, minimalist Dark Mode (GitHub/VS Code dark editorial aesthetic).
State Synchronization: Sliders, presets, metric cards, titles, and plot vertical rules
are bound directly to persistent session state keys with zero desynchronization.

Run command:
    python3 -m streamlit run demo_eigenfaces.py
"""

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

# Configure page: centered editorial column
st.set_page_config(
    page_title="Eigenfaces & Dual-Covariance PCA",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Initialize persistent widget state variables
if "rank_k" not in st.session_state:
    st.session_state["rank_k"] = 5
if "misalign_shift" not in st.session_state:
    st.session_state["misalign_shift"] = False
if "test_idx" not in st.session_state:
    st.session_state["test_idx"] = 0

# ---------------------------------------------------------------------------
# Minimalist Academic Dark Theme Styling (High Contrast, Zero Dark-on-Dark Text)
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Dark mode background and typography */
    html, body, [data-testid="stAppViewContainer"], .main {
        background-color: #0E1117 !important;
        color: #F3F4F6 !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;
    }

    /* Hide extraneous Streamlit elements but keep header for Deploy button */
    [data-testid="stSidebar"] { display: none !important; }
    #MainMenu, footer { visibility: hidden !important; }

    /* Editorial centered column */
    .block-container {
        padding-top: 2.25rem !important;
        padding-bottom: 4rem !important;
        max-width: 900px !important;
    }

    /* Headings */
    h1.paper-title {
        font-size: 1.85rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.025em !important;
        color: #F9FAFB !important;
        margin-bottom: 0.35rem !important;
        line-height: 1.25 !important;
    }

    p.paper-subtitle {
        font-size: 0.96rem !important;
        color: #9CA3AF !important;
        line-height: 1.5 !important;
        margin-bottom: 2rem !important;
    }

    h2.section-heading {
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        letter-spacing: -0.01em !important;
        color: #F3F4F6 !important;
        margin-top: 2.25rem !important;
        margin-bottom: 0.85rem !important;
        border-bottom: 1px solid #262C36 !important;
        padding-bottom: 0.45rem !important;
    }

    /* High-contrast widget labels */
    label[data-testid="stWidgetLabel"] p,
    label[data-testid="stWidgetLabel"] span {
        font-size: 0.90rem !important;
        font-weight: 600 !important;
        color: #E5E7EB !important;
    }

    /* Slider values & labels */
    [data-testid="stSlider"] div, [data-testid="stSlider"] span {
        color: #E5E7EB !important;
    }

    /* Checkbox label */
    [data-testid="stCheckbox"] label span {
        font-size: 0.90rem !important;
        font-weight: 500 !important;
        color: #E5E7EB !important;
    }

    /* Flat minimalist dark buttons */
    div.stButton > button {
        background-color: #161B22 !important;
        color: #E5E7EB !important;
        border: 1px solid #262C36 !important;
        border-radius: 4px !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        padding: 5px 12px !important;
        box-shadow: none !important;
        transition: all 0.15s ease-in-out !important;
    }
    div.stButton > button:hover {
        background-color: #1F242C !important;
        border-color: #60A5FA !important;
        color: #FFFFFF !important;
    }

    /* Selectbox dropdown */
    div[data-baseweb="select"] > div {
        background-color: #161B22 !important;
        border-color: #262C36 !important;
        color: #F3F4F6 !important;
        border-radius: 4px !important;
        font-size: 0.88rem !important;
    }

    /* Borderless inline metric statistics */
    .metric-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        padding: 1.25rem 0.5rem;
        border-top: 1px solid #262C36;
        border-bottom: 1px solid #262C36;
        margin: 1.5rem 0;
        background-color: #161B22;
        border-radius: 6px;
    }
    .metric-cell {
        flex: 1;
        text-align: center;
    }
    .metric-cell:not(:last-child) {
        border-right: 1px solid #262C36;
    }
    .metric-number {
        font-size: 1.35rem;
        font-weight: 600;
        color: #F9FAFB;
        font-variant-numeric: tabular-nums;
        line-height: 1.1;
    }
    .metric-name {
        font-size: 0.72rem;
        color: #9CA3AF;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 5px;
        font-weight: 500;
    }

    /* Editorial observation panels */
    .editorial-note {
        padding: 0.80rem 1.1rem;
        margin: 1.25rem 0 0 0;
        border-left: 3px solid #60A5FA;
        background-color: #161B22;
        font-size: 0.88rem;
        line-height: 1.55;
        color: #D1D5DB;
        border-radius: 0 4px 4px 0;
    }
    .editorial-alert {
        padding: 0.80rem 1.1rem;
        margin: 1.25rem 0 0 0;
        border-left: 3px solid #F87171;
        background-color: #1E1719;
        font-size: 0.88rem;
        line-height: 1.55;
        color: #FCA5A5;
        border-radius: 0 4px 4px 0;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Synthetic Face Generator (seed=42)
# ---------------------------------------------------------------------------
@st.cache_data
def make_synthetic_faces(n_samples: int = 60, size: int = 64, seed: int = 42):
    """
    Parametric morphological generator creating distinct facial geometry:
    - Craniofacial ratio & head width
    - Interpupillary distance & vertical orbital placement
    - Nose bridge elongation and nasal width
    - Mouth width, vertical placement, and aperture
    - Global directional illumination gradients
    """
    rng = np.random.default_rng(seed)
    xs = np.linspace(-1.0, 1.0, size)
    X, Y = np.meshgrid(xs, xs)

    faces = np.zeros((n_samples, size, size), dtype=np.float64)

    for i in range(n_samples):
        # Head contour & aspect ratio
        head_sx = rng.uniform(0.46, 0.64)
        head_sy = rng.uniform(0.68, 0.84)
        head_amp = rng.uniform(0.55, 0.70)
        face_contour = head_amp * np.exp(-((X ** 2) / (2.0 * head_sx ** 2) + (Y ** 2) / (2.0 * head_sy ** 2)))

        # Eye positions and geometry
        eye_y = rng.uniform(-0.28, -0.16)
        eye_sep = rng.uniform(0.28, 0.42)
        eye_sx = rng.uniform(0.08, 0.15)
        eye_sy = rng.uniform(0.06, 0.10)
        eye_amp = rng.uniform(0.65, 0.95)

        eye_left = eye_amp * np.exp(-(((X + eye_sep) ** 2) / (2.0 * eye_sx ** 2) + ((Y - eye_y) ** 2) / (2.0 * eye_sy ** 2)))
        eye_right = eye_amp * np.exp(-(((X - eye_sep) ** 2) / (2.0 * eye_sx ** 2) + ((Y - eye_y) ** 2) / (2.0 * eye_sy ** 2)))

        # Eyebrows
        brow_y = eye_y - rng.uniform(0.10, 0.16)
        brow_amp = rng.uniform(0.25, 0.50)
        brow_left = brow_amp * np.exp(-(((X + eye_sep) ** 2) / (2.0 * (eye_sx * 1.3) ** 2) + ((Y - brow_y) ** 2) / (2.0 * 0.035 ** 2)))
        brow_right = brow_amp * np.exp(-(((X - eye_sep) ** 2) / (2.0 * (eye_sx * 1.3) ** 2) + ((Y - brow_y) ** 2) / (2.0 * 0.035 ** 2)))

        # Nose bridge & tip
        nose_y = rng.uniform(0.04, 0.14)
        nose_len = rng.uniform(0.14, 0.24)
        nose_w = rng.uniform(0.07, 0.12)
        nose_amp = rng.uniform(0.35, 0.65)
        nose = nose_amp * np.exp(-((X ** 2) / (2.0 * nose_w ** 2) + ((Y - nose_y) ** 2) / (2.0 * nose_len ** 2)))

        # Mouth
        mouth_y = rng.uniform(0.38, 0.52)
        mouth_w = rng.uniform(0.18, 0.35)
        mouth_h = rng.uniform(0.06, 0.12)
        mouth_amp = rng.uniform(0.45, 0.75)
        mouth = mouth_amp * np.exp(-((X ** 2) / (2.0 * mouth_w ** 2) + ((Y - mouth_y) ** 2) / (2.0 * mouth_h ** 2)))

        # Directional shading gradient
        light_x = rng.uniform(-0.35, 0.35)
        light_y = rng.uniform(-0.25, 0.25)
        illumination = 1.0 + (light_x * X) + (light_y * Y)

        # Micro-texture noise
        noise = rng.normal(0.0, 0.015, size=(size, size))

        f = (face_contour + eye_left + eye_right + brow_left + brow_right + nose + mouth) * illumination + noise
        
        # Individual normalization to [0, 1]
        f_min, f_max = f.min(), f.max()
        faces[i] = (f - f_min) / (f_max - f_min + 1e-12)

    X_flat = faces.reshape(n_samples, -1)
    return X_flat[:50], X_flat[50:]


# ---------------------------------------------------------------------------
# Dual-Covariance PCA
# ---------------------------------------------------------------------------
@st.cache_data
def compute_pca(X_train: np.ndarray):
    """
    Computes PCA via the snapshot/dual method:
    A = X - mean
    L = (A @ A.T) / M
    U = A.T @ eigvecs_L
    """
    M, N = X_train.shape
    mean_face = np.mean(X_train, axis=0)
    A = X_train - mean_face

    # Dual covariance
    L = (A @ A.T) / float(M)
    eigvals, eigvecs_L = np.linalg.eigh(L)

    # Sort descending
    sort_idx = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[sort_idx], 0.0)
    eigvecs_L = eigvecs_L[:, sort_idx]

    # Map to pixel domain
    U = A.T @ eigvecs_L

    # Orthonormalize columns
    norms = np.linalg.norm(U, axis=0, keepdims=True)
    norms[norms == 0.0] = 1.0
    U = U / norms

    return mean_face, U, eigvals


# Precompute dataset and PCA
X_train, X_test = make_synthetic_faces(n_samples=60, size=64, seed=42)
mean_face, U, eigvals = compute_pca(X_train)
M_train, N_features = X_train.shape
n_test = len(X_test)

# Cumulative explained variance
total_var = np.sum(eigvals)
cum_var_curve = (np.cumsum(eigvals) / (total_var + 1e-12)) * 100.0

# Precompute benchmark test set MSE curve
all_ks = np.arange(1, M_train + 1)
test_diff = X_test - mean_face
test_proj = test_diff @ U
mean_test_mse_curve = np.zeros(M_train)

for idx_k, k_val in enumerate(all_ks):
    recon_test_k = mean_face + test_proj[:, :k_val] @ U[:, :k_val].T
    mean_test_mse_curve[idx_k] = np.mean((X_test - recon_test_k) ** 2)

# Milestone rank for 90% variance
k_90_idx = np.where(cum_var_curve >= 90.0)[0]
k_90 = int(all_ks[k_90_idx[0]]) if len(k_90_idx) > 0 else M_train


# ---------------------------------------------------------------------------
# Editorial Title & Header
# ---------------------------------------------------------------------------
st.markdown('<h1 class="paper-title">Eigenfaces: Dual-Covariance PCA Decomposition</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="paper-subtitle">'
    'An interactive visual inspection of low-rank facial manifold reconstruction, '
    'subspace energy compaction, and translational alignment sensitivity.'
    '</p>',
    unsafe_allow_html=True
)


# ---------------------------------------------------------------------------
# Section 1: Mean Face & Eigenfaces
# ---------------------------------------------------------------------------
st.markdown('<h2 class="section-heading">1. Mean Vector and Orthonormal Basis (Eigenfaces 1–6)</h2>', unsafe_allow_html=True)

fig_p1, axes_p1 = plt.subplots(1, 7, figsize=(13, 2.2), facecolor="#0E1117")
for ax in axes_p1:
    ax.set_facecolor("#0E1117")
    ax.axis("off")

# Mean Face
axes_p1[0].imshow(mean_face.reshape(64, 64), cmap="gray", vmin=0, vmax=1)
axes_p1[0].set_title(r"Mean $\Psi$", fontsize=10, pad=5, color="#F3F4F6", fontweight="500")

# Top 6 Eigenfaces
for i in range(6):
    ef = U[:, i]
    ef_norm = (ef - ef.min()) / (ef.max() - ef.min() + 1e-12)
    axes_p1[i + 1].imshow(ef_norm.reshape(64, 64), cmap="gray", vmin=0, vmax=1)
    axes_p1[i + 1].set_title(f"$u_{{{i+1}}}$", fontsize=10, pad=5, color="#F3F4F6", fontweight="500")

plt.tight_layout(pad=0.3)
st.pyplot(fig_p1, use_container_width=True)
plt.close(fig_p1)


# ---------------------------------------------------------------------------
# Section 2: Controls & Live Reconstruction
# ---------------------------------------------------------------------------
st.markdown('<h2 class="section-heading">2. Low-Rank Subspace Reconstruction</h2>', unsafe_allow_html=True)

# Preset helper functions: directly updates state before widget instantiation
def apply_preset_aligned():
    st.session_state["rank_k"] = 1
    st.session_state["misalign_shift"] = False

def apply_preset_shifted():
    st.session_state["rank_k"] = 5
    st.session_state["misalign_shift"] = True

# Minimalist preset buttons
btn_col1, btn_col2, _ = st.columns([1.6, 1.8, 3.2])
with btn_col1:
    st.button("Preset: k=1 (Aligned)", on_click=apply_preset_aligned, use_container_width=True)
with btn_col2:
    st.button("Preset: k=5 + Shift (+4px)", on_click=apply_preset_shifted, use_container_width=True)

# Main interactive controls
ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.3, 2.0, 1.4])

with ctrl_col1:
    test_idx = st.selectbox(
        "Test Sample",
        options=list(range(n_test)),
        format_func=lambda idx: f"Face #{idx + 1}",
        key="test_idx"
    )

with ctrl_col2:
    # Bound directly to st.session_state["rank_k"]
    k_slider_val = st.slider(
        f"Subspace Rank k (1 to {M_train})",
        min_value=1,
        max_value=int(M_train),
        step=1,
        key="rank_k"
    )

with ctrl_col3:
    st.write("")
    st.write("")
    is_shifted = st.checkbox("Misalign face (+4px)", key="misalign_shift")

# Single unified source of truth for rank k across all displays
k = int(st.session_state["rank_k"])

# Prepare selected sample
selected_sample = X_test[test_idx].copy()
shift_annotation = ""

if is_shifted:
    img_orig = selected_sample.reshape(64, 64)
    img_trans = np.zeros_like(img_orig)
    img_trans[4:, 4:] = img_orig[:-4, :-4]
    selected_sample = img_trans.ravel()
    shift_annotation = " (Shifted +4px)"

# Project and reconstruct using unified k
U_k = U[:, :k]
face_diff = selected_sample - mean_face
projection_weights = U_k.T @ face_diff
recon_sample = mean_face + (U_k @ projection_weights)

# Dynamic error heatmap calculation
abs_err_2d = np.abs(selected_sample.reshape(64, 64) - recon_sample.reshape(64, 64))
vmax_err = max(float(np.max(abs_err_2d)), 1e-4)

# Quantitative metrics derived from unified k
sample_mse = float(np.mean((selected_sample - recon_sample) ** 2))
mean_test_mse = float(mean_test_mse_curve[k - 1])
active_cum_var = float(cum_var_curve[k - 1])

# Plot reconstruction panel
fig_p2, axes_p2 = plt.subplots(1, 3, figsize=(10, 3.3), facecolor="#0E1117")
for ax in axes_p2:
    ax.set_facecolor("#0E1117")
    ax.set_xticks([])
    ax.set_yticks([])

axes_p2[0].imshow(selected_sample.reshape(64, 64), cmap="gray", vmin=0, vmax=1)
axes_p2[0].set_title(f"Input Face #{test_idx + 1}{shift_annotation}", fontsize=10, pad=6, color="#F3F4F6", fontweight="500")

axes_p2[1].imshow(recon_sample.reshape(64, 64), cmap="gray", vmin=0, vmax=1)
axes_p2[1].set_title(f"Reconstruction (k={k})", fontsize=10, pad=6, color="#F3F4F6", fontweight="500")

im_err = axes_p2[2].imshow(abs_err_2d, cmap="magma", vmin=0.0, vmax=vmax_err)
axes_p2[2].set_title(f"Absolute Error [0.0000, {vmax_err:.4f}]", fontsize=10, pad=6, color="#F3F4F6", fontweight="500")
cbar = fig_p2.colorbar(im_err, ax=axes_p2[2], fraction=0.046, pad=0.04)
cbar.ax.tick_params(labelsize=8, colors="#9CA3AF")
cbar.outline.set_edgecolor("#262C36")

plt.tight_layout(pad=1.0)
st.pyplot(fig_p2, use_container_width=True)
plt.close(fig_p2)

# Borderless inline metric statistics in dark container using unified k
st.markdown(f"""
<div class="metric-row">
    <div class="metric-cell">
        <div class="metric-number">{k} <span style="font-size:0.85rem;color:#9CA3AF;font-weight:400;">/ {M_train}</span></div>
        <div class="metric-name">Active Rank (k)</div>
    </div>
    <div class="metric-cell">
        <div class="metric-number">{active_cum_var:.1f}%</div>
        <div class="metric-name">Cum. Variance</div>
    </div>
    <div class="metric-cell">
        <div class="metric-number">{sample_mse:.5f}</div>
        <div class="metric-name">Selected Face MSE</div>
    </div>
    <div class="metric-cell">
        <div class="metric-number">{mean_test_mse:.5f}</div>
        <div class="metric-name">Mean Test MSE</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Section 3: Variance Compaction & Reconstruction MSE
# ---------------------------------------------------------------------------
st.markdown('<h2 class="section-heading">3. Subspace Compaction and Reconstruction Error</h2>', unsafe_allow_html=True)

# Compute individual sample curve
sample_curve = np.zeros(M_train)
for idx_k, k_val in enumerate(all_ks):
    u_sub = U[:, :k_val]
    r_sub = mean_face + u_sub @ (u_sub.T @ (selected_sample - mean_face))
    sample_curve[idx_k] = np.mean((selected_sample - r_sub) ** 2)

fig_p3, (ax_var, ax_mse) = plt.subplots(1, 2, figsize=(10, 3.4), facecolor="#0E1117")

# Styling helper for academic dark plots
for ax in (ax_var, ax_mse):
    ax.set_facecolor("#161B22")
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color("#262C36")
    ax.spines['bottom'].set_color("#262C36")
    ax.tick_params(colors="#9CA3AF", labelsize=8)
    ax.grid(True, linestyle="--", linewidth=0.5, color="#262C36")

# Plot 3A: Cumulative Variance
ax_var.plot(all_ks, cum_var_curve, color="#60A5FA", lw=2, label="Cumulative Variance (%)")
ax_var.axvline(k, color="#9CA3AF", linestyle="--", lw=1.0)
ax_var.plot(k, active_cum_var, "o", color="#60A5FA", markersize=5)
ax_var.set_title("Energy Compaction vs. Rank k", fontsize=10, pad=10, color="#F3F4F6", fontweight="600")
ax_var.set_xlabel("Rank k", fontsize=8.5, color="#9CA3AF")
ax_var.set_ylabel("Variance Explained (%)", fontsize=8.5, color="#9CA3AF")
ax_var.set_ylim([0, 105])
leg_var = ax_var.legend(fontsize=8, loc="lower right", frameon=False)
for text in leg_var.get_texts():
    text.set_color("#E5E7EB")

# Plot 3B: Reconstruction MSE vs Rank k
ax_mse.plot(all_ks, mean_test_mse_curve, color="#34D399", lw=2, label="Mean Test MSE (10 faces)")
if is_shifted:
    ax_mse.plot(all_ks, sample_curve, color="#F87171", lw=1.8, linestyle="-.", label="Shifted Face MSE (Stress test)")
else:
    ax_mse.plot(all_ks, sample_curve, color="#9CA3AF", lw=1.2, linestyle=":", label="Selected Face MSE")

ax_mse.axvline(k, color="#9CA3AF", linestyle="--", lw=1.0)
ax_mse.plot(k, sample_mse, "o", color="#F87171" if is_shifted else "#34D399", markersize=5)
ax_mse.set_title("Reconstruction MSE vs. Rank k", fontsize=10, pad=10, color="#F3F4F6", fontweight="600")
ax_mse.set_xlabel("Rank k", fontsize=8.5, color="#9CA3AF")
ax_mse.set_ylabel("Mean Squared Error", fontsize=8.5, color="#9CA3AF")
leg_mse = ax_mse.legend(fontsize=8, loc="upper right", frameon=False)
for text in leg_mse.get_texts():
    text.set_color("#E5E7EB")

plt.tight_layout()
st.pyplot(fig_p3, use_container_width=True)
plt.close(fig_p3)

# Minimalist Editorial Summary Paragraph using unified k
if is_shifted:
    st.markdown(
        f'<div class="editorial-alert">'
        f'<strong>Sensitivity to Translational Shift:</strong> '
        f'With a (+4, +4) pixel spatial translation, the selected sample MSE is <strong>{sample_mse:.5f}</strong> '
        f'(compared to the aligned benchmark mean of <strong>{mean_test_mse:.5f}</strong> at k={k}). '
        f'Because PCA models pixel-to-pixel coordinate correlations, rigid spatial translations cannot be recovered '
        f'by increasing linear subspace rank k.'
        f'</div>',
        unsafe_allow_html=True
    )
else:
    st.markdown(
        f'<div class="editorial-note">'
        f'<strong>Subspace Convergence:</strong> '
        f'At rank k={k}, the eigenspace captures <strong>{active_cum_var:.1f}%</strong> of total variance '
        f'with an average test reconstruction MSE of <strong>{mean_test_mse:.5f}</strong> across the 10 held-out faces. '
        f'Ninety percent energy compaction is achieved at rank k={k_90}.'
        f'</div>',
        unsafe_allow_html=True
    )
