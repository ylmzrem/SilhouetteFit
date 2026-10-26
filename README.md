# SilhouetteFit — Parametric Virtual Fitting Room & Garment Visualization Platform

**SilhouetteFit** is a parametric virtual fitting room and garment visualization web application that generates personalized 2D human silhouettes from real centimeter (cm) body measurements and deforms clothing items over the user's silhouette using **Thin-Plate Spline (TPS)** differential bending formulations.

The entire codebase, user interface, mathematical formulation, forms, notifications, error messages, and tests are structured **fully in English**.

---

## 🎯 Project Objective and Scientific Approach

Rather than relying on heavy, computationally prohibitive 3D mesh simulations, SilhouetteFit visualizes how garments drape according to individual body proportions in a **local, ultra-fast, and deterministic** manner.

> [!NOTE]
> **Scientific Scope and Disclaimer:**  
> SilhouetteFit is a research and visual reference MVP providing 2D geometric interpolation and landmark-driven mapping. It does not perform 3D physical cloth dynamics (such as fabric areal density, yarn tensile forces, or button/zipper mechanics) or guarantee bespoke tailoring sizing.

---

## 🏗️ Technology Stack

### 1. Backend (Computer Vision & REST API)
- **Python 3.10+** (Tested and fully compatible with Python 3.13)
- **FastAPI**: High-performance asynchronous REST API with automatic Swagger OpenAPI documentation (`/docs`)
- **NumPy & SciPy**: Matrix solver for Thin-Plate Spline equations using the 2D radial basis function $U(r) = r^2 \ln(r)$
- **OpenCV (`opencv-python`)**: Inverse warping (`cv2.remap`), bicubic interpolation, and morphological contour analysis
- **Pillow (PIL)**: Transparent (RGBA) image processing, dynamic asset synthesis, and Base64 encoding
- **pytest & httpx**: 21 automated unit and integration tests covering mathematical invariants and API contracts

### 2. Frontend (User Interface & Vector Graphics)
- **React 19 + TypeScript**: Type-safe reactive component architecture
- **Vite**: Ultra-fast build tool and local development server
- **Parametric SVG**: Dynamic body contours and interactive measurement guide lines driven by Cubic Bézier curves
- **Modern Vanilla CSS Design System**: Warm neutral palette, indigo accents, glassmorphism, and responsive panel layouts
- **Lucide React**: Clean, modern iconography

---

## 📐 Mathematical and Algorithmic Foundation

### 1. Parametric Silhouette Generation (From 3D Circumferences to 2D Projections)
Tape-measured chest, waist, and hip circumferences ($C$) are mapped to 2D frontal projection widths ($W$) by accounting for the elliptical cross-sectional depth-to-width ratio ($r = D/W$):

$$\begin{aligned}
W_{\text{chest}} &\approx \frac{C_{\text{chest}}}{2.82} \\
W_{\text{waist}} &\approx \frac{C_{\text{waist}}}{3.08} \quad \text{(Waist section is more circular)} \\
W_{\text{hip}} &\approx \frac{C_{\text{hip}}}{2.78} \quad \text{(Pelvic structure is horizontally broader)} \\
W_{\text{shoulder}} &= \text{Biacromial Shoulder Width (direct cm diameter)}
\end{aligned}$$

Computed landmark points are mapped onto an $800 \times 1000$ reference coordinate canvas. The adult figure uses a 7.5-head proportion, a relaxed A-pose, and rounded Bézier contours with volume around joints. Entered circumferences determine torso widths without exaggerated waist or hip styling. Both the SVG preview and PNG fitting result use the same paths from `backend/app/vision/body_geometry.py`. Measurement guides are hidden initially and can be toggled on.

Torso lengths that would produce implausible vertical ordering are bounded to 24–38% of the displayed height. This keeps independently entered extreme measurements from inverting the legs; the silhouette remains a geometric approximation.

### 2. Thin-Plate Spline (TPS)
TPS is based on the physical principle of **minimum bending energy** required to deform an infinite thin metal plate through $N$ landmark constraints:

$$E_{\text{bending}} = \iint_{\mathbb{R}^2} \left[ \left(\frac{\partial^2 f}{\partial x^2}\right)^2 + 2\left(\frac{\partial^2 f}{\partial x \partial y}\right)^2 + \left(\frac{\partial^2 f}{\partial y^2}\right)^2 \right] dx \, dy$$

Radial Basis Function (RBF):
$$U(r) = \begin{cases} r^2 \ln(r), & r > 0 \\ 0, & r \le 0 \end{cases}$$

An $(N+3) \times (N+3)$ block linear system is constructed:
$$\begin{bmatrix} K + \lambda I & P \\ P^T & 0_{3 \times 3} \end{bmatrix} \begin{bmatrix} W \\ A \end{bmatrix} = \begin{bmatrix} Q \\ 0_{3 \times 2} \end{bmatrix}$$

Here, $\lambda = 10^{-4}$ is the Tikhonov regularization parameter, preventing matrix singularities when points are collinear or tightly grouped.

### 3. Inverse Warping and Alpha Compositing
Because forward warping can produce holes and pixel gaps, **inverse warping** is employed: for every destination canvas coordinate $(u, v)$, its source image coordinate $f^{-1}(u, v)$ is calculated and resampled with `cv2.remap` using bicubic interpolation. The garment is then composited onto the silhouette via the **Porter-Duff Over** operator with boundary anti-aliasing and subtle contact drop shadows.

---

## 📁 Project File Structure

```
capstone SilhouetteFit/
├── start.bat                      # Windows one-click launcher script
├── .gitignore                     # Git ignore rules
├── README.md                      # Comprehensive project documentation
│
├── backend/                       # Python FastAPI Backend
│   ├── app/
│   │   ├── api/
│   │   │   └── routes.py          # /api/health, /api/silhouette, /api/garments, /api/try-on
│   │   ├── models/
│   │   │   └── schemas.py         # Pydantic v2 data models and validators
│   │   ├── services/
│   │   │   ├── silhouette_service.py # 2D silhouette generation & SVG geometry
│   │   │   ├── tps_service.py     # Virtual try-on coordination service
│   │   │   └── garment_service.py # Garment catalog & custom upload handler
│   │   └── vision/
│   │       ├── tps.py             # Thin-Plate Spline solver & inverse warping
│   │       ├── control_points.py  # Landmark point estimator and matcher
│   │       └── compositing.py     # Alpha blending, shadows, and base64 encoders
│   ├── assets/
│   │   └── garments/              # Transparent PNG garments and catalog.json
│   ├── tests/                     # Automated pytest suite
│   │   ├── test_measurements.py   # Measurement validation and bounds tests
│   │   ├── test_silhouette.py     # Silhouette and proportion scaling tests
│   │   ├── test_tps.py            # TPS mathematical invariant tests
│   │   ├── test_garment.py        # Catalog loading and landmark matching tests
│   │   └── test_api.py            # API endpoint integration tests
│   ├── create_demo_garments.py    # Sample garment synthesis script
│   ├── requirements.txt           # Python dependencies
│   └── main.py                    # FastAPI entrypoint and CORS configuration
│
└── frontend/                      # React + TypeScript + Vite Frontend
    ├── src/
    │   ├── components/
    │   │   ├── Header.tsx         # Logo, navigation tabs, and server status badge
    │   │   ├── Footer.tsx         # Scientific disclaimer and footer credits
    │   │   ├── HeroSection.tsx    # Landing page and "Launch Virtual Fitting" CTA
    │   │   ├── MeasurementForm.tsx# Centimeter slider form and sizing presets
    │   │   ├── SilhouetteViewer.tsx# Live SVG silhouette and anatomical guides
    │   │   ├── GarmentGallery.tsx # Garment collection and custom image upload
    │   │   ├── FittingRoom.tsx    # Virtual fitting, side-by-side view, and PNG export
    │   │   └── TechnicalInfo.tsx  # Mathematical formulations and architecture report
    │   ├── services/
    │   │   └── api.ts             # Backend REST client
    │   ├── styles/
    │   │   └── index.css          # Vanilla CSS design system
    │   ├── types/
    │   │   └── index.ts           # TypeScript interfaces and types
    │   ├── App.tsx                # Main application and state management
    │   └── main.tsx               # React entry point
    ├── index.html                 # SEO metadata and page title
    ├── package.json               # Frontend dependencies
    ├── tsconfig.json              # TypeScript configuration
    └── vite.config.ts             # Vite configuration
```

---

## 🚀 Windows Setup and Execution Guide

### Prerequisites
- **Python**: 3.10 or higher (`python --version`)
- **Node.js**: v18 or higher (`node --version`) and npm

### Step 1: Install Dependencies

#### Backend Dependencies:
In your command terminal (CMD or PowerShell), navigate to the project directory:
```bash
pip install -r backend/requirements.txt
```
*(Required packages: `fastapi`, `uvicorn`, `opencv-python`, `numpy`, `scipy`, `pillow`, `pydantic`, `python-multipart`, `pytest`, `httpx`)*

#### Frontend Dependencies:
```bash
cd frontend
npm install
cd ..
```

---

### Step 2: Start the Application

#### Option A: One-Click Launcher (Recommended)
Double-click `start.bat` in the project root:
```cmd
start.bat
```
This script launches both the FastAPI backend (Port 8000) and the Vite frontend (Port 5173) in separate windows and automatically opens your default browser.

#### Option B: Manual Execution

1. **Terminal 1 (Backend):**
   ```powershell
   cd backend
   $env:PYTHONPATH='.'
   python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
   ```
   *Backend address: `http://127.0.0.1:8000`*  
   *Swagger API Documentation: `http://127.0.0.1:8000/docs`*

2. **Terminal 2 (Frontend):**
   ```powershell
   cd frontend
   npm run dev -- --host 127.0.0.1 --port 5173
   ```
   *Frontend address: `http://127.0.0.1:5173`*

---

## 🧪 Running Automated Tests

### 1. Backend Tests (pytest)
Run the test suite from the project root:
```powershell
$env:PYTHONPATH='backend'; python -m pytest backend/tests -v
```

**Test Coverage:**
- `test_api.py`: System health check, root route, silhouette API, 422 validation, garment listing, and TPS try-on integration (**6 tests PASSED**)
- `test_garment.py`: Catalog loading, landmark point estimation from image, silhouette landmark mapping (**3 tests PASSED**)
- `test_measurements.py`: Default and custom measurement validations, height/chest bounds checks, style validations (**5 tests PASSED**)
- `test_silhouette.py`: Anatomical landmark generation, height and chest proportional scaling, SVG synthesis (**3 tests PASSED**)
- `test_tps.py`: $U(r)$ radial basis function, identity mapping, affine translation, inverse warping, and RGBA output (**4 tests PASSED**)

> **Result:** **21 passed in ~0.85s (100% Success)**

### 2. Frontend Build and TypeScript Verification
```powershell
cd frontend
npm run build
```
> **Result:** **0 errors, 1931 modules compiled successfully**

---

## 💡 Troubleshooting

1. **"Unable to connect to server" Notification:**
   - Verify that the FastAPI backend is running: visiting `http://127.0.0.1:8000/api/health` should return `{"status": "ok"}`.
2. **Garment Upload Issues:**
   - Ensure your uploaded file is in PNG, JPEG, or WebP format and under 10 MB. Transparent PNG images provide the highest visual fidelity.
3. **Port Conflicts (If Port 8000 or 5173 is occupied):**
   - For backend: `python -m uvicorn main:app --port 8001`
   - For frontend: `npm run dev -- --port 5174`

---

## 📄 License
This project is open-source and developed for virtual fitting and computer vision educational and research exploration.
