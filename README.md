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
- **pytest & httpx**: Automated unit and integration tests covering mathematical invariants, size recommendation, background removal and API contracts

### 2. Frontend (User Interface & Vector Graphics)
- **React 19 + TypeScript**: Type-safe reactive component architecture
- **Vite**: Ultra-fast build tool and local development server
- **Parametric SVG**: Dynamic body contours and interactive measurement guide lines driven by Cubic Bézier curves
- **Modern Vanilla CSS Design System**: Warm neutral palette, indigo accents, glassmorphism, and responsive panel layouts
- **Lucide React**: Clean, modern iconography

---

## 📐 Mathematical and Algorithmic Foundation

### 1. Parametric Silhouette Generation
Biacromial shoulder width sets the span between the shoulder bone landmarks. The outer deltoid is a separate contour point. For the chest, waist and hip, an optional measured width sets the frontal span. With a depth and circumference alone, the service estimates width from an elliptical section. Measure each dimension at the same level.

Circumference-only inputs use reference proportions from the [ANSUR II working data](https://www.openlab.psu.edu/datasets/ansur2/). The masculine and feminine profiles use median proportions from the respective groups, including the chest aspect ratio and waist and hip breadth-to-girth ratios. These are starting estimates from a military sample. Individual widths can vary at equal circumferences.

Landmarks are projected onto a shared 800 × 1,000 canvas. The torso contour passes through the chest, waist and hip widths using shape-preserving cubic interpolation. The curves follow the shoulder cap, upper arm and forearm. When projected arm and torso shapes touch, their shared outline keeps the body filled and preserves open space between them. The SVG preview and PNG fitting result use the same geometry. Toggle the measurement guides to check the levels and inputs.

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

### 4. Size Charts, Ease and the Fit Map
Every catalog garment carries a size chart in centimeters (girths, shoulder width, sleeve and length). For each zone the **ease** is the garment measurement minus the body measurement. It is compared with a target ease for the chosen fit preference (slim / regular / relaxed) and classified as *tight* (garment smaller than the body), *snug*, *on target* or *loose*. Lengths are classified as *short*, *on target* or *long*. The size with the lowest weighted squared deviation is recommended, and any other size can be tried.

The selected size also drives the TPS targets. Excess girth widens the garment's worn outline by $\max(0, G - C) / 2.4$ (cm, frontal width), the length places the hem, and the sleeve length places the cuff along the arm. A larger size therefore drapes wider and longer. The **fit map** tints each garment zone by its status (red = tight, amber = snug/short, green = on target, blue = loose/long).

### 5. Garment Categories
T-shirts, sweaters, shirts, **trousers**, **skirts** and **dresses** each have their own control-point layout (e.g. waistband, crotch, inner/outer knee and hem points for trousers). Design proportions such as skirt flare, trouser leg width or dress strap width are carried over from the garment image.

### 6. Custom Uploads and Background Removal
Uploaded photos without transparency go through automatic background removal: a border color model in CIELAB seeds **OpenCV GrabCut**, and the mask is cleaned morphologically and feathered. For front-view dresses, a dominant silhouette and bilateral symmetry can establish an upright axis before landmark detection. The dress is rotated when the mask supports a confident correction. A detected V neckline keeps the relative positions of its corners, edge points, and tip as it is fitted to the shoulders. The processed garment is kept on the server, so try-on requests refer to it by id instead of re-sending the image.

### 7. Performance
- TPS is solved on a 4-px lattice and expanded with exact separable bilinear interpolation (sub-pixel error, ~16× fewer kernel evaluations).
- The silhouette raster and its PNG are cached per body, and compositing only processes the garment's bounding box.
- PNGs use `compress_level=3` instead of `optimize=True` (~4× faster), and JSON responses are gzip-compressed.
- CPU-bound endpoints run in FastAPI's threadpool. The frontend debounces input, cancels stale requests with `AbortController`, and skips the silhouette image when it already has it.
- A warm try-on takes **~130–170 ms** server time (previously ~700–1000 ms).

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
│   │   │   └── routes.py          # /api/health, /api/silhouette, /api/garments(/upload), /api/try-on
│   │   ├── models/
│   │   │   └── schemas.py         # Pydantic v2 data models and validators
│   │   ├── services/
│   │   │   ├── silhouette_service.py # 2D silhouette generation & SVG geometry
│   │   │   ├── tps_service.py     # Virtual try-on coordination service
│   │   │   └── garment_service.py # Garment catalog & custom upload handler
│   │   └── vision/
│   │       ├── tps.py             # Thin-Plate Spline solver & inverse warping
│   │       ├── control_points.py  # Per-category control points, size-driven targets
│   │       ├── fit.py             # Size chart evaluation and size recommendation
│   │       ├── background.py      # GrabCut background removal for uploads
│   │       ├── body_geometry.py   # Shared Bézier body outline and limb widths
│   │       └── compositing.py     # Alpha blending, shadows, fit map, base64 encoders
│   ├── assets/
│   │   └── garments/              # Transparent PNG garments and catalog.json (with size charts)
│   ├── tests/                     # Automated pytest suite
│   │   ├── test_measurements.py   # Measurement validation and bounds tests
│   │   ├── test_silhouette.py     # Silhouette and proportion scaling tests
│   │   ├── test_body_geometry.py  # Body outline geometry tests
│   │   ├── test_tps.py            # TPS mathematical invariant and coarse-grid accuracy tests
│   │   ├── test_garment.py        # Catalog, per-category landmarks and size-driven targets
│   │   ├── test_fit.py            # Ease classification and size recommendation tests
│   │   ├── test_background.py     # Background removal accuracy tests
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
    │   │   ├── GarmentGallery.tsx # Garment collection, category filters and custom upload
    │   │   ├── FittingRoom.tsx    # Live fitting, size picker, view modes and PNG export
    │   │   ├── CompareSlider.tsx  # Before / after comparison slider
    │   │   ├── FitReport.tsx      # Zone-by-zone fit table and fit map legend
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
- `test_api.py`: Health, silhouette, catalog, try-on for every garment category, size override, 404/422 handling, upload with background removal and upload validation
- `test_garment.py`: Catalog control points per category, larger sizes draping wider/longer, lower-body targets staying on the body, trouser and skirt landmark estimation
- `test_fit.py`: Ease classification, recommendation growing with chest size, fit preference shifting the size, garments without a size chart
- `test_background.py`: Mask accuracy (IoU > 0.95) on light, dark and colored backgrounds; transparent images left untouched
- `test_tps.py`: $U(r)$ radial basis function, identity mapping, affine translation, inverse warping, coarse-grid accuracy
- `test_measurements.py`, `test_silhouette.py`, `test_body_geometry.py`: Measurement validation, proportional scaling and outline geometry

> **Result:** **65 passed**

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
   - Ensure your uploaded file is in PNG, JPEG, or WebP format and under 10 MB. Plain backgrounds are removed automatically; busy or low-contrast backgrounds work best as transparent PNGs.
   - Uploaded garments are kept in server memory. If the backend restarts, upload the image again.
3. **Port Conflicts (If Port 8000 or 5173 is occupied):**
   - For backend: `python -m uvicorn main:app --port 8001`
   - For frontend: `npm run dev -- --port 5174`
   - Point the frontend at a non-default backend with `VITE_API_URL`, e.g. `$env:VITE_API_URL='http://127.0.0.1:8001/api'; npm run dev`

---

## 📄 License
This project is open-source and developed for virtual fitting and computer vision educational and research exploration.
