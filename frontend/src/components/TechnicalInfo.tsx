import React from 'react';
import { Cpu, Layers, GitCompare, Code2, AlertCircle } from 'lucide-react';

export const TechnicalInfo: React.FC = () => {
  return (
    <div style={{ maxWidth: 960, margin: '0 auto', display: 'flex', flexDirection: 'column', gap: '2rem' }}>
      {/* Title Panel */}
      <div className="card">
        <div className="card-header">
          <h1 className="card-title" style={{ fontSize: '1.4rem' }}>
            <Cpu size={24} color="var(--primary-600)" />
            SilhouetteFit Mathematical & Technical Architecture Report
          </h1>
        </div>

        <div className="card-body">
          <p style={{ fontSize: '0.95rem', color: 'var(--text-secondary)', lineHeight: 1.7 }}>
            SilhouetteFit is a lightweight computer vision platform that converts centimeter-accurate
            body measurements into deterministic 2D parametric silhouettes and deforms garments using the
            <strong> Thin-Plate Spline (TPS)</strong> differential bending formulation, avoiding computationally
            prohibitive 3D mesh simulations.
          </p>
        </div>
      </div>

      {/* 1. Parametric Silhouette Modeling */}
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">
            <Layers size={20} color="var(--primary-600)" />
            1. Parametric Silhouette Modeling (From 3D Circumferences to 2D Projections)
          </h2>
        </div>

        <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: '1rem', fontSize: '0.9rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
          <p>
            The human torso exhibits an elliptical rather than cylindrical cross-section. When converting
            tape-measured circumferences ($C$) of chest, waist, and hips to 2D frontal projection widths ($W$),
            depth-to-width aspect ratios ($r = D/W$) are incorporated:
          </p>

          <div style={{ background: 'var(--bg-subtle)', padding: '1rem', borderRadius: 'var(--radius-md)', fontFamily: 'var(--font-mono)', fontSize: '0.85rem', color: 'var(--text-primary)' }}>
            W_chest ≈ C_chest / 2.82<br />
            W_waist ≈ C_waist / 3.08 (Waist cross-section is more circular)<br />
            W_hip ≈ C_hip / 2.78 (Pelvic structure is horizontally broader)<br />
            W_shoulder = Shoulder_Width (Biacromial direct cm span)
          </div>

          <p>
            These computed projection widths and vertical landmark levels are joined with smooth
            <strong> third-order Bézier (Cubic Bézier)</strong> splines to construct an anatomically consistent vector silhouette.
          </p>
        </div>
      </div>

      {/* 2. Thin-Plate Spline (TPS) Deformation Engine */}
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">
            <Code2 size={20} color="var(--primary-600)" />
            2. Thin-Plate Spline (TPS) Deformation Formulation
          </h2>
        </div>

        <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: '1rem', fontSize: '0.9rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
          <p>
            Thin-Plate Spline models the physical deformation of an infinitely thin sheet of metal subjected to
            point constraints while minimizing total <em>bending energy</em>:
          </p>

          <div style={{ background: 'var(--bg-subtle)', padding: '1rem', borderRadius: 'var(--radius-md)', fontFamily: 'var(--font-mono)', fontSize: '0.85rem', color: 'var(--text-primary)' }}>
            E_bending = ∬ ( (∂²f/∂x²)² + 2(∂²f/∂x∂y)² + (∂²f/∂y²)² ) dx dy
          </div>

          <p>
            The biharmonic Green's function in 2D space, <strong>U(r) = r² ln(r)</strong>, is used as the radial
            basis function (RBF). For $N$ source points $P_i$ and destination points $Q_i$, an $(N+3) \times (N+3)$
            block linear system is constructed:
          </p>

          <div style={{ background: 'var(--bg-subtle)', padding: '1rem', borderRadius: 'var(--radius-md)', fontFamily: 'var(--font-mono)', fontSize: '0.85rem', color: 'var(--text-primary)' }}>
            [ K + λI   P ] [ W ]   [ Q ]<br />
            [   Pᵀ     0 ] [ A ] = [ 0 ]
          </div>

          <p>
            Here, <strong>λ (Tikhonov regularization parameter)</strong> prevents matrix singularity in cases of
            collinear or adjacent points and enforces natural, smooth cloth curvature.
          </p>

          <p>
            <strong>Inverse Warping:</strong> Forward mapping can cause pixel voids and artifacts on the output canvas.
            Consequently, for each target coordinate $(u, v)$, the corresponding coordinate in the source garment image
            $f⁻¹(u, v)$ is calculated and resampled with OpenCV <code>cv2.remap</code> using <strong>bicubic interpolation</strong>
            for pristine edge fidelity.
          </p>
        </div>
      </div>

      {/* 3. Layer Compositing & Alpha Blending */}
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">
            <GitCompare size={20} color="var(--primary-600)" />
            3. Alpha Compositing & Edge Anti-Aliasing
          </h2>
        </div>

        <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: '1rem', fontSize: '0.9rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
          <p>
            The warped garment and silhouette layers are blended using the <strong>Porter-Duff Over</strong> compositing operator:
          </p>

          <ul style={{ paddingLeft: '1.25rem' }}>
            <li><strong>Anti-Aliasing:</strong> Garment alpha channel boundaries are gently feathered via Gaussian filtering to eliminate jagged edges.</li>
            <li><strong>Depth Shadow:</strong> A soft contact drop shadow is cast beneath collar and hem edges to convey physical presence against the torso.</li>
          </ul>
        </div>
      </div>

      {/* 4. Scientific Scope & Comparative Analysis */}
      <div className="card" style={{ borderColor: '#fde68a', background: '#fffdf5' }}>
        <div className="card-header" style={{ background: 'transparent' }}>
          <h2 className="card-title" style={{ color: '#92400e' }}>
            <AlertCircle size={20} color="#b45309" />
            4. Scientific Scope: 2D Geometric Approximation vs. 3D Physical Simulation
          </h2>
        </div>

        <div className="card-body" style={{ fontSize: '0.88rem', color: '#78350f', lineHeight: 1.7 }}>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem', marginBottom: '1rem' }}>
            <div>
              <strong style={{ display: 'block', marginBottom: 6, color: '#92400e' }}>
                SilhouetteFit 2D TPS Advantages:
              </strong>
              <ul style={{ paddingLeft: '1.25rem' }}>
                <li>Lightweight and ultra-fast (typically 20–50 ms latency).</li>
                <li>Zero reliance on expensive GPU clusters or cloud render farms.</li>
                <li>Deterministic proportions strictly tied to centimeter measurements.</li>
                <li>Operates locally and preserves user privacy.</li>
              </ul>
            </div>

            <div>
              <strong style={{ display: 'block', marginBottom: 6, color: '#92400e' }}>
                Scientific Scope & Limitations:
              </strong>
              <ul style={{ paddingLeft: '1.25rem' }}>
                <li>Fabric weight, thread shear, and bending stiffness are not physically simulated.</li>
                <li>360-degree rotational or lateral perspective views are not synthesized.</li>
                <li>Button tension and dynamic seam rupture probabilities are not modeled.</li>
                <li>Serves as an accurate, fast geometric proportion and drape reference.</li>
              </ul>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
