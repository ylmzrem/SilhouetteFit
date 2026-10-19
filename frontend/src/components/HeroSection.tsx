import React from 'react';
import { ArrowRight, Sparkles, UserCheck, Eye, Layers, ShieldAlert } from 'lucide-react';

interface HeroSectionProps {
  onStart: () => void;
  onExploreTech: () => void;
}

export const HeroSection: React.FC<HeroSectionProps> = ({ onStart, onExploreTech }) => {
  return (
    <div className="hero-wrapper">
      {/* Accent Badge */}
      <div className="hero-badge">
        <Sparkles size={14} />
        <span>Computer Vision & Parametric 2D Fitting</span>
      </div>

      {/* Main Heading */}
      <h1 className="hero-title">
        Smart Garment Visualization <span>Tailored to Your Measurements</span>
      </h1>

      {/* Description */}
      <p className="hero-desc">
        SilhouetteFit transforms your real body measurements in centimeters into an anatomical
        2D parametric silhouette and mathematically warps garments using <strong>Thin-Plate Spline (TPS)</strong> algorithms
        to match your contours.
      </p>

      {/* Action Buttons */}
      <div className="hero-actions">
        <button className="btn btn-primary btn-lg" onClick={onStart} id="hero-start-btn">
          <span>Launch Virtual Fitting</span>
          <ArrowRight size={18} />
        </button>

        <button className="btn btn-secondary btn-lg" onClick={onExploreTech} id="hero-tech-btn">
          <span>How It Works (Technical Info)</span>
        </button>
      </div>

      {/* Transparent Disclaimer Banner */}
      <div className="disclaimer-banner" style={{ textAlign: 'left', maxWidth: 780, margin: '0 auto 2.5rem' }}>
        <ShieldAlert size={20} color="var(--primary-600)" style={{ flexShrink: 0, marginTop: 2 }} />
        <div>
          <strong style={{ display: 'block', color: 'var(--text-primary)', marginBottom: 2 }}>
            Honest Approach: Geometric Approximation vs. Physical Simulation
          </strong>
          SilhouetteFit is a <em>geometric 2D model</em> designed to help you understand garment proportions
          and overall drape. It does not perform heavy 3D cloth physics, seam tension, or stitch mechanics;
          instead, it provides an ultra-fast, deterministic visual reference true to your measurements.
        </div>
      </div>

      {/* 3-Step Feature Cards */}
      <div className="hero-features">
        <div className="feature-box">
          <div className="feature-icon-wrapper">
            <UserCheck size={22} />
          </div>
          <h3 className="feature-title">1. Centimeter-Based Sizing</h3>
          <p className="feature-text">
            Input height, chest, waist, hip, and shoulder width in cm; your dynamic parametric
            silhouette updates in real time.
          </p>
        </div>

        <div className="feature-box">
          <div className="feature-icon-wrapper">
            <Layers size={22} />
          </div>
          <h3 className="feature-title">2. Choose or Upload Garments</h3>
          <p className="feature-text">
            Try catalog t-shirts, sweaters, and shirts, or upload your own transparent garment image
            with automatic landmark detection.
          </p>
        </div>

        <div className="feature-box">
          <div className="feature-icon-wrapper">
            <Eye size={22} />
          </div>
          <h3 className="feature-title">3. TPS Warping & Fit Analysis</h3>
          <p className="feature-text">
            Garment pixels interpolate across control points with smooth bicubic remapping; evaluate
            fitted results side-by-side.
          </p>
        </div>
      </div>
    </div>
  );
};
