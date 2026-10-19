import React from 'react';
import { ShieldCheck, Cpu } from 'lucide-react';

export const Footer: React.FC = () => {
  return (
    <footer className="footer-wrapper">
      <div style={{ maxWidth: 1320, margin: '0 auto', display: 'flex', flexDirection: 'column', gap: '1rem', alignItems: 'center' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '1.5rem', flexWrap: 'wrap', justifyContent: 'center' }}>
          <span style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', color: 'var(--text-secondary)' }}>
            <Cpu size={16} color="var(--primary-600)" />
            Thin-Plate Spline (TPS) 2D Deformation Engine
          </span>
          <span>•</span>
          <span style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', color: 'var(--text-secondary)' }}>
            <ShieldCheck size={16} color="var(--accent-emerald)" />
            Your Data is Processed Locally
          </span>
        </div>

        <p style={{ maxWidth: 720, fontSize: '0.8rem', color: 'var(--text-muted)', lineHeight: 1.6 }}>
          <strong>Scientific & Research Disclaimer:</strong> SilhouetteFit is a parametric 2D visualization and
          geometric fit estimation tool based on centimeter measurements. It does not provide fabric drape physics,
          micro-tensions, or manufacturing pattern guarantees, and is not a substitute for a physical 3D body scanner.
        </p>

        <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
          © {new Date().getFullYear()} SilhouetteFit. All rights reserved.
        </p>
      </div>
    </footer>
  );
};
