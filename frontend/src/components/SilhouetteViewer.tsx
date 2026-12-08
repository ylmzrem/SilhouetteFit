import React, { useState } from 'react';
import { Eye, EyeOff, Sparkles } from 'lucide-react';
import type { SilhouetteResponse, BodyMeasurements } from '../types';
import { Mannequin3D } from './Mannequin3D';

interface SilhouetteViewerProps {
  silhouetteData: SilhouetteResponse | null;
  measurements?: BodyMeasurements;
  isLoading: boolean;
}

export const SilhouetteViewer: React.FC<SilhouetteViewerProps> = ({
  silhouetteData,
  measurements,
  isLoading,
}) => {
  const [showGuides, setShowGuides] = useState(false);
  const [mode, setMode] = useState<'3d' | '2d'>('3d');
  const show3d = mode === '3d' && !!measurements;

  return (
    <div className="silhouette-stage" id="silhouette-viewer-panel">
      {/* Top Header & View Controls */}
      <div style={{ width: '100%', display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' }}>
        <div>
          <span style={{ fontSize: '0.85rem', fontWeight: 700, color: 'var(--text-primary)', display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
            <Sparkles size={16} color="var(--primary-600)" />
            {show3d ? 'Live 3D Body Model' : 'Live Parametric Body Silhouette (2D)'}
          </span>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
            {show3d ? 'Rotate to see front, sides and back.' : 'Front widths use your measurements or reference estimates.'}
          </span>
        </div>

        <div style={{ display: 'flex', gap: '0.4rem' }}>
          <button
            className="btn btn-secondary btn-sm"
            onClick={() => setMode(mode === '3d' ? '2d' : '3d')}
            title="Switch between 3D model and 2D silhouette"
          >
            <span style={{ fontSize: '0.78rem' }}>{mode === '3d' ? '2D view' : '3D view'}</span>
          </button>
          {!show3d && <button
            className="btn btn-secondary btn-sm"
            onClick={() => setShowGuides(!showGuides)}
            title="Toggle measurement guide lines"
          >
            {showGuides ? <Eye size={14} /> : <EyeOff size={14} />}
            <span style={{ fontSize: '0.78rem' }}>{showGuides ? 'Hide Guides' : 'Show Guides'}</span>
          </button>}
        </div>
      </div>

      {/* Loading Overlay */}
      {isLoading && (
        <div style={{ position: 'absolute', top: 0, left: 0, right: 0, bottom: 0, background: 'rgba(255,255,255,0.7)', display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', zIndex: 10, borderRadius: 'var(--radius-xl)' }}>
          <div className="spinner spinner-primary" style={{ width: 36, height: 36 }} />
          <span style={{ marginTop: '0.75rem', fontSize: '0.88rem', fontWeight: 600, color: 'var(--primary-600)' }}>
            Updating parametric silhouette...
          </span>
        </div>
      )}

      {/* SVG Silhouette Viewport */}
      <div className={`svg-container${showGuides ? '' : ' guides-hidden'}`}>
        {show3d ? (
          <Mannequin3D measurements={measurements!} />
        ) : silhouetteData ? (
          <div
            style={{ width: '100%', height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center' }}
            dangerouslySetInnerHTML={{
              __html: silhouetteData.svg
            }}
          />
        ) : (
          <div style={{ textAlign: 'center', color: 'var(--text-muted)', padding: '2rem' }}>
            <p>Loading silhouette data...</p>
          </div>
        )}
      </div>

      {/* Bottom Proportion Stat Bar */}
      {silhouetteData?.proportions && (
        <div style={{ width: '100%', display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '0.5rem', marginTop: '1rem', background: 'var(--bg-surface)', padding: '0.75rem', borderRadius: 'var(--radius-md)', border: '1px solid var(--border-subtle)', textAlign: 'center' }}>
          <div>
            <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Shoulder / Waist Ratio</div>
            <div style={{ fontSize: '0.92rem', fontWeight: 700, color: 'var(--text-primary)', fontFamily: 'var(--font-mono)' }}>
              {silhouetteData.proportions.shoulder_to_waist_ratio}
            </div>
          </div>
          <div>
            <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Chest / Waist Ratio</div>
            <div style={{ fontSize: '0.92rem', fontWeight: 700, color: 'var(--text-primary)', fontFamily: 'var(--font-mono)' }}>
              {silhouetteData.proportions.chest_to_waist_ratio}
            </div>
          </div>
          <div>
            <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>Waist / Hip Ratio</div>
            <div style={{ fontSize: '0.92rem', fontWeight: 700, color: 'var(--text-primary)', fontFamily: 'var(--font-mono)' }}>
              {silhouetteData.proportions.waist_to_hip_ratio}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
