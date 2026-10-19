import React, { useState } from 'react';
import {
  Sparkles,
  Download,
  RotateCcw,
  Sliders,
  Columns,
  Layers,
  Clock,
  CheckCircle,
  AlertTriangle,
} from 'lucide-react';
import type { BodyMeasurements, Garment, TryOnResponse } from '../types';

interface FittingRoomProps {
  measurements: BodyMeasurements;
  selectedGarment: Garment | null;
  tryOnResult: TryOnResponse | null;
  isLoading: boolean;
  onExecuteTryOn: (style: 'slim' | 'regular' | 'relaxed', smoothness: number) => void;
  onReset: () => void;
  onBackToMeasurements: () => void;
  onBackToGarments: () => void;
}

export const FittingRoom: React.FC<FittingRoomProps> = ({
  measurements,
  selectedGarment,
  tryOnResult,
  isLoading,
  onExecuteTryOn,
  onReset,
  onBackToMeasurements,
  onBackToGarments,
}) => {
  const [fitStyle, setFitStyle] = useState<'slim' | 'regular' | 'relaxed'>('regular');
  const [smoothness, setSmoothness] = useState<number>(0.001);
  const [viewMode, setViewMode] = useState<'fitted' | 'side-by-side' | 'silhouette'>('fitted');

  const handleDownload = () => {
    if (!tryOnResult?.result_image) return;
    const link = document.createElement('a');
    link.href = tryOnResult.result_image;
    link.download = `SilhouetteFit_TryOn_${selectedGarment?.name || 'Result'}.png`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="two-col-layout" style={{ alignItems: 'start' }}>
      {/* Left Panel: Fitting Controls and Measurement Summary */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">
              <Sliders size={20} color="var(--primary-600)" />
              Virtual Fitting & Pattern Controls
            </h2>
            <button className="btn btn-secondary btn-sm" onClick={onReset} title="Reset Settings">
              <RotateCcw size={14} />
              Reset
            </button>
          </div>

          <div className="card-body">
            {/* Selected Garment & Details */}
            <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', padding: '0.9rem', background: 'var(--bg-subtle)', borderRadius: 'var(--radius-md)', marginBottom: '1.25rem' }}>
              {selectedGarment ? (
                <>
                  <div style={{ width: 60, height: 60, background: '#fff', borderRadius: 'var(--radius-sm)', display: 'flex', alignItems: 'center', justifyContent: 'center', padding: 4 }}>
                    <img src={selectedGarment.image_data} alt={selectedGarment.name} style={{ maxWidth: '100%', maxHeight: '100%', objectFit: 'contain' }} />
                  </div>
                  <div style={{ flex: 1 }}>
                    <div style={{ fontSize: '0.92rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                      {selectedGarment.name}
                    </div>
                    <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                      {selectedGarment.category_label || selectedGarment.category_tr || selectedGarment.category}
                    </div>
                  </div>
                  <button className="btn btn-secondary btn-sm" onClick={onBackToGarments}>
                    Change
                  </button>
                </>
              ) : (
                <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>
                  Please select a garment first.
                </div>
              )}
            </div>

            {/* Active Body Measurements */}
            <div style={{ marginBottom: '1.25rem' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.5rem' }}>
                <span style={{ fontSize: '0.85rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                  Active Body Measurements
                </span>
                <button
                  className="btn btn-secondary btn-sm"
                  onClick={onBackToMeasurements}
                  style={{ padding: '0.2rem 0.6rem', fontSize: '0.75rem' }}
                >
                  Update Measurements
                </button>
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '0.5rem', textAlign: 'center' }}>
                <div style={{ background: '#fff', border: '1px solid var(--border-subtle)', padding: '0.5rem', borderRadius: 'var(--radius-sm)' }}>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>Height</div>
                  <div style={{ fontWeight: 700, fontSize: '0.88rem' }}>{measurements.height} cm</div>
                </div>
                <div style={{ background: '#fff', border: '1px solid var(--border-subtle)', padding: '0.5rem', borderRadius: 'var(--radius-sm)' }}>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>Chest</div>
                  <div style={{ fontWeight: 700, fontSize: '0.88rem' }}>{measurements.chest_circ} cm</div>
                </div>
                <div style={{ background: '#fff', border: '1px solid var(--border-subtle)', padding: '0.5rem', borderRadius: 'var(--radius-sm)' }}>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>Waist</div>
                  <div style={{ fontWeight: 700, fontSize: '0.88rem' }}>{measurements.waist_circ} cm</div>
                </div>
              </div>
            </div>

            {/* Fit Preference */}
            <div className="form-group">
              <label className="form-label">Fit Preference</label>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '0.5rem' }}>
                <button
                  className={`btn btn-sm ${fitStyle === 'slim' ? 'btn-primary' : 'btn-secondary'}`}
                  onClick={() => setFitStyle('slim')}
                >
                  Slim
                </button>
                <button
                  className={`btn btn-sm ${fitStyle === 'regular' ? 'btn-primary' : 'btn-secondary'}`}
                  onClick={() => setFitStyle('regular')}
                >
                  Regular
                </button>
                <button
                  className={`btn btn-sm ${fitStyle === 'relaxed' ? 'btn-primary' : 'btn-secondary'}`}
                  onClick={() => setFitStyle('relaxed')}
                >
                  Relaxed
                </button>
              </div>
            </div>

            {/* TPS Regularization Parameter (Smoothness Lambda) */}
            <div className="form-group" style={{ marginTop: '1rem' }}>
              <div className="form-label">
                <span>TPS Flexibility / Regularization (λ)</span>
                <span className="form-value-tag">{smoothness}</span>
              </div>
              <input
                type="range"
                min="0.0001"
                max="0.01"
                step="0.0001"
                value={smoothness}
                onChange={(e) => setSmoothness(parseFloat(e.target.value))}
                style={{ width: '100%' }}
              />
              <div className="input-helper">
                Lower values enforce tighter landmark adherence; higher values produce smoother fabric bending.
              </div>
            </div>

            {/* Fitting Action Button */}
            <div style={{ marginTop: '1.5rem' }}>
              <button
                className="btn btn-primary"
                style={{ width: '100%' }}
                disabled={isLoading || !selectedGarment}
                onClick={() => onExecuteTryOn(fitStyle, smoothness)}
                id="run-try-on-btn"
              >
                {isLoading ? (
                  <>
                    <div className="spinner" />
                    <span>Computing TPS Deformation...</span>
                  </>
                ) : (
                  <>
                    <Sparkles size={18} />
                    <span>Start Visualization (TPS Try-On)</span>
                  </>
                )}
              </button>
            </div>
          </div>
        </div>

        {/* Fit Analysis Card (If completed) */}
        {tryOnResult?.fit_analysis && (
          <div className="card" style={{ borderColor: 'var(--primary-200)', background: 'var(--primary-50)' }}>
            <div className="card-header" style={{ background: 'transparent' }}>
              <h3 className="card-title" style={{ fontSize: '0.98rem' }}>
                <CheckCircle size={18} color="var(--primary-600)" />
                Fit & Sizing Assessment
              </h3>
              <span className="fit-badge fit-badge-info">
                {tryOnResult.fit_analysis.fit_verdict}
              </span>
            </div>

            <div className="card-body">
              <p style={{ fontSize: '0.86rem', color: 'var(--text-secondary)', lineHeight: 1.5, marginBottom: '0.75rem' }}>
                {tryOnResult.fit_analysis.summary || tryOnResult.fit_analysis.summary_tr}
              </p>

              <div style={{ display: 'flex', gap: '1rem', fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                <span>Chest Tension Ratio: <strong>%{Math.round(tryOnResult.fit_analysis.chest_fit_ratio * 100)}</strong></span>
                <span>Waist Ratio: <strong>%{Math.round(tryOnResult.fit_analysis.waist_fit_ratio * 100)}</strong></span>
                <span style={{ display: 'flex', alignItems: 'center', gap: 3 }}>
                  <Clock size={12} /> {tryOnResult.execution_time_ms} ms
                </span>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Right Panel: Visualization Viewport and Comparison */}
      <div className="fitting-viewport" id="fitting-room-viewport">
        {/* Mode Selector: Fitted / Side-by-Side / Silhouette */}
        <div className="comparison-mode-selector">
          <button
            className={`comparison-btn ${viewMode === 'fitted' ? 'active' : ''}`}
            onClick={() => setViewMode('fitted')}
          >
            <Layers size={14} style={{ display: 'inline', marginRight: 4 }} />
            Fitted Try-On
          </button>
          <button
            className={`comparison-btn ${viewMode === 'side-by-side' ? 'active' : ''}`}
            onClick={() => setViewMode('side-by-side')}
          >
            <Columns size={14} style={{ display: 'inline', marginRight: 4 }} />
            Side-by-Side Comparison
          </button>
          <button
            className={`comparison-btn ${viewMode === 'silhouette' ? 'active' : ''}`}
            onClick={() => setViewMode('silhouette')}
          >
            Silhouette Only
          </button>
        </div>

        {/* Visual Viewport Stage */}
        <div className="preview-image-container">
          {isLoading ? (
            <div style={{ textAlign: 'center', padding: '4rem 1rem' }}>
              <div className="spinner spinner-primary" style={{ width: 42, height: 42, margin: '0 auto 1rem' }} />
              <div style={{ fontWeight: 700, color: 'var(--text-primary)', marginBottom: 4 }}>
                Computing Thin-Plate Spline (TPS)...
              </div>
              <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                Mapping garment control landmarks to target silhouette and interpolating pixels.
              </p>
            </div>
          ) : tryOnResult ? (
            viewMode === 'side-by-side' ? (
              <div style={{ display: 'flex', gap: '1rem', width: '100%', justifyContent: 'center' }}>
                <div style={{ textAlign: 'center', flex: 1 }}>
                  <div style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-muted)', marginBottom: 6 }}>
                    Body Silhouette
                  </div>
                  <img src={tryOnResult.silhouette_image} alt="Silhouette" style={{ maxWidth: '100%', borderRadius: 8 }} />
                </div>
                <div style={{ textAlign: 'center', flex: 1 }}>
                  <div style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--primary-600)', marginBottom: 6 }}>
                    TPS Fitted Result
                  </div>
                  <img src={tryOnResult.result_image} alt="Fitted Try-On" style={{ maxWidth: '100%', borderRadius: 8 }} />
                </div>
              </div>
            ) : viewMode === 'silhouette' ? (
              <img src={tryOnResult.silhouette_image} alt="Body Silhouette" />
            ) : (
              <img src={tryOnResult.result_image} alt="SilhouetteFit Try-On Result" id="fitted-result-img" />
            )
          ) : (
            <div style={{ textAlign: 'center', padding: '4rem 1rem', color: 'var(--text-muted)' }}>
              <Sparkles size={48} color="var(--primary-200)" style={{ margin: '0 auto 1rem' }} />
              <div style={{ fontWeight: 700, fontSize: '1.05rem', color: 'var(--text-primary)', marginBottom: 6 }}>
                Awaiting Fitting Simulation
              </div>
              <p style={{ fontSize: '0.85rem', maxWidth: 360, margin: '0 auto' }}>
                Click "Start Visualization" on the left to adapt the selected garment onto your silhouette.
              </p>
            </div>
          )}
        </div>

        {/* Action Buttons */}
        {tryOnResult && !isLoading && (
          <div style={{ marginTop: '1.5rem', display: 'flex', gap: '0.75rem', width: '100%', maxWidth: 440 }}>
            <button
              className="btn btn-secondary"
              style={{ flex: 1 }}
              onClick={handleDownload}
              id="download-result-btn"
            >
              <Download size={16} />
              <span>Download Result (PNG)</span>
            </button>

            <button
              className="btn btn-primary"
              style={{ flex: 1 }}
              onClick={() => onExecuteTryOn(fitStyle, smoothness)}
            >
              <RotateCcw size={16} />
              <span>Recalculate</span>
            </button>
          </div>
        )}

        {/* Disclaimer Banner */}
        <div className="disclaimer-banner" style={{ width: '100%', maxWidth: 440, marginTop: '1.25rem' }}>
          <AlertTriangle size={18} color="var(--primary-600)" style={{ flexShrink: 0, marginTop: 2 }} />
          <span>
            This visualization is an approximate geometric reference produced via 2D Thin-Plate Spline interpolation;
            it does not simulate 3D fabric stiffness or seam tension.
          </span>
        </div>
      </div>
    </div>
  );
};
