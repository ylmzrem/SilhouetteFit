import React, { useState } from 'react';
import {
  Sparkles,
  Download,
  RotateCcw,
  Sliders,
  Layers,
  AlertTriangle,
  SplitSquareHorizontal,
  Thermometer,
  ChevronDown,
} from 'lucide-react';
import type { BodyMeasurements, FitStyle, Garment, TryOnResponse } from '../types';
import { CompareSlider } from './CompareSlider';
import { FitLegend, FitReport } from './FitReport';

type ViewMode = 'fitted' | 'compare' | 'fitmap';

interface FittingRoomProps {
  measurements: BodyMeasurements;
  selectedGarment: Garment | null;
  tryOnResult: TryOnResponse | null;
  isLoading: boolean;
  fitStyle: FitStyle;
  onFitStyleChange: (style: FitStyle) => void;
  smoothness: number;
  onSmoothnessChange: (value: number) => void;
  selectedSize: string | null;
  onSizeChange: (size: string | null) => void;
  onRefresh: () => void;
  onReset: () => void;
  onBackToMeasurements: () => void;
  onBackToGarments: () => void;
}

const FIT_STYLES: { value: FitStyle; label: string }[] = [
  { value: 'slim', label: 'Slim' },
  { value: 'regular', label: 'Regular' },
  { value: 'relaxed', label: 'Relaxed' },
];

const VIEW_MODES: { value: ViewMode; label: string; icon: React.ReactNode }[] = [
  { value: 'fitted', label: 'Fitted Try-On', icon: <Layers size={14} /> },
  { value: 'compare', label: 'Before / After', icon: <SplitSquareHorizontal size={14} /> },
  { value: 'fitmap', label: 'Fit Map', icon: <Thermometer size={14} /> },
];

const fileSafe = (name: string) => name.replace(/[^a-z0-9]+/gi, '_').replace(/^_|_$/g, '');

export const FittingRoom: React.FC<FittingRoomProps> = ({
  measurements,
  selectedGarment,
  tryOnResult,
  isLoading,
  fitStyle,
  onFitStyleChange,
  smoothness,
  onSmoothnessChange,
  selectedSize,
  onSizeChange,
  onRefresh,
  onReset,
  onBackToMeasurements,
  onBackToGarments,
}) => {
  const [viewMode, setViewMode] = useState<ViewMode>('fitted');
  const [showAdvanced, setShowAdvanced] = useState(false);

  const sizes = Object.keys(selectedGarment?.size_chart ?? {});
  const analysis = tryOnResult?.fit_analysis;
  // Ignore a result that still belongs to the previously selected garment.
  const analysisMatches = !!analysis && (sizes.length === 0 ? !analysis.has_size_chart : sizes.includes(analysis.selected_size));
  const recommended = analysisMatches ? analysis?.recommended_size : undefined;
  const verdictBySize = new Map<string, string>(
    analysisMatches && analysis ? analysis.sizes.map((s): [string, string] => [s.size, s.verdict]) : [],
  );
  const activeSize = selectedSize ?? recommended ?? null;

  const handleDownload = () => {
    if (!tryOnResult) return;
    const isMap = viewMode === 'fitmap';
    const link = document.createElement('a');
    link.href = isMap ? tryOnResult.fit_map_image : tryOnResult.result_image;
    const size = analysisMatches && analysis ? `_${analysis.selected_size}` : '';
    link.download = `SilhouetteFit_${fileSafe(selectedGarment?.name || 'Result')}${size}${isMap ? '_FitMap' : ''}.png`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const renderStage = () => {
    if (!tryOnResult) {
      if (isLoading) {
        return (
          <div className="stage-placeholder">
            <div className="spinner spinner-primary" style={{ width: 42, height: 42, margin: '0 auto 1rem' }} />
            <div className="stage-placeholder-title">Computing Thin-Plate Spline (TPS)...</div>
            <p>Mapping garment control landmarks to your silhouette and interpolating pixels.</p>
          </div>
        );
      }
      return (
        <div className="stage-placeholder">
          <Sparkles size={48} color="var(--primary-200)" style={{ margin: '0 auto 1rem' }} />
          <div className="stage-placeholder-title">Awaiting Fitting Simulation</div>
          <p>Select a garment to see it fitted to your silhouette. Changes update automatically.</p>
        </div>
      );
    }
    if (viewMode === 'compare' && tryOnResult.silhouette_image) {
      return (
        <CompareSlider
          before={tryOnResult.silhouette_image}
          after={tryOnResult.result_image}
          beforeLabel="Silhouette"
          afterLabel="Fitted"
        />
      );
    }
    if (viewMode === 'fitmap') {
      return <img src={tryOnResult.fit_map_image} alt="Fit map: garment zones coloured by fit" />;
    }
    return <img src={tryOnResult.result_image} alt="SilhouetteFit Try-On Result" id="fitted-result-img" />;
  };

  return (
    <div className="two-col-layout" style={{ alignItems: 'start' }}>
      {/* Left Panel: Fitting Controls and Measurement Summary */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">
              <Sliders size={20} color="var(--primary-600)" />
              Virtual Fitting & Size Controls
            </h2>
            <button className="btn btn-secondary btn-sm" onClick={onReset} title="Reset Settings">
              <RotateCcw size={14} />
              Reset
            </button>
          </div>

          <div className="card-body">
            {/* Selected Garment & Details */}
            <div className="selected-garment-row">
              {selectedGarment ? (
                <>
                  <div className="selected-garment-thumb">
                    <img src={selectedGarment.image_data} alt={selectedGarment.name} />
                  </div>
                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div className="selected-garment-name">{selectedGarment.name}</div>
                    <div className="selected-garment-meta">
                      {selectedGarment.category_label || selectedGarment.category}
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
              <div className="section-row">
                <span className="section-title">Active Body Measurements</span>
                <button className="btn btn-secondary btn-sm btn-xs" onClick={onBackToMeasurements}>
                  Update Measurements
                </button>
              </div>
              <div className="measurement-chips">
                {([
                  ['Height', measurements.height],
                  ['Chest', measurements.chest_circ],
                  ['Waist', measurements.waist_circ],
                  ['Hip', measurements.hip_circ],
                ] as const).map(([label, value]) => (
                  <div key={label} className="measurement-chip">
                    <div className="measurement-chip-label">{label}</div>
                    <div className="measurement-chip-value">{value} cm</div>
                  </div>
                ))}
              </div>
            </div>

            {/* Fit Preference */}
            <div className="form-group">
              <label className="form-label">Fit Preference</label>
              <div className="segmented">
                {FIT_STYLES.map(({ value, label }) => (
                  <button
                    key={value}
                    className={`btn btn-sm ${fitStyle === value ? 'btn-primary' : 'btn-secondary'}`}
                    onClick={() => onFitStyleChange(value)}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <div className="input-helper">Sets how much ease the size recommendation aims for.</div>
            </div>

            {/* Size Selection */}
            {sizes.length > 0 && (
              <div className="form-group" style={{ marginTop: '1rem' }}>
                <div className="form-label">
                  <span>Size</span>
                  {selectedSize && (
                    <button className="link-btn" onClick={() => onSizeChange(null)}>
                      Use recommended
                    </button>
                  )}
                </div>
                <div className="size-chips">
                  {sizes.map((size) => {
                    const verdict = verdictBySize.get(size);
                    return (
                      <button
                        key={size}
                        className={`size-chip ${activeSize === size ? 'active' : ''} ${verdict === 'Too Tight' ? 'tight' : ''}`}
                        onClick={() => onSizeChange(size === recommended ? null : size)}
                        title={verdict ? `${size}: ${verdict}` : size}
                      >
                        {size}
                        {size === recommended && <span className="size-chip-badge">Best</span>}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {/* Advanced: TPS Regularization Parameter (Smoothness Lambda) */}
            <button className="advanced-toggle" onClick={() => setShowAdvanced(!showAdvanced)} aria-expanded={showAdvanced}>
              <ChevronDown size={14} style={{ transform: showAdvanced ? 'rotate(180deg)' : 'none' }} />
              Advanced warp settings
            </button>
            {showAdvanced && (
              <div className="form-group" style={{ marginTop: '0.5rem' }}>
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
                  onChange={(e) => onSmoothnessChange(parseFloat(e.target.value))}
                  style={{ width: '100%' }}
                />
                <div className="input-helper">
                  Lower values enforce tighter landmark adherence; higher values produce smoother fabric bending.
                </div>
              </div>
            )}

            <div className="live-status">
              {isLoading ? (
                <>
                  <div className="spinner spinner-primary" style={{ width: 14, height: 14, borderWidth: 2 }} />
                  Updating try-on...
                </>
              ) : (
                <>
                  <span className="status-dot" style={{ background: tryOnResult ? '#10b981' : 'var(--border-strong)' }} />
                  {tryOnResult ? 'Live: changes update the preview automatically' : 'Waiting for a garment'}
                </>
              )}
            </div>
          </div>
        </div>

        {/* Fit Analysis Card */}
        {analysis && analysisMatches && tryOnResult && (
          <FitReport analysis={analysis} executionTimeMs={tryOnResult.execution_time_ms} />
        )}
      </div>

      {/* Right Panel: Visualization Viewport and Comparison */}
      <div className="fitting-viewport" id="fitting-room-viewport">
        <div className="comparison-mode-selector" role="tablist">
          {VIEW_MODES.map(({ value, label, icon }) => (
            <button
              key={value}
              role="tab"
              aria-selected={viewMode === value}
              className={`comparison-btn ${viewMode === value ? 'active' : ''}`}
              onClick={() => setViewMode(value)}
            >
              {icon}
              {label}
            </button>
          ))}
        </div>

        <div className={`preview-image-container ${isLoading && tryOnResult ? 'is-updating' : ''}`}>
          {renderStage()}
          {isLoading && tryOnResult && (
            <div className="stage-updating">
              <div className="spinner spinner-primary" style={{ width: 28, height: 28 }} />
            </div>
          )}
        </div>

        {viewMode === 'fitmap' && tryOnResult && <FitLegend />}

        {tryOnResult && (
          <div className="viewport-actions">
            <button className="btn btn-secondary" style={{ flex: 1 }} onClick={handleDownload} id="download-result-btn">
              <Download size={16} />
              <span>{viewMode === 'fitmap' ? 'Download Fit Map (PNG)' : 'Download Result (PNG)'}</span>
            </button>
            <button className="btn btn-primary" style={{ flex: 1 }} onClick={onRefresh} disabled={isLoading}>
              <RotateCcw size={16} />
              <span>Recalculate</span>
            </button>
          </div>
        )}

        <div className="disclaimer-banner" style={{ width: '100%', maxWidth: 440, marginTop: '1.25rem' }}>
          <AlertTriangle size={18} color="var(--primary-600)" style={{ flexShrink: 0, marginTop: 2 }} />
          <span>
            This visualization is an approximate geometric reference produced via 2D Thin-Plate Spline interpolation;
            it does not simulate 3D fabric stiffness or seam tension. Size advice compares chart measurements with yours.
          </span>
        </div>
      </div>
    </div>
  );
};
