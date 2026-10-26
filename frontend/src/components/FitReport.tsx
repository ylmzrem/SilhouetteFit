import React from 'react';
import { CheckCircle, Clock, Ruler } from 'lucide-react';
import type { FitAnalysis, ZoneStatus } from '../types';

const STATUS_META: Record<ZoneStatus, { label: string; color: string }> = {
  tight: { label: 'Too tight', color: '#ef4444' },
  snug: { label: 'Snug', color: '#f59e0b' },
  good: { label: 'On target', color: '#10b981' },
  loose: { label: 'Loose', color: '#3b82f6' },
  short: { label: 'Short', color: '#f59e0b' },
  long: { label: 'Long', color: '#6366f1' },
};

const VERDICT_BADGE: Record<string, string> = {
  'Too Tight': 'fit-badge-danger',
  Oversized: 'fit-badge-warning',
};

const formatEase = (zone: FitAnalysis['zones'][number]) => {
  const sign = zone.ease_cm > 0 ? '+' : '';
  return `${sign}${zone.ease_cm.toFixed(1)} cm`;
};

/** Legend for the fit map colours, shared by the viewport and the report. */
export const FitLegend: React.FC = () => (
  <div className="fit-legend">
    {(['tight', 'snug', 'good', 'loose'] as ZoneStatus[]).map((status) => (
      <span key={status} className="fit-legend-item">
        <span className="status-dot" style={{ background: STATUS_META[status].color }} />
        {STATUS_META[status].label}
      </span>
    ))}
    <span className="fit-legend-item">
      <span className="status-dot" style={{ background: STATUS_META.long.color }} />
      Long
    </span>
  </div>
);

interface FitReportProps {
  analysis: FitAnalysis;
  executionTimeMs: number;
}

export const FitReport: React.FC<FitReportProps> = ({ analysis, executionTimeMs }) => (
  <div className="card fit-report">
    <div className="card-header" style={{ background: 'transparent' }}>
      <h3 className="card-title" style={{ fontSize: '0.98rem' }}>
        <CheckCircle size={18} color="var(--primary-600)" />
        Fit & Sizing Assessment
      </h3>
      <span className={`fit-badge ${VERDICT_BADGE[analysis.fit_verdict] ?? 'fit-badge-info'}`}>
        {analysis.fit_verdict}
      </span>
    </div>

    <div className="card-body">
      <p className="fit-summary">{analysis.summary}</p>

      <table className="zone-table">
        <thead>
          <tr>
            <th>Zone</th>
            <th>Garment</th>
            <th>{analysis.zones.some((z) => z.zone === 'length' || z.zone === 'sleeve') ? 'Body / ideal' : 'Body'}</th>
            <th>Ease</th>
            <th>Fit</th>
          </tr>
        </thead>
        <tbody>
          {analysis.zones.map((zone) => (
            <tr key={zone.zone}>
              <td>{zone.label}</td>
              <td>{zone.garment_cm.toFixed(1)} cm</td>
              <td>{zone.body_cm.toFixed(1)} cm</td>
              <td className="mono">{formatEase(zone)}</td>
              <td>
                <span className="zone-status" style={{ color: STATUS_META[zone.status].color }}>
                  <span className="status-dot" style={{ background: STATUS_META[zone.status].color }} />
                  {STATUS_META[zone.status].label}
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>

      <div className="fit-report-footer">
        <span style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
          <Ruler size={12} />
          {analysis.has_size_chart ? `Recommended size: ${analysis.recommended_size}` : 'No size chart: estimated ease'}
        </span>
        <span style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
          <Clock size={12} /> {executionTimeMs} ms
        </span>
      </div>
    </div>
  </div>
);
