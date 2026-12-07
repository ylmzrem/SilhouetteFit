import React from 'react';
import { HelpCircle, CheckCircle2, Bookmark, Compass, User } from 'lucide-react';
import type { BodyMeasurements } from '../types';

interface MeasurementFormProps {
  measurements: BodyMeasurements;
  onChange: (updated: BodyMeasurements) => void;
  onSaveToRoom: () => void;
}

// Quick Sizing Presets
const PRESETS: Record<string, { label: string; desc: string; values: BodyMeasurements }> = {
  male_standard: {
    label: 'Standard Male (M/L)',
    desc: '180 cm, 102 cm chest, 82 cm waist, 46 cm shoulder',
    values: {
      height: 180,
      chest_circ: 102,
      waist_circ: 82,
      hip_circ: 98,
      shoulder_width: 46,
      arm_length: 64,
      torso_length: 57,
      gender_presentation: 'masculine',
    },
  },
  male_athletic: {
    label: 'Athletic / V-Taper (Male)',
    desc: '184 cm, 108 cm chest, 78 cm waist, 49 cm broad shoulder',
    values: {
      height: 184,
      chest_circ: 108,
      waist_circ: 78,
      hip_circ: 96,
      shoulder_width: 49,
      arm_length: 66,
      torso_length: 58,
      gender_presentation: 'masculine',
    },
  },
  male_slim: {
    label: 'Slim / Lean Male',
    desc: '176 cm, 94 cm chest, 76 cm waist, 43 cm shoulder',
    values: {
      height: 176,
      chest_circ: 94,
      waist_circ: 76,
      hip_circ: 92,
      shoulder_width: 43,
      arm_length: 62,
      torso_length: 55,
      gender_presentation: 'masculine',
    },
  },
  female_standard: {
    label: 'Standard Female (S/M)',
    desc: '168 cm, 90 cm bust, 70 cm waist, 39 cm shoulder',
    values: {
      height: 168,
      chest_circ: 90,
      waist_circ: 70,
      hip_circ: 96,
      shoulder_width: 39,
      arm_length: 59,
      torso_length: 52,
      gender_presentation: 'feminine',
    },
  },
  female_curvy: {
    label: 'Hourglass (Female)',
    desc: '166 cm, 95 cm bust, 68 cm slim waist, 102 cm hips',
    values: {
      height: 166,
      chest_circ: 95,
      waist_circ: 68,
      hip_circ: 102,
      shoulder_width: 38.5,
      arm_length: 58,
      torso_length: 51,
      gender_presentation: 'feminine',
    },
  },
};

const TORSO_SECTIONS = [['chest', 'Chest'], ['waist', 'Waist'], ['hip', 'Hip']] as const;

export const MeasurementForm: React.FC<MeasurementFormProps> = ({
  measurements,
  onChange,
  onSaveToRoom,
}) => {
  const isMale = measurements.gender_presentation !== 'feminine';

  const handleFieldChange = (field: Exclude<keyof BodyMeasurements, 'gender_presentation'>, value: string | number | undefined) => {
    const num = typeof value === 'string' ? parseFloat(value) || 0 : value;
    onChange({
      ...measurements,
      [field]: num,
    });
  };

  const handleGenderSwitch = (gender: 'masculine' | 'feminine') => {
    onChange({ ...measurements, gender_presentation: gender });
  };

  const applyPreset = (key: string) => {
    if (PRESETS[key]) {
      onChange(PRESETS[key].values);
    }
  };

  return (
    <div className="card" id="measurement-form-card">
      <div className="card-header">
        <h2 className="card-title">
          <Compass size={20} color="var(--primary-600)" />
          Body Measurements (Centimeters)
        </h2>
      </div>

      <div className="card-body">
        {/* Silhouette Type / Gender Switch */}
        <div style={{ marginBottom: '1.5rem' }}>
          <label style={{ fontSize: '0.85rem', fontWeight: 700, color: 'var(--text-primary)', display: 'block', marginBottom: '0.5rem' }}>
            Model Anatomy & Silhouette Style:
          </label>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.75rem' }}>
            <button
              type="button"
              className={`btn ${isMale ? 'btn-primary' : 'btn-secondary'}`}
              style={{ justifyContent: 'center', padding: '0.75rem 1rem' }}
              onClick={() => handleGenderSwitch('masculine')}
              id="gender-btn-male"
            >
              <User size={18} />
              <div style={{ textAlign: 'left' }}>
                <div style={{ fontWeight: 700, fontSize: '0.92rem' }}>Male Model</div>
                <div style={{ fontSize: '0.74rem', opacity: 0.85 }}>Natural Adult Proportions</div>
              </div>
            </button>

            <button
              type="button"
              className={`btn ${!isMale ? 'btn-primary' : 'btn-secondary'}`}
              style={{ justifyContent: 'center', padding: '0.75rem 1rem' }}
              onClick={() => handleGenderSwitch('feminine')}
              id="gender-btn-female"
            >
              <User size={18} />
              <div style={{ textAlign: 'left' }}>
                <div style={{ fontWeight: 700, fontSize: '0.92rem' }}>Female Model</div>
                <div style={{ fontSize: '0.74rem', opacity: 0.85 }}>Natural Adult Proportions</div>
              </div>
            </button>
          </div>
        </div>

        {/* Quick Sizing Presets */}
        <div style={{ marginBottom: '1.25rem' }}>
          <div style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-secondary)', marginBottom: '0.4rem' }}>
            Quick Sizing Presets ({isMale ? 'Male' : 'Female'}):
          </div>
          <div style={{ display: 'flex', gap: '0.4rem', flexWrap: 'wrap' }}>
            {Object.entries(PRESETS)
              .filter(([_, p]) => (isMale ? p.values.gender_presentation === 'masculine' : p.values.gender_presentation === 'feminine'))
              .map(([key, p]) => (
                <button
                  key={key}
                  className="btn btn-secondary btn-sm"
                  onClick={() => applyPreset(key)}
                  title={p.desc}
                >
                  <Bookmark size={12} />
                  {p.label}
                </button>
              ))}
          </div>
        </div>

        {/* Measuring Tip Banner */}
        <div style={{ background: 'var(--primary-50)', border: '1px solid var(--primary-100)', borderRadius: 'var(--radius-md)', padding: '0.85rem 1rem', marginBottom: '1.5rem', display: 'flex', gap: '0.75rem', alignItems: 'flex-start' }}>
          <HelpCircle size={18} color="var(--primary-600)" style={{ flexShrink: 0, marginTop: 2 }} />
          <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
            <strong style={{ color: 'var(--primary-700)', display: 'block', marginBottom: 2 }}>
              Anatomical Measuring Tip:
            </strong>
            Hold the measuring tape level and snug against your body without compressing. Sliders reflect
            immediately on the live body silhouette to your right.
          </div>
        </div>

        {/* 1. Height (cm) */}
        <div className="form-group">
          <div className="form-label">
            <span>Total Height</span>
            <span className="form-value-tag">{measurements.height} cm</span>
          </div>
          <div className="slider-wrapper">
            <input
              type="range"
              min="140"
              max="220"
              step="0.5"
              value={measurements.height}
              onChange={(e) => handleFieldChange('height', e.target.value)}
              id="slider-height"
            />
            <input
              type="number"
              min="140"
              max="220"
              step="0.5"
              value={measurements.height}
              onChange={(e) => handleFieldChange('height', e.target.value)}
            />
          </div>
          <div className="input-helper">Vertical height from the top of the head down to the floor/heel.</div>
        </div>

        {/* 2. Shoulder Width (cm) */}
        <div className="form-group">
          <div className="form-label">
            <span>Shoulder Width (Biacromial)</span>
            <span className="form-value-tag">{measurements.shoulder_width} cm</span>
          </div>
          <div className="slider-wrapper">
            <input
              type="range"
              min="30"
              max="65"
              step="0.5"
              value={measurements.shoulder_width}
              onChange={(e) => handleFieldChange('shoulder_width', e.target.value)}
              id="slider-shoulder"
            />
            <input
              type="number"
              min="30"
              max="65"
              step="0.5"
              value={measurements.shoulder_width}
              onChange={(e) => handleFieldChange('shoulder_width', e.target.value)}
            />
          </div>
          <div className="input-helper">Straight-line distance between left and right shoulder bone tips. Defines the upper silhouette taper.</div>
        </div>

        {/* 3. Chest Circumference (cm) */}
        <div className="form-group">
          <div className="form-label">
            <span>Chest Circumference</span>
            <span className="form-value-tag">{measurements.chest_circ} cm</span>
          </div>
          <div className="slider-wrapper">
            <input
              type="range"
              min="60"
              max="160"
              step="0.5"
              value={measurements.chest_circ}
              onChange={(e) => handleFieldChange('chest_circ', e.target.value)}
              id="slider-chest"
            />
            <input
              type="number"
              min="60"
              max="160"
              step="0.5"
              value={measurements.chest_circ}
              onChange={(e) => handleFieldChange('chest_circ', e.target.value)}
            />
          </div>
          <div className="input-helper">Horizontal circumference around the fullest part of the chest and under the armpits.</div>
        </div>

        {/* 4. Waist Circumference (cm) */}
        <div className="form-group">
          <div className="form-label">
            <span>Waist Circumference</span>
            <span className="form-value-tag">{measurements.waist_circ} cm</span>
          </div>
          <div className="slider-wrapper">
            <input
              type="range"
              min="50"
              max="150"
              step="0.5"
              value={measurements.waist_circ}
              onChange={(e) => handleFieldChange('waist_circ', e.target.value)}
              id="slider-waist"
            />
            <input
              type="number"
              min="50"
              max="150"
              step="0.5"
              value={measurements.waist_circ}
              onChange={(e) => handleFieldChange('waist_circ', e.target.value)}
            />
          </div>
          <div className="input-helper">Natural waistline circumference approximately level with the navel.</div>
        </div>

        {/* 5. Hip Circumference (cm) */}
        <div className="form-group">
          <div className="form-label">
            <span>Hip / Seat Circumference</span>
            <span className="form-value-tag">{measurements.hip_circ} cm</span>
          </div>
          <div className="slider-wrapper">
            <input
              type="range"
              min="60"
              max="160"
              step="0.5"
              value={measurements.hip_circ}
              onChange={(e) => handleFieldChange('hip_circ', e.target.value)}
              id="slider-hip"
            />
            <input
              type="number"
              min="60"
              max="160"
              step="0.5"
              value={measurements.hip_circ}
              onChange={(e) => handleFieldChange('hip_circ', e.target.value)}
            />
          </div>
          <div className="input-helper">Horizontal circumference around the fullest part of the hips and buttocks.</div>
        </div>

        {/* Optional Proportions Section */}
        <div style={{ marginTop: '1.5rem', paddingTop: '1.25rem', borderTop: '1px solid var(--border-subtle)' }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.75rem' }}>
            <span style={{ fontSize: '0.85rem', fontWeight: 700, color: 'var(--text-secondary)' }}>
              Additional Proportion Details (Optional)
            </span>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
            <div>
              <label style={{ fontSize: '0.8rem', fontWeight: 600, display: 'block', marginBottom: 4 }}>
                Arm Length (cm)
              </label>
              <input
                type="number"
                min="40"
                max="90"
                style={{ width: '100%' }}
                value={measurements.arm_length || 64}
                onChange={(e) => handleFieldChange('arm_length', e.target.value)}
              />
            </div>

            <div>
              <label style={{ fontSize: '0.8rem', fontWeight: 600, display: 'block', marginBottom: 4 }}>
                Torso Length (cm)
              </label>
              <input
                type="number"
                min="35"
                max="80"
                style={{ width: '100%' }}
                value={measurements.torso_length || 57}
                onChange={(e) => handleFieldChange('torso_length', e.target.value)}
              />
              <div className="input-helper">Vertical distance from the shoulder bone tip to the fullest hip level.</div>
            </div>
          </div>
        </div>

        <details style={{ marginTop: '1rem' }}>
          <summary style={{ cursor: 'pointer', fontSize: '0.85rem', fontWeight: 700 }}>
            Torso widths and depths (optional)
          </summary>
          <p className="input-helper" id="torso-dimensions-help" style={{ marginBottom: '0.75rem' }}>
            Measure straight across or front to back at the same level as the circumference.
            Leave blank to estimate. A measured width sets the front outline.
          </p>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: '0.75rem 1rem' }}>
            {TORSO_SECTIONS.flatMap(([region, label]) => (['width', 'depth'] as const).map((dimension) => {
              const field = `${region}_${dimension}` as const;
              return (
                <label key={field} style={{ display: 'grid', gap: '0.25rem', fontSize: '0.8rem' }}>
                  {`${label} ${dimension} (cm)`}
                  <input
                    type="number"
                    min={dimension === 'width' ? 10 : 0.1}
                    step="0.1"
                    value={measurements[field] ?? ''}
                    aria-describedby="torso-dimensions-help"
                    onChange={({ currentTarget }) => handleFieldChange(
                      field, currentTarget.value === '' ? undefined : currentTarget.valueAsNumber,
                    )}
                  />
                </label>
              );
            }))}
          </div>
        </details>

        {/* Action Button */}
        <div style={{ marginTop: '1.75rem', display: 'flex', justifyContent: 'flex-end', gap: '0.75rem' }}>
          <button
            className="btn btn-primary"
            onClick={onSaveToRoom}
            id="save-measurements-btn"
          >
            <CheckCircle2 size={16} />
            <span>Save Measurements & Proceed to Fitting</span>
          </button>
        </div>
      </div>
    </div>
  );
};
