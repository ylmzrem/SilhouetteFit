import React, { useState } from 'react';
import { ChevronsLeftRight } from 'lucide-react';

interface CompareSliderProps {
  before: string;
  after: string;
  beforeLabel?: string;
  afterLabel?: string;
}

/**
 * Before / after comparison: the "after" image is revealed from the left up to the
 * handle. A transparent native range input covers the stage, so dragging, touch and
 * keyboard arrows all work without custom pointer handling.
 */
export const CompareSlider: React.FC<CompareSliderProps> = ({
  before,
  after,
  beforeLabel = 'Before',
  afterLabel = 'After',
}) => {
  const [position, setPosition] = useState(50);

  return (
    <div className="compare-slider" style={{ '--compare-pos': `${position}%` } as React.CSSProperties}>
      <img src={before} alt={beforeLabel} className="compare-img" draggable={false} />
      <img src={after} alt={afterLabel} className="compare-img compare-img-after" draggable={false} />

      <span className="compare-label compare-label-left">{afterLabel}</span>
      <span className="compare-label compare-label-right">{beforeLabel}</span>

      <div className="compare-handle" aria-hidden="true">
        <span className="compare-handle-knob">
          <ChevronsLeftRight size={16} />
        </span>
      </div>

      <input
        type="range"
        min={0}
        max={100}
        step={0.5}
        value={position}
        onChange={(e) => setPosition(Number(e.target.value))}
        className="compare-range"
        aria-label={`Drag to compare ${afterLabel.toLowerCase()} and ${beforeLabel.toLowerCase()}`}
      />
    </div>
  );
};
