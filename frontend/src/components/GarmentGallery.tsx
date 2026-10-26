import React, { useState, useRef } from 'react';
import { Upload, Shirt, Check, AlertCircle, Sparkles, Wand2 } from 'lucide-react';
import type { Garment } from '../types';
import { api } from '../services/api';

interface GarmentGalleryProps {
  garments: Garment[];
  selectedGarment: Garment | null;
  customGarment: Garment | null;
  onSelectGarment: (garment: Garment) => void;
  onUploadCustom: (garment: Garment) => void;
  onProceedToFitting: () => void;
}

const FILTERS: { value: string; label: string; categories: string[] }[] = [
  { value: 'all', label: 'All', categories: [] },
  { value: 'tops', label: 'Tops', categories: ['tshirt', 'sweater', 'shirt', 'hoodie'] },
  { value: 'pants', label: 'Trousers', categories: ['pants'] },
  { value: 'skirt', label: 'Skirts', categories: ['skirt'] },
  { value: 'dress', label: 'Dresses', categories: ['dress'] },
];

const UPLOAD_CATEGORIES: { value: string; label: string }[] = [
  { value: 'tshirt', label: 'T-Shirt (short sleeves)' },
  { value: 'shirt', label: 'Shirt (long sleeves)' },
  { value: 'sweater', label: 'Sweater / Sweatshirt' },
  { value: 'pants', label: 'Trousers / Jeans' },
  { value: 'skirt', label: 'Skirt' },
  { value: 'dress', label: 'Dress' },
];

const sizeRange = (garment: Garment) => {
  const sizes = Object.keys(garment.size_chart ?? {});
  if (sizes.length === 0) return null;
  return sizes.length === 1 ? sizes[0] : `${sizes[0]}–${sizes[sizes.length - 1]}`;
};

const GarmentCard: React.FC<{ garment: Garment; selected: boolean; onSelect: () => void }> = ({
  garment,
  selected,
  onSelect,
}) => {
  const sizes = sizeRange(garment);
  return (
    <div
      role="button"
      tabIndex={0}
      className={`garment-card ${selected ? 'selected' : ''}`}
      onClick={onSelect}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          onSelect();
        }
      }}
      id={`garment-card-${garment.id}`}
      aria-pressed={selected}
    >
      {selected && (
        <span className="garment-check">
          <Check size={14} />
        </span>
      )}
      <div className="garment-img-wrapper">
        <img src={garment.image_data} alt={garment.name} />
      </div>
      <span className={`garment-category ${garment.is_custom ? 'garment-category-custom' : ''}`}>
        {garment.category_label || garment.category}
      </span>
      <div className="garment-name">{garment.name}</div>
      <p className="garment-desc">{garment.description}</p>
      {sizes && <span className="garment-sizes">Sizes {sizes}</span>}
    </div>
  );
};

export const GarmentGallery: React.FC<GarmentGalleryProps> = ({
  garments,
  selectedGarment,
  customGarment,
  onSelectGarment,
  onUploadCustom,
  onProceedToFitting,
}) => {
  const [filter, setFilter] = useState<string>('all');
  const [uploadCategory, setUploadCategory] = useState<string>('tshirt');
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState<boolean>(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const activeFilter = FILTERS.find((f) => f.value === filter) ?? FILTERS[0];
  const filteredGarments = garments.filter(
    (g) => activeFilter.categories.length === 0 || activeFilter.categories.includes(g.category),
  );

  const handleFileProcess = async (file: File) => {
    setUploadError(null);
    const validTypes = ['image/png', 'image/jpeg', 'image/jpg', 'image/webp'];
    if (!validTypes.includes(file.type)) {
      setUploadError('You can only upload images in PNG, JPEG, or WebP format.');
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      setUploadError('File size cannot exceed 10 MB limit.');
      return;
    }

    try {
      setIsUploading(true);
      const res = await api.uploadGarment(file, uploadCategory);
      const label = UPLOAD_CATEGORIES.find((c) => c.value === res.category)?.label ?? 'Custom Upload';
      onUploadCustom({
        id: res.garment_id,
        name: file.name.replace(/\.[^/.]+$/, ''),
        category: res.category,
        category_label: `Custom · ${label}`,
        description: res.background_removed
          ? 'Background removed automatically; landmarks detected from the garment outline.'
          : 'Transparent image; landmarks detected from the garment outline.',
        image_data: res.image_data,
        control_points: res.control_points,
        is_custom: true,
        background_removed: res.background_removed,
      });
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'An error occurred while uploading image');
    } finally {
      setIsUploading(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileProcess(e.dataTransfer.files[0]);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '2rem' }}>
      {/* Top Header & Filter Controls */}
      <div className="card">
        <div className="card-header card-header-wrap">
          <h2 className="card-title">
            <Shirt size={20} color="var(--primary-600)" />
            Garment Collection & Selection
          </h2>

          <div className="filter-row">
            {FILTERS.map(({ value, label }) => (
              <button
                key={value}
                className={`btn btn-sm ${filter === value ? 'btn-primary' : 'btn-secondary'}`}
                onClick={() => setFilter(value)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="card-body">
          <p style={{ fontSize: '0.9rem', color: 'var(--text-secondary)', marginBottom: '1.25rem' }}>
            Select a garment from the catalog below, or upload your own garment image at the bottom.
            Catalog items include size charts, so the fitting room can recommend your size.
          </p>

          {/* Garments Grid */}
          <div className="garment-grid">
            {filteredGarments.map((g) => (
              <GarmentCard key={g.id} garment={g} selected={selectedGarment?.id === g.id} onSelect={() => onSelectGarment(g)} />
            ))}
            {customGarment && (
              <GarmentCard
                garment={customGarment}
                selected={selectedGarment?.id === customGarment.id}
                onSelect={() => onSelectGarment(customGarment)}
              />
            )}
          </div>
        </div>
      </div>

      {/* Custom Upload Dropzone Section */}
      <div className="card">
        <div className="card-header card-header-wrap">
          <h2 className="card-title">
            <Upload size={20} color="var(--primary-600)" />
            Upload Your Own Garment Image
          </h2>
          <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>PNG, JPEG, WebP (Max. 10 MB)</span>
        </div>

        <div className="card-body">
          <div className="form-group upload-category">
            <label className="form-label" htmlFor="upload-category">Garment type</label>
            <select
              id="upload-category"
              className="form-select"
              value={uploadCategory}
              onChange={(e) => setUploadCategory(e.target.value)}
            >
              {UPLOAD_CATEGORIES.map(({ value, label }) => (
                <option key={value} value={value}>{label}</option>
              ))}
            </select>
          </div>

          <div
            className={`upload-dropzone ${dragActive ? 'drag-active' : ''}`}
            onDragOver={(e) => { e.preventDefault(); setDragActive(true); }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            id="garment-upload-dropzone"
          >
            <input
              type="file"
              ref={fileInputRef}
              style={{ display: 'none' }}
              accept="image/png, image/jpeg, image/jpg, image/webp"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) handleFileProcess(file);
                e.target.value = ''; // allow re-uploading the same file
              }}
            />

            <div className="dropzone-icon">
              {isUploading ? <div className="spinner spinner-primary" /> : <Upload size={24} />}
            </div>

            <div style={{ fontWeight: 700, fontSize: '1rem', color: 'var(--text-primary)', marginBottom: '0.35rem' }}>
              {isUploading ? 'Removing background and extracting landmarks...' : 'Drag and drop image here or click to browse'}
            </div>
            <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)', maxWidth: 480, margin: '0 auto' }}>
              Product photos taken straight from the front work best. Plain backgrounds are
              <strong> removed automatically</strong>; transparent PNGs are used as they are.
            </p>
          </div>

          {customGarment?.background_removed && !uploadError && (
            <div className="notice notice-success">
              <Wand2 size={16} />
              <span>Background removed from <strong>{customGarment.name}</strong>. It is ready to try on.</span>
            </div>
          )}

          {uploadError && (
            <div className="notice notice-error">
              <AlertCircle size={16} />
              <span>{uploadError}</span>
            </div>
          )}

          {/* Action Bar */}
          <div className="action-bar">
            <div style={{ fontSize: '0.88rem', color: 'var(--text-secondary)' }}>
              Selected Garment: <strong>{selectedGarment ? selectedGarment.name : 'No garment selected yet'}</strong>
            </div>

            <button
              className="btn btn-primary"
              disabled={!selectedGarment}
              onClick={onProceedToFitting}
              id="proceed-to-fitting-btn"
            >
              <Sparkles size={16} />
              <span>Try in Virtual Fitting</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
