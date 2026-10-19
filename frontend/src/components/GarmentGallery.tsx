import React, { useState, useRef } from 'react';
import { Upload, Shirt, Check, AlertCircle, Sparkles } from 'lucide-react';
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

export const GarmentGallery: React.FC<GarmentGalleryProps> = ({
  garments,
  selectedGarment,
  customGarment,
  onSelectGarment,
  onUploadCustom,
  onProceedToFitting,
}) => {
  const [filter, setFilter] = useState<string>('all');
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState<boolean>(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const filteredGarments = garments.filter((g) => {
    if (filter === 'all') return true;
    return g.category === filter;
  });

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
      const res = await api.uploadGarment(file, 'tshirt');
      const customItem: Garment = {
        id: `custom_${Date.now()}`,
        name: file.name.replace(/\.[^/.]+$/, ''),
        category: 'custom',
        category_label: 'Custom Upload',
        category_tr: 'Custom Upload',
        description: 'User-uploaded custom garment image (with automatic landmarks).',
        image_data: res.image_data,
        control_points: res.control_points,
      };
      onUploadCustom(customItem);
      onSelectGarment(customItem);
    } catch (err: any) {
      setUploadError(err.message || 'An error occurred while uploading image');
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
        <div className="card-header">
          <h2 className="card-title">
            <Shirt size={20} color="var(--primary-600)" />
            Garment Collection & Selection
          </h2>

          <div style={{ display: 'flex', gap: '0.4rem' }}>
            <button
              className={`btn btn-sm ${filter === 'all' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setFilter('all')}
            >
              All
            </button>
            <button
              className={`btn btn-sm ${filter === 'tshirt' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setFilter('tshirt')}
            >
              T-Shirts
            </button>
            <button
              className={`btn btn-sm ${filter === 'sweater' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setFilter('sweater')}
            >
              Sweaters & Sweatshirts
            </button>
            <button
              className={`btn btn-sm ${filter === 'shirt' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setFilter('shirt')}
            >
              Shirts
            </button>
          </div>
        </div>

        <div className="card-body">
          <p style={{ fontSize: '0.9rem', color: 'var(--text-secondary)', marginBottom: '1.25rem' }}>
            Select a sample garment from the catalog below, or upload your own garment image at the bottom.
          </p>

          {/* Garments Grid */}
          <div className="garment-grid">
            {filteredGarments.map((g) => {
              const isSelected = selectedGarment?.id === g.id;
              return (
                <div
                  key={g.id}
                  className={`garment-card ${isSelected ? 'selected' : ''}`}
                  onClick={() => onSelectGarment(g)}
                  id={`garment-card-${g.id}`}
                >
                  {isSelected && (
                    <div
                      style={{
                        position: 'absolute',
                        top: 10,
                        right: 10,
                        width: 24,
                        height: 24,
                        borderRadius: '50%',
                        background: 'var(--primary-600)',
                        color: '#fff',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                      }}
                    >
                      <Check size={14} />
                    </div>
                  )}

                  <div className="garment-img-wrapper">
                    <img src={g.image_data} alt={g.name} />
                  </div>

                  <span className="garment-category">{g.category_label || g.category_tr || g.category}</span>
                  <div className="garment-name">{g.name}</div>
                  <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: '0.25rem' }}>
                    {g.description}
                  </p>
                </div>
              );
            })}

            {/* Custom Uploaded Garment Card */}
            {customGarment && (
              <div
                className={`garment-card ${selectedGarment?.id === customGarment.id ? 'selected' : ''}`}
                onClick={() => onSelectGarment(customGarment)}
              >
                {selectedGarment?.id === customGarment.id && (
                  <div
                    style={{
                      position: 'absolute',
                      top: 10,
                      right: 10,
                      width: 24,
                      height: 24,
                      borderRadius: '50%',
                      background: 'var(--primary-600)',
                      color: '#fff',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                    }}
                  >
                    <Check size={14} />
                  </div>
                )}
                <div className="garment-img-wrapper">
                  <img src={customGarment.image_data} alt={customGarment.name} />
                </div>
                <span className="garment-category" style={{ background: '#fef3c7', color: '#b45309' }}>
                  Custom Upload
                </span>
                <div className="garment-name">{customGarment.name}</div>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Custom Upload Dropzone Section */}
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">
            <Upload size={20} color="var(--primary-600)" />
            Upload Your Own Garment Image
          </h2>
          <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>PNG, JPEG, WebP (Max. 10 MB)</span>
        </div>

        <div className="card-body">
          <div
            className={`upload-dropzone ${dragActive ? 'drag-active' : ''}`}
            onDragOver={(e) => { e.preventDefault(); setDragActive(true); }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            id="garment-upload-dropzone"
          >
            <input
              type="file"
              ref={fileInputRef}
              style={{ display: 'none' }}
              accept="image/png, image/jpeg, image/jpg, image/webp"
              onChange={(e) => e.target.files && e.target.files[0] && handleFileProcess(e.target.files[0])}
            />

            <div className="dropzone-icon">
              {isUploading ? <div className="spinner spinner-primary" /> : <Upload size={24} />}
            </div>

            <div style={{ fontWeight: 700, fontSize: '1rem', color: 'var(--text-primary)', marginBottom: '0.35rem' }}>
              {isUploading ? 'Processing image and extracting landmarks...' : 'Drag and drop image here or click to browse'}
            </div>
            <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)', maxWidth: 460, margin: '0 auto' }}>
              For optimal quality, use <strong>transparent PNGs</strong> or photos taken straight from the front
              against a clean background.
            </p>
          </div>

          {uploadError && (
            <div style={{ marginTop: '1rem', padding: '0.75rem 1rem', background: '#fef2f2', border: '1px solid #fecaca', borderRadius: 'var(--radius-md)', color: '#991b1b', fontSize: '0.85rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <AlertCircle size={16} />
              <span>{uploadError}</span>
            </div>
          )}

          {/* Action Bar */}
          <div style={{ marginTop: '1.75rem', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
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
