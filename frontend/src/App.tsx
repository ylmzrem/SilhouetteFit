import React, { useState, useEffect, useCallback } from 'react';
import { Header } from './components/Header';
import { Footer } from './components/Footer';
import { HeroSection } from './components/HeroSection';
import { MeasurementForm } from './components/MeasurementForm';
import { SilhouetteViewer } from './components/SilhouetteViewer';
import { GarmentGallery } from './components/GarmentGallery';
import { FittingRoom } from './components/FittingRoom';
import { TechnicalInfo } from './components/TechnicalInfo';

import type { BodyMeasurements, SilhouetteResponse, Garment, TryOnResponse } from './types';
import { api } from './services/api';
import './styles/index.css';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<string>('home');
  const [backendOnline, setBackendOnline] = useState<boolean>(false);

  // Body Measurements State (Centimeters) - Default Masculine Model
  const [measurements, setMeasurements] = useState<BodyMeasurements>({
    height: 180.0,
    chest_circ: 102.0,
    waist_circ: 82.0,
    hip_circ: 98.0,
    shoulder_width: 46.0,
    arm_length: 64.0,
    torso_length: 57.0,
    gender_presentation: 'masculine',
  });

  // Silhouette Data
  const [silhouetteData, setSilhouetteData] = useState<SilhouetteResponse | null>(null);
  const [silhouetteLoading, setSilhouetteLoading] = useState<boolean>(false);

  // Garment Catalog & Selection
  const [garments, setGarments] = useState<Garment[]>([]);
  const [selectedGarment, setSelectedGarment] = useState<Garment | null>(null);
  const [customGarment, setCustomGarment] = useState<Garment | null>(null);

  // Virtual Try-On Result
  const [tryOnResult, setTryOnResult] = useState<TryOnResponse | null>(null);
  const [tryOnLoading, setTryOnLoading] = useState<boolean>(false);
  const [appError, setAppError] = useState<string | null>(null);

  // 1. Server Health Check
  const checkServer = async () => {
    try {
      await api.checkHealth();
      setBackendOnline(true);
    } catch {
      setBackendOnline(false);
    }
  };

  useEffect(() => {
    checkServer();
    const interval = setInterval(checkServer, 10000);
    return () => clearInterval(interval);
  }, []);

  // 2. Fetch Garment Catalog
  useEffect(() => {
    const loadGarments = async () => {
      try {
        const items = await api.getGarments();
        setGarments(items);
        if (items.length > 0 && !selectedGarment) {
          setSelectedGarment(items[0]); // Select first garment by default
        }
      } catch (err: any) {
        console.warn('Failed to load catalog:', err.message);
      }
    };
    loadGarments();
  }, []);

  // 3. Update Parametric Silhouette (Debounced on Measurement Change)
  const fetchSilhouette = useCallback(async (m: BodyMeasurements) => {
    setSilhouetteLoading(true);
    try {
      const res = await api.generateSilhouette(m);
      setSilhouetteData(res);
      setAppError(null);
    } catch (err: any) {
      setAppError(err.message || 'Failed to generate silhouette');
    } finally {
      setSilhouetteLoading(false);
    }
  }, []);

  useEffect(() => {
    const debounceTimer = setTimeout(() => {
      fetchSilhouette(measurements);
    }, 150);
    return () => clearTimeout(debounceTimer);
  }, [measurements, fetchSilhouette]);

  // 4. Run Virtual Try-On (TPS Deformation)
  const handleExecuteTryOn = async (
    fitStyle: 'slim' | 'regular' | 'relaxed',
    warpSmoothness: number
  ) => {
    if (!selectedGarment) return;

    setTryOnLoading(true);
    setAppError(null);

    try {
      const isCustom = selectedGarment.id.startsWith('custom_');
      const req = {
        measurements,
        garment_id: isCustom ? undefined : selectedGarment.id,
        custom_image_base64: isCustom ? selectedGarment.image_data : undefined,
        warp_smoothness: warpSmoothness,
        fit_style: fitStyle,
      };

      const res = await api.executeTryOn(req);
      setTryOnResult(res);
    } catch (err: any) {
      setAppError(err.message || 'Failed to execute virtual try-on');
    } finally {
      setTryOnLoading(false);
    }
  };

  // Reset to default
  const handleReset = () => {
    setMeasurements({
      height: 180.0,
      chest_circ: 102.0,
      waist_circ: 82.0,
      hip_circ: 98.0,
      shoulder_width: 46.0,
      arm_length: 64.0,
      torso_length: 57.0,
      gender_presentation: 'masculine',
    });
    setTryOnResult(null);
  };

  return (
    <div className="app-container">
      {/* Top Header */}
      <Header
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        backendOnline={backendOnline}
      />

      {/* Error Notification (If any) */}
      {appError && (
        <div style={{ maxWidth: 1320, margin: '1rem auto 0', padding: '0.85rem 1.25rem', background: '#fef2f2', border: '1px solid #fecaca', borderRadius: 'var(--radius-md)', color: '#b91c1c', fontSize: '0.88rem', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <span>{appError}</span>
          <button
            onClick={() => setAppError(null)}
            style={{ background: 'none', border: 'none', color: '#b91c1c', cursor: 'pointer', fontWeight: 700 }}
          >
            ✕
          </button>
        </div>
      )}

      {/* Main Content Sections */}
      <main className="main-content">
        {/* A. Home */}
        {activeTab === 'home' && (
          <HeroSection
            onStart={() => setActiveTab('measurements')}
            onExploreTech={() => setActiveTab('technical')}
          />
        )}

        {/* B. Body Measurements */}
        {activeTab === 'measurements' && (
          <div className="two-col-layout">
            <MeasurementForm
              measurements={measurements}
              onChange={setMeasurements}
              onSaveToRoom={() => setActiveTab('fitting')}
            />
            <SilhouetteViewer
              silhouetteData={silhouetteData}
              measurements={measurements}
              isLoading={silhouetteLoading}
            />
          </div>
        )}

        {/* C. Garment Selection */}
        {activeTab === 'garments' && (
          <GarmentGallery
            garments={garments}
            selectedGarment={selectedGarment}
            customGarment={customGarment}
            onSelectGarment={setSelectedGarment}
            onUploadCustom={setCustomGarment}
            onProceedToFitting={() => setActiveTab('fitting')}
          />
        )}

        {/* D. Virtual Fitting Room */}
        {activeTab === 'fitting' && (
          <FittingRoom
            measurements={measurements}
            selectedGarment={selectedGarment}
            tryOnResult={tryOnResult}
            isLoading={tryOnLoading}
            onExecuteTryOn={handleExecuteTryOn}
            onReset={handleReset}
            onBackToMeasurements={() => setActiveTab('measurements')}
            onBackToGarments={() => setActiveTab('garments')}
          />
        )}

        {/* E. Technical Information */}
        {activeTab === 'technical' && <TechnicalInfo />}
      </main>

      {/* Footer */}
      <Footer />
    </div>
  );
};

export default App;
