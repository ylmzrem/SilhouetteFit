import React, { useState, useEffect, useRef } from 'react';
import { Header } from './components/Header';
import { Footer } from './components/Footer';
import { HeroSection } from './components/HeroSection';
import { MeasurementForm } from './components/MeasurementForm';
import { SilhouetteViewer } from './components/SilhouetteViewer';
import { GarmentGallery } from './components/GarmentGallery';
import { FittingRoom } from './components/FittingRoom';
import { TechnicalInfo } from './components/TechnicalInfo';

import type { BodyMeasurements, FitStyle, SilhouetteResponse, Garment, TryOnResponse } from './types';
import { api, isAbortError } from './services/api';
import './styles/index.css';

// Default Masculine Model (centimeters)
const DEFAULT_MEASUREMENTS: BodyMeasurements = {
  height: 180.0,
  chest_circ: 102.0,
  waist_circ: 82.0,
  hip_circ: 98.0,
  shoulder_width: 46.0,
  arm_length: 64.0,
  torso_length: 57.0,
  gender_presentation: 'masculine',
};
const DEFAULT_SMOOTHNESS = 0.001;
const SILHOUETTE_DEBOUNCE_MS = 150;
const TRY_ON_DEBOUNCE_MS = 200;

const messageOf = (err: unknown, fallback: string) => (err instanceof Error && err.message ? err.message : fallback);

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<string>('home');
  const [backendOnline, setBackendOnline] = useState<boolean>(false);

  const [measurements, setMeasurements] = useState<BodyMeasurements>(DEFAULT_MEASUREMENTS);

  // Silhouette Data
  const [silhouetteData, setSilhouetteData] = useState<SilhouetteResponse | null>(null);
  const [silhouetteLoading, setSilhouetteLoading] = useState<boolean>(false);

  // Garment Catalog & Selection
  const [garments, setGarments] = useState<Garment[]>([]);
  const [selectedGarment, setSelectedGarment] = useState<Garment | null>(null);
  const [customGarment, setCustomGarment] = useState<Garment | null>(null);

  // Fitting parameters (changes re-run the try-on automatically)
  const [fitStyle, setFitStyle] = useState<FitStyle>('regular');
  const [smoothness, setSmoothness] = useState<number>(DEFAULT_SMOOTHNESS);
  const [selectedSize, setSelectedSize] = useState<string | null>(null); // null = recommended size
  const [refreshToken, setRefreshToken] = useState(0);

  // Virtual Try-On Result
  const [tryOnResult, setTryOnResult] = useState<TryOnResponse | null>(null);
  const [appError, setAppError] = useState<string | null>(null);
  // Loading is derived: the try-on is busy until the request for the current inputs settles.
  const tryOnActive = activeTab === 'fitting' && selectedGarment !== null;
  const tryOnKey = JSON.stringify([selectedGarment?.id, selectedSize, fitStyle, smoothness, measurements, refreshToken]);
  const [settledTryOnKey, setSettledTryOnKey] = useState<string | null>(null);
  const tryOnLoading = tryOnActive && settledTryOnKey !== tryOnKey;
  // The silhouette PNG only depends on the measurements, so it is fetched once per body.
  const silhouetteImageCache = useRef<{ key: string; image: string } | null>(null);

  // 1. Server Health Check
  useEffect(() => {
    const checkServer = () =>
      api.checkHealth().then(() => setBackendOnline(true), () => setBackendOnline(false));
    checkServer();
    const interval = setInterval(checkServer, 10000);
    return () => clearInterval(interval);
  }, []);

  // 2. Fetch Garment Catalog
  useEffect(() => {
    api.getGarments().then(
      (items) => {
        setGarments(items);
        setSelectedGarment((current) => current ?? items[0] ?? null); // Select first garment by default
      },
      (err: unknown) => console.warn('Failed to load catalog:', messageOf(err, 'unknown error')),
    );
  }, []);

  // 3. Update Parametric Silhouette (debounced; stale requests are cancelled)
  useEffect(() => {
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      setSilhouetteLoading(true);
      try {
        setSilhouetteData(await api.generateSilhouette(measurements, controller.signal));
        setAppError(null);
      } catch (err) {
        if (!isAbortError(err)) setAppError(messageOf(err, 'Failed to generate silhouette'));
      } finally {
        if (!controller.signal.aborted) setSilhouetteLoading(false);
      }
    }, SILHOUETTE_DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [measurements]);

  // 4. Live Virtual Try-On (TPS Deformation) while the fitting room is open
  useEffect(() => {
    if (!tryOnActive || !selectedGarment) return;
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      const bodyKey = JSON.stringify(measurements);
      const cached = silhouetteImageCache.current?.key === bodyKey ? silhouetteImageCache.current : null;
      try {
        const res = await api.executeTryOn({
          measurements,
          garment_id: selectedGarment.id,
          size: selectedSize ?? undefined,
          warp_smoothness: smoothness,
          fit_style: fitStyle,
          include_silhouette: !cached,
        }, controller.signal);
        if (res.silhouette_image) silhouetteImageCache.current = { key: bodyKey, image: res.silhouette_image };
        setTryOnResult({ ...res, silhouette_image: res.silhouette_image ?? cached?.image ?? null });
        setAppError(null);
      } catch (err) {
        if (!isAbortError(err)) setAppError(messageOf(err, 'Failed to execute virtual try-on'));
      } finally {
        if (!controller.signal.aborted) setSettledTryOnKey(tryOnKey);
      }
    }, TRY_ON_DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [tryOnActive, tryOnKey, selectedGarment, selectedSize, fitStyle, smoothness, measurements]);

  const handleSelectGarment = (garment: Garment) => {
    setSelectedGarment(garment);
    setSelectedSize(null); // Start from the recommended size of the new garment
  };

  const handleUploadCustom = (garment: Garment) => {
    setCustomGarment(garment);
    handleSelectGarment(garment);
  };

  // Reset to default
  const handleReset = () => {
    setMeasurements(DEFAULT_MEASUREMENTS);
    setFitStyle('regular');
    setSmoothness(DEFAULT_SMOOTHNESS);
    setSelectedSize(null);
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
        <div className="app-error" role="alert">
          <span>{appError}</span>
          <button onClick={() => setAppError(null)} aria-label="Dismiss error">✕</button>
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
            onSelectGarment={handleSelectGarment}
            onUploadCustom={handleUploadCustom}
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
            fitStyle={fitStyle}
            onFitStyleChange={setFitStyle}
            smoothness={smoothness}
            onSmoothnessChange={setSmoothness}
            selectedSize={selectedSize}
            onSizeChange={setSelectedSize}
            onRefresh={() => setRefreshToken((n) => n + 1)}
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
