import React from 'react';
import { Sparkles, Shirt, User, Sliders, Info, Home } from 'lucide-react';

interface HeaderProps {
  activeTab: string;
  setActiveTab: (tab: string) => void;
  backendOnline: boolean;
}

export const Header: React.FC<HeaderProps> = ({ activeTab, setActiveTab, backendOnline }) => {
  return (
    <header className="header-wrapper">
      <div className="header-inner">
        {/* Logo and Brand */}
        <div className="logo-group" onClick={() => setActiveTab('home')}>
          <div className="logo-icon">
            <Sparkles size={20} />
          </div>
          <div>
            <div className="logo-text">SilhouetteFit</div>
          </div>
          <span className="logo-tag">Parametric Fitting</span>
        </div>

        {/* Main Navigation Tabs */}
        <nav className="nav-tabs">
          <button
            className={`nav-tab-btn ${activeTab === 'home' ? 'active' : ''}`}
            onClick={() => setActiveTab('home')}
          >
            <Home size={16} />
            Home
          </button>

          <button
            className={`nav-tab-btn ${activeTab === 'measurements' ? 'active' : ''}`}
            onClick={() => setActiveTab('measurements')}
          >
            <User size={16} />
            Body Measurements
          </button>

          <button
            className={`nav-tab-btn ${activeTab === 'garments' ? 'active' : ''}`}
            onClick={() => setActiveTab('garments')}
          >
            <Shirt size={16} />
            Garment Selection
          </button>

          <button
            className={`nav-tab-btn ${activeTab === 'fitting' ? 'active' : ''}`}
            onClick={() => setActiveTab('fitting')}
          >
            <Sliders size={16} />
            Virtual Fitting
          </button>

          <button
            className={`nav-tab-btn ${activeTab === 'technical' ? 'active' : ''}`}
            onClick={() => setActiveTab('technical')}
          >
            <Info size={16} />
            Technical Info
          </button>
        </nav>

        {/* Server Status Badge */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
          <span
            style={{
              width: 9,
              height: 9,
              borderRadius: '50%',
              backgroundColor: backendOnline ? '#10b981' : '#f43f5e',
              boxShadow: backendOnline ? '0 0 8px #10b981' : 'none',
              display: 'inline-block',
            }}
          />
          <span>{backendOnline ? 'Engine Active' : 'Connecting...'}</span>
        </div>
      </div>
    </header>
  );
};
