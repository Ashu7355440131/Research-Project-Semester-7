import React from 'react';

export default function TopBar({ activeView, onViewChange, backendLive, modelMeta }) {
  return (
    <header className="topbar">
      <div className="topbar-left">
        <div className="brand-mark" aria-hidden="true">EL</div>
        <div className="brand-copy">
          <span className="brand-title">ErgoLift Instrumentation</span>
          <span className="brand-sub">15-Joint Biomechanics &amp; Part II Physics Console &middot; Casual ST-GCN</span>
        </div>
      </div>

      <nav className="topbar-nav" aria-label="Workspace views">
        <button
          type="button"
          className={`nav-tab ${activeView === 'monitor' ? 'active' : ''}`}
          onClick={() => onViewChange('monitor')}
        >
          Monitor &amp; Replay
        </button>
        <button
          type="button"
          className={`nav-tab ${activeView === 'validation' ? 'active' : ''}`}
          onClick={() => onViewChange('validation')}
        >
          Model &amp; Validation
        </button>
      </nav>

      <div className="topbar-right">
        <span className={`conn-indicator ${backendLive ? 'online' : 'offline'}`}>
          <span className="conn-dot" />
          {backendLive ? 'PyTorch ST-GCN Backend' : 'Offline Inference Bundle'}
        </span>
      </div>
    </header>
  );
}
