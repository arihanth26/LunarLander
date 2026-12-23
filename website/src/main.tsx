import { StrictMode, Suspense, lazy } from 'react'
import { createRoot } from 'react-dom/client'
import { HashRouter, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { useEffect } from 'react'
import './index.css'
import Home from './pages/Home'

const Arena = lazy(() => import('./pages/Arena'))
const Results = lazy(() => import('./pages/Results'))
const Failures = lazy(() => import('./pages/Failures'))
const Research = lazy(() => import('./pages/Research'))
const About = lazy(() => import('./pages/About'))

const REPO = 'https://github.com/arihanth26/LunarLander'
const NAV = [['/', 'Mission'], ['/arena', 'Agent Arena'], ['/results', 'Results'], ['/failures', 'Failure Lab'], ['/research', 'Research'], ['/about', 'About']]

function ScrollTop() {
  const { pathname } = useLocation()
  useEffect(() => { window.scrollTo(0, 0) }, [pathname])
  return null
}

function Shell() {
  return (
    <>
      <ScrollTop />
      <header style={{ position: 'sticky', top: 0, zIndex: 10, background: 'rgba(6,10,18,0.86)', backdropFilter: 'blur(10px)', borderBottom: '1px solid #1c2a3b' }}>
        <nav className="wrap" style={{ display: 'flex', alignItems: 'center', gap: 22, height: 60, overflowX: 'auto' }} aria-label="Main">
          <NavLink to="/" style={{ display: 'flex', alignItems: 'center', gap: 10, color: 'var(--text)', fontFamily: 'var(--font-display)', fontWeight: 700, fontSize: 18, whiteSpace: 'nowrap' }}>
            <svg width="22" height="22" viewBox="0 0 32 32" aria-hidden><path d="M10 19h12l-2-8h-8z" fill="#43D9F5" /><path d="M11 19l-3 6M21 19l3 6" stroke="#FFAD55" strokeWidth="2" /></svg>
            LunarPilot
          </NavLink>
          <div style={{ display: 'flex', gap: 18, marginLeft: 'auto' }}>
            {NAV.slice(1).map(([to, label]) => (
              <NavLink key={to} to={to} style={({ isActive }) => ({ color: isActive ? 'var(--cyan)' : 'var(--muted)', fontSize: 14, whiteSpace: 'nowrap', textDecoration: 'none' })}>{label}</NavLink>
            ))}
            <a href={REPO} style={{ color: 'var(--muted)', fontSize: 14, whiteSpace: 'nowrap' }}>GitHub ↗</a>
          </div>
        </nav>
      </header>
      <main>
        <Suspense fallback={<div className="wrap" style={{ padding: 80, color: 'var(--muted)' }}>Loading…</div>}>
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/arena" element={<Arena />} />
            <Route path="/results" element={<Results />} />
            <Route path="/failures" element={<Failures />} />
            <Route path="/research" element={<Research />} />
            <Route path="/about" element={<About />} />
            <Route path="*" element={<Home />} />
          </Routes>
        </Suspense>
      </main>
      <footer style={{ borderTop: '1px solid #1c2a3b', padding: '28px 0', marginTop: 40 }}>
        <div className="wrap" style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 12 }}>
          <p className="note">LunarPilot · Arihanth Jayavijayan · Georgia Institute of Technology</p>
          <p className="note">Every metric on this site is computed from recorded experiment artifacts. <a href={REPO}>Source</a></p>
        </div>
      </footer>
    </>
  )
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <HashRouter>
      <Shell />
    </HashRouter>
  </StrictMode>,
)
