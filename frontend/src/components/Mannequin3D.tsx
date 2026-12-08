import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { RotateCcw, Play, Pause } from 'lucide-react';
import type { BodyMeasurements } from '../types';
import { buildBody, bodyStats } from '../utils/body3d';

interface Mannequin3DProps {
  measurements: BodyMeasurements;
}

const VIEWS: { label: string; angle: number }[] = [
  { label: 'Front', angle: 0 },
  { label: 'Right', angle: Math.PI / 2 },
  { label: 'Back', angle: Math.PI },
  { label: 'Left', angle: -Math.PI / 2 },
];

const TARGET = new THREE.Vector3(0, 96, 0);
const DISTANCE = 430;

export const Mannequin3D: React.FC<Mannequin3DProps> = ({ measurements }) => {
  const mountRef = useRef<HTMLDivElement>(null);
  const ctx = useRef<{
    scene: THREE.Scene;
    controls: OrbitControls;
    camera: THREE.PerspectiveCamera;
    body: THREE.Group | null;
    skin: THREE.MeshPhysicalMaterial;
    hair: THREE.MeshStandardMaterial;
    goal: number | null;
  } | null>(null);
  const [autoRotate, setAutoRotate] = useState(false);

  // One-time scene setup
  useEffect(() => {
    const mount = mountRef.current!;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    mount.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;

    const camera = new THREE.PerspectiveCamera(30, 1, 1, 3000);
    camera.position.set(0, TARGET.y + 10, DISTANCE);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.copy(TARGET);
    controls.enableDamping = true;
    controls.enablePan = false;
    controls.minDistance = 160;
    controls.maxDistance = 700;
    controls.minPolarAngle = Math.PI * 0.2;
    controls.maxPolarAngle = Math.PI * 0.62;
    controls.autoRotateSpeed = 1.6;

    scene.add(new THREE.HemisphereLight(0xfff6ee, 0x8a7a70, 0.55));
    const key = new THREE.DirectionalLight(0xffffff, 2.0);
    key.position.set(-160, 320, 260);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    Object.assign(key.shadow.camera, { left: -120, right: 120, top: 230, bottom: -20, near: 10, far: 900 });
    key.shadow.bias = -0.0004;
    key.shadow.normalBias = 0.6;
    scene.add(key);
    const rim = new THREE.DirectionalLight(0xdfe8ff, 1.1);
    rim.position.set(220, 260, -300);
    scene.add(rim);
    const fill = new THREE.DirectionalLight(0xfff0e0, 0.45);
    fill.position.set(260, 120, 200);
    scene.add(fill);

    const floor = new THREE.Mesh(new THREE.CircleGeometry(140, 64), new THREE.ShadowMaterial({ opacity: 0.22 }));
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    scene.add(floor);
    const disc = new THREE.Mesh(
      new THREE.CircleGeometry(70, 64),
      new THREE.MeshStandardMaterial({ color: 0xeceae6, roughness: 0.9 }),
    );
    disc.rotation.x = -Math.PI / 2;
    disc.position.y = -0.05;
    disc.receiveShadow = true;
    scene.add(disc);

    const skin = new THREE.MeshPhysicalMaterial({
      vertexColors: true,
      roughness: 0.55,
      sheen: 0.4,
      sheenRoughness: 0.6,
      sheenColor: new THREE.Color('#ffd9c4'),
      clearcoat: 0.05,
    });
    const hair = new THREE.MeshStandardMaterial({ color: 0x1e1614, roughness: 0.42, metalness: 0.05 });

    ctx.current = { scene, controls, camera, body: null, skin, hair, goal: null };

    const resize = () => {
      const w = mount.clientWidth;
      const h = mount.clientHeight;
      renderer.setSize(w, h);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(mount);

    let frame = 0;
    const tick = () => {
      frame = requestAnimationFrame(tick);
      const c = ctx.current!;
      if (c.goal !== null) {
        const offset = camera.position.clone().sub(controls.target);
        const sph = new THREE.Spherical().setFromVector3(offset);
        let delta = c.goal - sph.theta;
        delta = Math.atan2(Math.sin(delta), Math.cos(delta));
        if (Math.abs(delta) < 0.002) c.goal = null;
        sph.theta += delta * 0.12;
        camera.position.copy(controls.target).add(new THREE.Vector3().setFromSpherical(sph));
      }
      controls.update();
      renderer.render(scene, camera);
    };
    tick();

    return () => {
      cancelAnimationFrame(frame);
      ro.disconnect();
      controls.dispose();
      pmrem.dispose();
      renderer.dispose();
      mount.removeChild(renderer.domElement);
    };
  }, []);

  // Rebuild the body whenever measurements change
  useEffect(() => {
    const c = ctx.current;
    if (!c) return;
    if (c.body) {
      c.scene.remove(c.body);
      c.body.traverse((o) => (o as THREE.Mesh).geometry?.dispose());
    }
    c.body = buildBody(measurements, c.skin, c.hair);
    c.scene.add(c.body);
  }, [measurements]);

  useEffect(() => {
    if (ctx.current) ctx.current.controls.autoRotate = autoRotate;
  }, [autoRotate]);

  const goTo = (angle: number) => {
    setAutoRotate(false);
    if (ctx.current) ctx.current.goal = angle;
  };

  const stats = bodyStats(measurements);

  return (
    <div style={{ position: 'relative', width: '100%', height: 560 }}>
      <div ref={mountRef} style={{ position: 'absolute', inset: 0, cursor: 'grab' }} />
      <div style={{ position: 'absolute', top: 8, left: 8, display: 'flex', gap: 4, flexWrap: 'wrap' }}>
        {VIEWS.map((v) => (
          <button key={v.label} className="btn btn-secondary btn-sm" onClick={() => goTo(v.angle)}>
            <span style={{ fontSize: '0.75rem' }}>{v.label}</span>
          </button>
        ))}
        <button className="btn btn-secondary btn-sm" onClick={() => setAutoRotate((a) => !a)} title="Auto-rotate">
          {autoRotate ? <Pause size={13} /> : <Play size={13} />}
        </button>
        <button className="btn btn-secondary btn-sm" onClick={() => goTo(0)} title="Reset view">
          <RotateCcw size={13} />
        </button>
      </div>
      <div
        style={{
          position: 'absolute', bottom: 8, left: 8, fontSize: '0.75rem', color: 'var(--text-muted)',
          background: 'rgba(255,255,255,0.8)', padding: '4px 8px', borderRadius: 6,
        }}
      >
        {stats.height.toFixed(0)} cm Ã‚Â· {stats.buildLabel} build Ã‚Â· drag to rotate, scroll to zoom
      </div>
    </div>
  );
};


