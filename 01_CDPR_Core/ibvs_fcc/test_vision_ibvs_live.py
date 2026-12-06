"""
Live IBVS Visual Verification Tool (HP w300 720p Web Streamer).

Object-oriented architecture:
  - ThreadedHTTPServer      : Multi-threaded HTTP server with SO_REUSEADDR.
  - IBVSSubsystemDiagnostics: Self-test suite verifying OpenCV, ArUco, detector,
                              controller, camera, and JPEG encoder.
  - IBVSLiveWebMonitor      : Single-producer thread-safe capture/vision pipeline
                              serving live MJPEG streams, JSON telemetry, and
                              interactive goal/overlay controls to multiple browser tabs
                              without concurrent cv2.VideoCapture race conditions.
"""

from __future__ import annotations

import os
# Limit OpenMP threads to avoid libgomp race conditions on Jetson
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from socketserver import ThreadingMixIn
import sys
import threading
import time
from typing import Any, Dict, Optional, Sequence

import cv2
cv2.setNumThreads(0)
import numpy as np


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    """Multi-threaded HTTP server allowing multiple browser tabs to connect simultaneously."""
    daemon_threads = True
    allow_reuse_address = True


HTML_DASHBOARD = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>GRAVITAS IBVS &bull; Mission Control</title>
    <style>
        :root {
            --bg-base: #080c14;
            --bg-card: #0f172a;
            --bg-card-sub: #1e293b;
            --border-dim: #1e293b;
            --border-glow: #334155;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --text-dim: #64748b;
            --accent-cyan: #38bdf8;
            --accent-emerald: #10b981;
            --accent-amber: #f59e0b;
            --accent-rose: #ef4444;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            background-color: var(--bg-base);
            color: var(--text-primary);
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            padding: 16px 20px;
            min-height: 100vh;
        }
        header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding-bottom: 12px;
            margin-bottom: 16px;
            border-bottom: 1px solid var(--border-dim);
        }
        .header-title h1 {
            font-size: 19px;
            font-weight: 700;
            color: var(--accent-cyan);
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .header-meta {
            font-size: 13px;
            color: var(--text-secondary);
            font-family: monospace;
            display: flex;
            gap: 16px;
        }
        .grid-layout {
            display: grid;
            grid-template-columns: minmax(580px, 1.25fr) minmax(380px, 0.75fr);
            gap: 18px;
            align-items: start;
        }
        @media (max-width: 1060px) {
            .grid-layout { grid-template-columns: 1fr; }
        }
        .video-card {
            background: var(--bg-card);
            border: 1px solid var(--border-dim);
            border-radius: 12px;
            padding: 12px;
            box-shadow: 0 8px 24px rgba(0,0,0,0.4);
        }
        .video-card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 10px;
            padding: 0 4px;
        }
        .video-card-title {
            font-size: 12px;
            font-weight: 700;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        .stream-wrapper {
            position: relative;
            background: #000;
            border-radius: 8px;
            overflow: hidden;
            border: 1px solid #1e293b;
            aspect-ratio: 16 / 9;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .stream-wrapper img {
            width: 100%;
            height: 100%;
            object-fit: contain;
            display: block;
        }
        .stream-overlay-pill {
            position: absolute;
            top: 12px;
            left: 12px;
            background: rgba(15, 23, 42, 0.85);
            backdrop-filter: blur(6px);
            border: 1px solid rgba(255,255,255,0.12);
            padding: 4px 10px;
            border-radius: 20px;
            font-size: 12px;
            font-family: monospace;
            display: flex;
            align-items: center;
            gap: 7px;
        }
        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: var(--accent-emerald);
            box-shadow: 0 0 8px var(--accent-emerald);
            animation: pulse 2s infinite;
        }
        @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.35; } }
        .toolbar {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 12px;
        }
        .btn {
            background: var(--bg-card-sub);
            color: var(--text-primary);
            border: 1px solid var(--border-glow);
            padding: 8px 12px;
            border-radius: 8px;
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.15s ease;
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }
        .btn:hover {
            background: #273549;
            border-color: var(--accent-cyan);
            transform: translateY(-1px);
        }
        .btn-primary {
            background: #0369a1;
            border-color: #0284c7;
        }
        .btn-primary:hover {
            background: #0284c7;
        }
        .telemetry-stack {
            display: flex;
            flex-direction: column;
            gap: 12px;
        }
        .telemetry-card {
            background: var(--bg-card);
            border: 1px solid var(--border-dim);
            border-radius: 12px;
            padding: 14px 16px;
            box-shadow: 0 4px 16px rgba(0,0,0,0.25);
        }
        .card-label {
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 1.1px;
            color: var(--text-dim);
            margin-bottom: 8px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .badge {
            display: inline-block;
            padding: 3px 8px;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.5px;
            text-transform: uppercase;
            font-family: monospace;
        }
        .badge-success { background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.4); }
        .badge-info { background: rgba(56, 189, 248, 0.2); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.4); }
        .badge-warning { background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.4); }
        .badge-danger { background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.4); }
        .metric-hero {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            margin: 4px 0;
        }
        .metric-hero-val {
            font-size: 32px;
            font-weight: 800;
            font-family: monospace;
            color: #f1f5f9;
        }
        .metric-hero-unit {
            font-size: 15px;
            color: var(--text-secondary);
            font-weight: 500;
            margin-left: 4px;
        }
        .metric-sub {
            font-size: 12px;
            color: var(--text-secondary);
            display: flex;
            justify-content: space-between;
            margin-top: 2px;
            font-family: monospace;
        }
        .range-track {
            position: relative;
            background: #1e293b;
            height: 12px;
            border-radius: 6px;
            margin: 10px 0 6px 0;
            overflow: visible;
        }
        .range-tol-zone {
            position: absolute;
            top: 0;
            bottom: 0;
            background: rgba(16, 185, 129, 0.35);
            border-left: 2px solid var(--accent-emerald);
            border-right: 2px solid var(--accent-emerald);
            border-radius: 2px;
        }
        .range-indicator {
            position: absolute;
            top: -3px;
            width: 6px;
            height: 18px;
            background: #fff;
            border-radius: 3px;
            box-shadow: 0 0 8px #fff;
            transform: translateX(-50%);
            transition: left 0.08s ease;
        }
        .range-labels {
            display: flex;
            justify-content: space-between;
            font-size: 10px;
            font-family: monospace;
            color: var(--text-dim);
        }
        .metric-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 6px 0;
            border-bottom: 1px solid rgba(255,255,255,0.05);
            font-size: 13px;
        }
        .metric-row:last-child { border-bottom: none; }
        .metric-label { color: var(--text-secondary); }
        .metric-value { font-family: monospace; font-weight: 600; color: var(--text-primary); }
        .progress-bar-bg {
            background: #1e293b;
            height: 6px;
            border-radius: 3px;
            overflow: hidden;
            margin-top: 4px;
        }
        .progress-bar-fill {
            background: var(--accent-cyan);
            height: 100%;
            width: 0%;
            transition: width 0.1s ease;
        }
        .vel-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 8px;
            margin-top: 8px;
        }
        .vel-box {
            background: var(--bg-card-sub);
            border: 1px solid var(--border-dim);
            border-radius: 8px;
            padding: 8px;
            text-align: center;
        }
        .vel-axis {
            font-size: 11px;
            font-weight: 700;
            color: var(--text-dim);
        }
        .vel-val {
            font-size: 15px;
            font-weight: 700;
            font-family: monospace;
            color: var(--accent-cyan);
            margin: 2px 0 4px 0;
        }
        .vel-meter-bg {
            background: #0b1120;
            height: 4px;
            border-radius: 2px;
            overflow: hidden;
            position: relative;
        }
        .vel-meter-bar {
            background: var(--accent-cyan);
            height: 100%;
            width: 50%;
            transition: width 0.08s ease;
        }
    </style>
</head>
<body>
    <header>
        <div class="header-title">
            <h1>GRAVITAS IBVS &bull; MISSION CONTROL</h1>
        </div>
        <div class="header-meta">
            <span>PLATFORM: JETSON ORIN NANO</span>
            <span>USB: 192.168.55.1</span>
            <span id="fpsMeta">FPS: --</span>
        </div>
    </header>

    <div id="dockingToast" style="display:none; margin-bottom:16px; background:linear-gradient(90deg, rgba(16,185,129,0.35), rgba(6,182,212,0.35)); border:2px solid var(--accent-emerald); border-radius:10px; padding:12px 18px; text-align:center; font-weight:800; font-size:16px; color:#34d399; letter-spacing:1px; box-shadow:0 0 24px rgba(16,185,129,0.45); animation:pulse 1.5s infinite;">
        &#128640; DOCKING ACHIEVED! TARGET ALIGNED WITHIN STANDOFF TOLERANCE
    </div>

    <div class="grid-layout">
        <div class="video-card">
            <div class="video-card-header">
                <span class="video-card-title">Live Optical Sensor (Unobstructed Clean Video)</span>
                <span id="overlayStatus" style="font-size:11px; color:var(--text-dim); font-family:monospace;">OVERLAY: ACTIVE</span>
            </div>
            <div class="stream-wrapper">
                <img id="videoStream" src="/stream.mjpg" alt="Live Camera Stream" />
                <div class="stream-overlay-pill">
                    <div class="status-dot"></div>
                    <span id="pillFps">720p &bull; 30 FPS</span>
                </div>
            </div>
            <div class="toolbar">
                <button class="btn btn-primary" onclick="actionApi('/save_goal')">&#127919; Save Goal s*</button>
                <button class="btn" onclick="actionApi('/reset_goal')">&#8634; Reset Goal</button>
                <button id="btnOverlay" class="btn" onclick="toggleOverlay()">&#128065; Feature Vectors: ON</button>
                <button id="btnFlip" class="btn" onclick="toggleFlip()">&#128257; Invert 180&deg;</button>
                <button id="btnVoice" class="btn" onclick="toggleVoice()">&#128266; Voice: ON</button>
                <button class="btn" onclick="fullscreenVideo()">&#9974; Fullscreen</button>
            </div>
        </div>

        <div class="telemetry-stack">
            <div class="telemetry-card">
                <div class="card-label">
                    <span>Flight Guidance State</span>
                    <span id="scaleBadge" class="badge badge-info">OUTER_ONLY</span>
                </div>
                <div style="display:flex; justify-content:space-between; align-items:center; margin-top:4px;">
                    <span id="statusBadge" class="badge badge-info" style="font-size:13px; padding:6px 12px;">IBVS ACTIVE</span>
                    <span id="dockedBadge" class="badge badge-warning">APPROACHING</span>
                </div>
            </div>

            <div class="telemetry-card">
                <div class="card-label">
                    <span>Standoff Z-Axis Depth</span>
                    <span id="tolBadge" class="badge badge-warning">CHECKING...</span>
                </div>
                <div class="metric-hero">
                    <div>
                        <span id="standoffVal" class="metric-hero-val">---</span>
                        <span class="metric-hero-unit">mm</span>
                    </div>
                    <div style="text-align:right;">
                        <span style="font-size:11px; color:var(--text-dim); font-family:monospace;">OFFSET &Delta;Z</span><br>
                        <span id="deltaVal" style="font-family:monospace; font-size:16px; font-weight:700; color:var(--accent-cyan);">-- mm</span>
                    </div>
                </div>
                <div class="metric-sub">
                    <span>Target: <b id="targetZVal">65 mm</b></span>
                    <span>Tolerance: <b id="tolRangeVal">&plusmn;18.5 mm (46.5 - 83.5 mm)</b></span>
                </div>
                <div class="range-track">
                    <div id="tolZone" class="range-tol-zone" style="left:14.7%; width:20.6%;"></div>
                    <div id="rangeIndicator" class="range-indicator" style="left:25.0%;"></div>
                </div>
                <div class="range-labels">
                    <span>20 mm</span>
                    <span style="color:var(--accent-emerald);">Nominal [46.5 - 83.5]</span>
                    <span>200 mm</span>
                </div>
            </div>

            <div class="telemetry-card">
                <div class="card-label">
                    <span>Target Distance Vector (Camera Frame)</span>
                    <span id="range3dBadge" class="badge badge-info">3D: -- mm</span>
                </div>
                <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:8px; margin-top:4px;">
                    <div class="vel-box">
                        <div class="vel-axis">X (Starboard)</div>
                        <div id="distXVal" class="vel-val">+0.0</div>
                        <div style="font-size:10px; color:var(--text-dim);">mm</div>
                    </div>
                    <div class="vel-box">
                        <div class="vel-axis">Y (Nadir)</div>
                        <div id="distYVal" class="vel-val">+0.0</div>
                        <div style="font-size:10px; color:var(--text-dim);">mm</div>
                    </div>
                    <div class="vel-box">
                        <div class="vel-axis">Z (Standoff)</div>
                        <div id="distZVal" class="vel-val" style="color:var(--accent-emerald);">65.0</div>
                        <div style="font-size:10px; color:var(--text-dim);">mm</div>
                    </div>
                </div>
            </div>

            <div class="telemetry-card">
                <div class="card-label">
                    <span>Optical Feature Alignment</span>
                    <span id="rmsBadge" class="badge badge-success">&lt; 3.5 px TARGET</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">RMS Tracking Error</span>
                    <span id="rmsVal" class="metric-value">-- px</span>
                </div>
                <div class="progress-bar-bg">
                    <div id="rmsBar" class="progress-bar-fill" style="width:0%;"></div>
                </div>
                <div class="metric-row" style="margin-top:8px;">
                    <span class="metric-label">Scale Blending Weight w(Z)</span>
                    <span id="wBlendVal" class="metric-value">1.00</span>
                </div>
                <div class="progress-bar-bg">
                    <div id="wBlendBar" class="progress-bar-fill" style="width:100%; background:var(--accent-emerald);"></div>
                </div>
                <div class="metric-row" style="margin-top:8px;">
                    <span class="metric-label">FOV Margin &Phi;(Z)</span>
                    <span id="phiVal" class="metric-value">+1.00</span>
                </div>
            </div>

            <div class="telemetry-card">
                <div class="card-label">
                    <span>Commanded Twist (50 Hz Safety Clamped)</span>
                    <span style="font-family:monospace; font-size:10px; color:var(--text-dim);">&plusmn;35 mm/s | &plusmn;15 deg/s</span>
                </div>
                <div class="vel-grid">
                    <div class="vel-box">
                        <div class="vel-axis">Vx (Forward)</div>
                        <div id="vxVal" class="vel-val">+0.0</div>
                        <div class="vel-meter-bg"><div id="vxBar" class="vel-meter-bar"></div></div>
                    </div>
                    <div class="vel-box">
                        <div class="vel-axis">Vy (Lateral)</div>
                        <div id="vyVal" class="vel-val">+0.0</div>
                        <div class="vel-meter-bg"><div id="vyBar" class="vel-meter-bar"></div></div>
                    </div>
                    <div class="vel-box">
                        <div class="vel-axis">Vz (Vertical)</div>
                        <div id="vzVal" class="vel-val">+0.0</div>
                        <div class="vel-meter-bg"><div id="vzBar" class="vel-meter-bar"></div></div>
                    </div>
                </div>
                <div class="vel-grid" style="margin-top:6px;">
                    <div class="vel-box">
                        <div class="vel-axis">Wx (Roll)</div>
                        <div id="wxVal" class="vel-val">+0.0</div>
                        <div class="vel-meter-bg"><div id="wxBar" class="vel-meter-bar"></div></div>
                    </div>
                    <div class="vel-box">
                        <div class="vel-axis">Wy (Pitch)</div>
                        <div id="wyVal" class="vel-val">+0.0</div>
                        <div class="vel-meter-bg"><div id="wyBar" class="vel-meter-bar"></div></div>
                    </div>
                    <div class="vel-box">
                        <div class="vel-axis">Wz (Yaw)</div>
                        <div id="wzVal" class="vel-val">+0.0</div>
                        <div class="vel-meter-bg"><div id="wzBar" class="vel-meter-bar"></div></div>
                    </div>
                </div>
                <div class="metric-row" style="margin-top:10px; padding-top:6px; border-top:1px solid rgba(255,255,255,0.08);">
                    <span class="metric-label">Integrated Yaw (|&psi;| &le; 10.0&deg;)</span>
                    <span id="yawVal" class="metric-value">0.0&deg;</span>
                </div>
            </div>
        </div>
    </div>

    <script>
        let wasDocked = false;
        let voiceEnabled = true;
        let audioUnlocked = false;

        function unlockAudio() {
            audioUnlocked = true;
            if ('speechSynthesis' in window) {
                window.speechSynthesis.resume();
            }
        }
        document.addEventListener('click', unlockAudio);
        document.addEventListener('touchstart', unlockAudio);

        function playDockedChime() {
            try {
                const ctx = new (window.AudioContext || window.webkitAudioContext)();
                const notes = [523.25, 659.25, 783.99, 1046.50];
                const t0 = ctx.currentTime;
                notes.forEach((freq, idx) => {
                    const osc = ctx.createOscillator();
                    const gain = ctx.createGain();
                    osc.type = 'triangle';
                    osc.frequency.setValueAtTime(freq, t0 + idx * 0.1);
                    gain.gain.setValueAtTime(0.35, t0 + idx * 0.1);
                    gain.gain.exponentialRampToValueAtTime(0.001, t0 + idx * 0.1 + 0.28);
                    osc.connect(gain);
                    gain.connect(ctx.destination);
                    osc.start(t0 + idx * 0.1);
                    osc.stop(t0 + idx * 0.1 + 0.3);
                });
            } catch (e) {}
        }

        function speakDocking() {
            playDockedChime();
            if (voiceEnabled && 'speechSynthesis' in window) {
                try {
                    window.speechSynthesis.cancel();
                    const msg = new SpeechSynthesisUtterance("Docked! Docked! Docked!");
                    msg.rate = 1.0;
                    msg.pitch = 1.1;
                    msg.volume = 1.0;
                    window.speechSynthesis.speak(msg);
                } catch (e) {}
            }
        }

        function toggleVoice() {
            voiceEnabled = !voiceEnabled;
            const btn = document.getElementById('btnVoice');
            if (btn) btn.innerHTML = voiceEnabled ? '&#128266; Voice: ON' : '&#128263; Voice: OFF';
            if (voiceEnabled) {
                playDockedChime();
                if ('speechSynthesis' in window) {
                    try {
                        const testMsg = new SpeechSynthesisUtterance("Voice enabled. Docked voice alert active.");
                        window.speechSynthesis.speak(testMsg);
                    } catch (e) {}
                }
            }
        }

        function updateMeter(valId, barId, val, maxLimit) {
            const el = document.getElementById(valId);
            if (el) el.innerText = (val >= 0 ? '+' : '') + val.toFixed(1);
            const norm = Math.min(1, Math.max(-1, val / maxLimit));
            const bar = document.getElementById(barId);
            if (bar) {
                const pct = 50 + (norm * 50);
                bar.style.width = Math.max(5, Math.abs(norm * 50)) + '%';
                bar.style.marginLeft = (norm < 0 ? pct : 50) + '%';
            }
        }

        async function fetchTelemetry() {
            try {
                const res = await fetch('/telemetry');
                if (!res.ok) return;
                const d = await res.json();

                const toast = document.getElementById('dockingToast');
                if (d.docked) {
                    if (!wasDocked) {
                        wasDocked = true;
                        speakDocking();
                    }
                    if (toast) toast.style.display = 'block';
                } else {
                    wasDocked = false;
                    if (toast) toast.style.display = 'none';
                }

                const statusBadge = document.getElementById('statusBadge');
                statusBadge.innerText = d.status || 'ACTIVE';
                if (d.docked) {
                    statusBadge.className = 'badge badge-success';
                } else if (d.detected) {
                    statusBadge.className = 'badge badge-info';
                } else {
                    statusBadge.className = 'badge badge-danger';
                }

                const dockedBadge = document.getElementById('dockedBadge');
                if (d.docked) {
                    dockedBadge.innerText = 'DOCKING ACHIEVED';
                    dockedBadge.className = 'badge badge-success';
                } else if (d.detected) {
                    dockedBadge.innerText = 'CONVERGING';
                    dockedBadge.className = 'badge badge-info';
                } else {
                    dockedBadge.innerText = 'SEARCHING TARGET';
                    dockedBadge.className = 'badge badge-warning';
                }

                document.getElementById('scaleBadge').innerText = d.track_scale || 'SEARCHING';
                document.getElementById('fpsMeta').innerText = 'FPS: ' + (d.fps || 0).toFixed(1);
                document.getElementById('pillFps').innerText = '720p \u2022 ' + (d.fps || 0).toFixed(1) + ' FPS';

                const zMm = d.standoff_z_mm || 0;
                const targetZ = d.standoff_target_mm || 65.0;
                const tol = d.standoff_tol_mm || 18.5;
                const deltaZ = d.standoff_delta_mm || 0;

                document.getElementById('standoffVal').innerText = zMm.toFixed(1);
                document.getElementById('targetZVal').innerText = targetZ.toFixed(0) + ' mm';
                document.getElementById('tolRangeVal').innerText = '\u00b1' + tol.toFixed(1) + ' mm (' + (targetZ - tol).toFixed(1) + ' - ' + (targetZ + tol).toFixed(1) + ' mm)';
                document.getElementById('deltaVal').innerText = (deltaZ >= 0 ? '+' : '') + deltaZ.toFixed(1) + ' mm';

                const tolBadge = document.getElementById('tolBadge');
                if (d.standoff_in_tol) {
                    tolBadge.innerText = 'IN TOLERANCE (\u00b1' + tol.toFixed(1) + ' mm)';
                    tolBadge.className = 'badge badge-success';
                } else {
                    tolBadge.innerText = 'APPROACHING (' + (deltaZ >= 0 ? '+' : '') + deltaZ.toFixed(0) + ' mm)';
                    tolBadge.className = 'badge badge-warning';
                }

                const minZ = 20.0;
                const maxZ = 200.0;
                const pctZ = Math.min(100, Math.max(0, ((zMm - minZ) / (maxZ - minZ)) * 100));
                document.getElementById('rangeIndicator').style.left = pctZ + '%';

                const tolMinPct = Math.min(100, Math.max(0, (((targetZ - tol) - minZ) / (maxZ - minZ)) * 100));
                const tolMaxPct = Math.min(100, Math.max(0, (((targetZ + tol) - minZ) / (maxZ - minZ)) * 100));
                const tolZone = document.getElementById('tolZone');
                tolZone.style.left = tolMinPct + '%';
                tolZone.style.width = (tolMaxPct - tolMinPct) + '%';

                const rms = d.rms_error_px || 0;
                document.getElementById('rmsVal').innerText = rms.toFixed(2) + ' px';
                const rmsPct = Math.min(100, (rms / 10.0) * 100);
                const rmsBar = document.getElementById('rmsBar');
                rmsBar.style.width = rmsPct + '%';
                if (rms < 3.5) {
                    rmsBar.style.background = 'var(--accent-emerald)';
                    document.getElementById('rmsBadge').className = 'badge badge-success';
                } else {
                    rmsBar.style.background = 'var(--accent-amber)';
                    document.getElementById('rmsBadge').className = 'badge badge-warning';
                }

                const dxVal = d.dist_x_mm !== undefined ? d.dist_x_mm : 0.0;
                const dyVal = d.dist_y_mm !== undefined ? d.dist_y_mm : 0.0;
                const dzVal = d.dist_z_mm !== undefined ? d.dist_z_mm : (d.standoff_z_mm || 65.0);
                const d3Val = d.dist_3d_mm !== undefined ? d.dist_3d_mm : Math.sqrt(dxVal * dxVal + dyVal * dyVal + dzVal * dzVal);
                const elDx = document.getElementById('distXVal');
                if (elDx) elDx.innerText = (dxVal >= 0 ? '+' : '') + dxVal.toFixed(1);
                const elDy = document.getElementById('distYVal');
                if (elDy) elDy.innerText = (dyVal >= 0 ? '+' : '') + dyVal.toFixed(1);
                const elDz = document.getElementById('distZVal');
                if (elDz) elDz.innerText = dzVal.toFixed(1);
                const elD3 = document.getElementById('range3dBadge');
                if (elD3) elD3.innerText = '3D: ' + d3Val.toFixed(1) + ' mm';

                const wBlend = d.w_blend !== undefined ? d.w_blend : 1.0;
                document.getElementById('wBlendVal').innerText = wBlend.toFixed(2);
                document.getElementById('wBlendBar').style.width = (wBlend * 100) + '%';

                const phi = d.phi_fov !== undefined ? d.phi_fov : 1.0;
                document.getElementById('phiVal').innerText = (phi >= 0 ? '+' : '') + phi.toFixed(2);
                if (d.fov_truncated) {
                    document.getElementById('phiVal').innerText += ' [TRUNCATED]';
                    document.getElementById('phiVal').style.color = 'var(--accent-rose)';
                } else {
                    document.getElementById('phiVal').style.color = 'var(--accent-cyan)';
                }

                updateMeter('vxVal', 'vxBar', d.vx_mms || 0, 35.0);
                updateMeter('vyVal', 'vyBar', d.vy_mms || 0, 35.0);
                updateMeter('vzVal', 'vzBar', d.vz_mms || 0, 35.0);
                updateMeter('wxVal', 'wxBar', d.wx_degps || 0, 15.0);
                updateMeter('wyVal', 'wyBar', d.wy_degps || 0, 15.0);
                updateMeter('wzVal', 'wzBar', d.wz_degps || 0, 15.0);

                if (d.integrated_pose && d.integrated_pose.yaw_deg !== undefined) {
                    document.getElementById('yawVal').innerText = d.integrated_pose.yaw_deg.toFixed(1) + '\u00b0';
                }

                const btnOverlay = document.getElementById('btnOverlay');
                btnOverlay.innerText = d.show_overlay ? 'Feature Vectors: ON' : 'Feature Vectors: OFF';
                document.getElementById('overlayStatus').innerText = d.show_overlay ? 'OVERLAY: ACTIVE' : 'OVERLAY: CLEAN VIDEO';

                const btnFlip = document.getElementById('btnFlip');
                btnFlip.innerText = d.flip_180 ? 'Invert 180\u00b0: YES' : 'Invert 180\u00b0: NO';
            } catch (err) {}
        }

        setInterval(fetchTelemetry, 50);

        async function actionApi(url) {
            try {
                await fetch(url);
                fetchTelemetry();
            } catch (e) {}
        }

        async function toggleOverlay() {
            await actionApi('/toggle_overlay');
        }

        async function toggleFlip() {
            await actionApi('/toggle_flip');
        }

        function fullscreenVideo() {
            const img = document.getElementById('videoStream');
            if (img.requestFullscreen) {
                img.requestFullscreen();
            } else if (img.webkitRequestFullscreen) {
                img.webkitRequestFullscreen();
            }
        }
    </script>
</body>
</html>
"""


class IBVSSubsystemDiagnostics:
    """Self-diagnostic suite verifying OpenCV, ArUco, detector, controller, camera, and JPEG pipeline."""

    def __init__(self, device: int = 0, width: int = 1280, height: int = 720):
        self.device = int(device)
        self.width = int(width)
        self.height = int(height)

    def run(self) -> None:
        print("\n" + "=" * 65)
        print("  GRAVITAS LIVE IBVS SUBSYSTEM DIAGNOSTIC SUITE")
        print("=" * 65)
        print(f"Python Version: {sys.version.split()[0]}")
        print(f"Platform:       {sys.platform}")
        print(f"OpenCV Version: {cv2.__version__}")

        print("\n[Test 1/5] Checking OpenCV ArUco Module...")
        if hasattr(cv2, "aruco"):
            print("  -> cv2.aruco is PRESENT")
            try:
                if hasattr(cv2.aruco, "getPredefinedDictionary"):
                    _ = cv2.aruco.getPredefinedDictionary(0)
                    print("  -> getPredefinedDictionary(0): OK")
                elif hasattr(cv2.aruco, "Dictionary_get"):
                    _ = cv2.aruco.Dictionary_get(0)
                    print("  -> Dictionary_get(0): OK")
            except Exception as e:
                print(f"  -> Dictionary test error: {e}")

            try:
                if hasattr(cv2.aruco, "DetectorParameters_create"):
                    _ = cv2.aruco.DetectorParameters_create()
                    print("  -> DetectorParameters_create(): OK (OpenCV <= 4.6 API)")
                elif hasattr(cv2.aruco, "DetectorParameters"):
                    _ = cv2.aruco.DetectorParameters()
                    print("  -> DetectorParameters(): OK (OpenCV >= 4.7 API)")
            except Exception as e:
                print(f"  -> DetectorParameters test error: {e}")
        else:
            print("  -> cv2.aruco is NOT found in this OpenCV build!")

        print("\n[Test 2/5] Initializing Feature Detector...")
        base_dir = os.path.dirname(os.path.abspath(__file__))
        if base_dir not in sys.path:
            sys.path.insert(0, base_dir)
        cam_mat = np.eye(3, dtype=np.float64)
        dist = np.zeros((5, 1), dtype=np.float64)
        try:
            from feature_detector import DockingTargetDetector
            _ = DockingTargetDetector(cam_mat, dist, target_type="circular", outer_size_m=0.10, inner_size_m=0.02)
            print("  -> DockingTargetDetector initialized successfully!")
        except Exception as e:
            print(f"  -> DockingTargetDetector failed: {e}")

        print("\n[Test 3/5] Initializing IBVS Controller...")
        try:
            from ibvs_controller_node import IBVSControllerNode
            _ = IBVSControllerNode(
                cam_mat, standoff_depth_m=0.065, standoff_tolerance_m=0.0185, outer_size_m=0.10, inner_size_m=0.02
            )
            print("  -> IBVSControllerNode initialized successfully!")
        except Exception as e:
            print(f"  -> IBVSControllerNode failed: {e}")

        print(f"\n[Test 4/5] Testing Camera Device /dev/video{self.device}...")
        backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
        test_cap = cv2.VideoCapture(self.device, backend)
        try:
            if not test_cap.isOpened():
                print(f"  -> [FAIL] Cannot open /dev/video{self.device}!")
            else:
                test_cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                test_cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                test_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                ret, frame = test_cap.read()
                if ret and frame is not None:
                    print(f"  -> [PASS] Frame captured successfully! Shape: {frame.shape}")
                else:
                    print("  -> [WARN] Camera opened but frame read returned empty.")
        finally:
            test_cap.release()

        print("\n[Test 5/5] Testing JPEG Compression Pipeline...")
        dummy = np.zeros((720, 1280, 3), dtype=np.uint8)
        ret_enc, jpeg = cv2.imencode(".jpg", dummy, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ret_enc:
            print(f"  -> [PASS] JPEG Encoder works! (Dummy frame encoded to {len(jpeg)} bytes)")
        else:
            print("  -> [FAIL] JPEG encoding failed.")

        print("\n" + "=" * 65)
        print("  DIAGNOSTICS COMPLETE")
        print("=" * 65 + "\n")


class IBVSLiveWebMonitor:
    """
    Thread-safe live IBVS web monitor with a single dedicated capture/vision worker thread
    and a multi-client HTTP dashboard/MJPEG server.
    """

    def __init__(
        self,
        device: int = 0,
        width: int = 1280,
        height: int = 720,
        target_type: str = "circular",
        outer_size_mm: float = 100.0,
        inner_size_mm: float = 20.0,
        standoff_mm: float = 70.0,
        standoff_tol_mm: float = 18.5,
        flip_180: bool = True,
        show_overlay: bool = True,
        port: int = 8080,
        control_law: str = "LQG",
    ):
        self.control_law = str(control_law).upper()
        self.device = int(device)
        self.width = int(width)
        self.height = int(height)
        self.target_type = str(target_type)
        self.outer_size_mm = float(outer_size_mm)
        self.inner_size_mm = float(inner_size_mm)
        self.standoff_mm = float(standoff_mm)
        self.standoff_tol_mm = float(standoff_tol_mm)
        self.flip_180 = bool(flip_180)
        self.show_overlay = bool(show_overlay)
        self.port = int(port)

        self._lock = threading.Lock()
        self.cap: Optional[cv2.VideoCapture] = None
        self.detector = None
        self.controller = None
        self.latest_detection: Optional[Dict[str, Any]] = None
        self.latest_jpeg_overlay: Optional[bytes] = None
        self.latest_jpeg_clean: Optional[bytes] = None
        self.last_fps: float = 0.0
        self.last_docked_print: bool = False
        self.running: bool = False
        self._vision_thread: Optional[threading.Thread] = None
        self._server: Optional[ThreadedHTTPServer] = None

        self.latest_telemetry: Dict[str, Any] = {
            "status": "INITIALIZING",
            "detected": False,
            "docked": False,
            "fps": 0.0,
            "rms_error_px": 0.0,
            "standoff_z_mm": self.standoff_mm,
            "standoff_target_mm": self.standoff_mm,
            "standoff_tol_mm": self.standoff_tol_mm,
            "standoff_delta_mm": 0.0,
            "standoff_in_tol": False,
            "dist_x_mm": 0.0,
            "dist_y_mm": 0.0,
            "dist_z_mm": self.standoff_mm,
            "dist_3d_mm": self.standoff_mm,
            "dist_vec_mm": [0.0, 0.0, self.standoff_mm],
            "distance_vec_mm": [0.0, 0.0, self.standoff_mm],
            "vx_mms": 0.0,
            "vy_mms": 0.0,
            "vz_mms": 0.0,
            "wx_degps": 0.0,
            "wy_degps": 0.0,
            "wz_degps": 0.0,
            "track_scale": "SEARCHING",
            "w_blend": 1.0,
            "phi_fov": 1.0,
            "fov_truncated": False,
            "show_overlay": self.show_overlay,
            "flip_180": self.flip_180,
            "integrated_pose": {"x_mm": 0.0, "y_mm": 0.0, "z_mm": 0.0, "yaw_deg": 0.0},
        }

    def _controller_standoff_mm(self) -> float:
        if self.controller is None:
            return self.standoff_mm
        depth_m = getattr(self.controller, "standoff_depth_m", getattr(self.controller, "standoff_depth", self.standoff_mm / 1000.0))
        return float(depth_m) * 1000.0

    def _controller_tol_mm(self) -> float:
        if self.controller is None:
            return self.standoff_tol_mm
        return float(getattr(self.controller, "standoff_tolerance_m", self.standoff_tol_mm / 1000.0)) * 1000.0

    def toggle_overlay(self) -> bool:
        with self._lock:
            self.show_overlay = not self.show_overlay
            self.latest_telemetry["show_overlay"] = self.show_overlay
            return self.show_overlay

    def toggle_flip(self) -> bool:
        with self._lock:
            self.flip_180 = not self.flip_180
            self.latest_telemetry["flip_180"] = self.flip_180
            return self.flip_180

    def save_goal(self) -> str:
        with self._lock:
            if (
                self.controller is not None
                and self.latest_detection is not None
                and self.latest_detection.get("detected", False)
                and self.latest_detection.get("features_2d") is not None
            ):
                self.controller.desired_features = self.latest_detection["features_2d"].copy()
                msg = "Successfully saved current marker coordinates as new docking goal s*!"
                print(f"\n[IBVS] >>> {msg} <<<\n")
                return msg
            return "No marker in view to save!"

    def reset_goal(self) -> str:
        with self._lock:
            if self.controller is not None:
                self.controller.compute_ideal_docking_features()
                msg = f"Reset docking goal s* to nominal center standoff ({self._controller_standoff_mm():.0f} mm)."
                print(f"\n[IBVS] >>> {msg} <<<\n")
                return msg
            return "Controller not initialized."

    def get_telemetry_json(self) -> bytes:
        with self._lock:
            return json.dumps(
                self.latest_telemetry,
                default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o),
            ).encode("utf-8")

    def get_latest_jpeg(self, force_clean: bool = False) -> Optional[bytes]:
        with self._lock:
            if force_clean or not self.show_overlay:
                return self.latest_jpeg_clean or self.latest_jpeg_overlay
            return self.latest_jpeg_overlay or self.latest_jpeg_clean

    def _init_subsystems(self) -> bool:
        focal = (self.width / 2.0) / np.tan(np.radians(30.0))
        cam_mat = np.array([
            [focal, 0.0, self.width / 2.0],
            [0.0, focal, self.height / 2.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        dist = np.zeros((5, 1), dtype=np.float64)

        base_dir = os.path.dirname(os.path.abspath(__file__))
        calib_file = os.path.join(base_dir, "camera_calibration.npz")
        if os.path.exists(calib_file):
            try:
                data = np.load(calib_file)
                cam_mat = np.asarray(data["camera_matrix"], dtype=np.float64)
                dist = np.asarray(data["dist_coeffs"], dtype=np.float64)
                print(f"[Calib] Loaded lens calibration from {calib_file}")
            except Exception as e:
                print(f"[Calib] Warning: {e}")

        print("[Init] Initializing vision and control modules...")
        if base_dir not in sys.path:
            sys.path.insert(0, base_dir)
        try:
            from feature_detector import DockingTargetDetector
            from ibvs_controller_node import IBVSControllerNode

            self.detector = DockingTargetDetector(
                camera_matrix=cam_mat,
                dist_coeffs=dist,
                target_type=self.target_type,
                outer_size_m=self.outer_size_mm / 1000.0,
                inner_size_m=self.inner_size_mm / 1000.0,
                target_id=1,
            )
            if self.control_law == "AXIS":
                from axis_docking_controller import AxisDockingController
                self.controller = AxisDockingController(
                    camera_matrix=cam_mat,
                    target_type=self.target_type,
                    outer_size_m=self.outer_size_mm / 1000.0,
                    inner_size_m=self.inner_size_mm / 1000.0,
                    standoff_depth_m=self.standoff_mm / 1000.0,
                    standoff_tolerance_m=min(self.standoff_tol_mm, 8.0) / 1000.0,
                )
            else:
                self.controller = IBVSControllerNode(
                    camera_matrix=cam_mat,
                    target_type=self.target_type,
                    outer_size_m=self.outer_size_mm / 1000.0,
                    inner_size_m=self.inner_size_mm / 1000.0,
                    standoff_depth_m=self.standoff_mm / 1000.0,
                    standoff_tolerance_m=self.standoff_tol_mm / 1000.0,
                    control_law=self.control_law if self.control_law in ("LQG", "LQR", "PID", "ESO") else "LQG",
                )
            self.controller.set_mode("IBVS_ACTIVE")
            print("[Init] Vision and controller subsystems ready.")
        except Exception as e:
            print(f"[Init] Vision module initialization warning: {e}")
            self.detector = None
            self.controller = None

        backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
        print(f"\n[Init] Opening Camera Device /dev/video{self.device} (Backend: {'V4L2' if backend == cv2.CAP_V4L2 else 'Default'})...")
        self.cap = cv2.VideoCapture(self.device, backend)
        if not self.cap.isOpened():
            print(f"\n[ERROR] Cannot open webcam device /dev/video{self.device}!")
            print(" 1. Check if camera is connected: ls -l /dev/video*")
            print(" 2. Grant permissions: sudo chmod 666 /dev/video*")
            return False

        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        act_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        act_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        act_fps = self.cap.get(cv2.CAP_PROP_FPS)
        print(f"[Camera] Active Device {self.device}: {act_w}x{act_h} @ {act_fps:.1f} FPS")
        return True

    def _vision_worker(self) -> None:
        """Single producer thread reading frames, running detection/IBVS, and encoding JPEGs."""
        fps_timer = time.time()
        fps_count = 0
        fps_display = 30.0

        while self.running and self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret or frame is None:
                time.sleep(0.005)
                continue

            with self._lock:
                do_flip = self.flip_180
                do_overlay = self.show_overlay

            if do_flip:
                frame = cv2.rotate(frame, cv2.ROTATE_180)

            now = time.time()
            fps_count += 1
            if now - fps_timer >= 1.0:
                fps_display = fps_count / (now - fps_timer)
                self.last_fps = fps_display
                fps_count = 0
                fps_timer = now

            h, w = frame.shape[:2]
            hud = frame.copy()

            detected = False
            is_docked = False
            rms_err = 0.0
            target_z_mm = self._controller_standoff_mm()
            tol_mm = self._controller_tol_mm()
            avg_z_mm = target_z_mm
            vx_mm = vy_mm = vz_mm = 0.0
            wx = wy = wz = 0.0
            track_scale = "SEARCHING"
            w_blend = 1.0
            phi_fov = 1.0
            fov_truncated = False
            int_pose = [0.0] * 6
            detection: Dict[str, Any] = {}
            debug: Dict[str, Any] = {}

            if self.detector is not None and self.controller is not None:
                try:
                    detection = self.detector.detect(frame, annotate=True)
                    detected = bool(detection.get("detected", False))
                    if detection.get("annotated_frame") is not None:
                        hud = detection["annotated_frame"].copy()

                    if detected:
                        with self._lock:
                            twist, debug = self.controller.compute_control_step(detection, now)
                            s_star = debug.get("s_star_px", self.controller.desired_features)
                        track_scale = str(debug.get("track_scale", "OUTER"))
                        w_blend = float(debug.get("w_blend", 1.0))
                        phi_fov = float(debug.get("phi_fov", 1.0))
                        fov_truncated = bool(debug.get("fov_truncated", False))
                        rms_err = float(debug.get("tracking_error_px", 0.0))
                        is_docked = bool(debug.get("docked", False))
                        avg_z_mm = float(debug.get("standoff_z_mm", target_z_mm))
                        int_pose = list(debug.get("integrated_pose", [0.0] * 6))

                        vx_mm = float(twist[0]) * 1000.0
                        vy_mm = float(twist[1]) * 1000.0
                        vz_mm = float(twist[2]) * 1000.0
                        wx, wy, wz = float(twist[3]), float(twist[4]), float(twist[5])

                        s_curr = debug.get("s_curr_px", detection.get("features_2d"))
                        if s_star is not None:
                            for pt in s_star:
                                u_star, v_star = int(pt[0]), int(pt[1])
                                if -50 <= u_star <= w + 50 and -50 <= v_star <= h + 50:
                                    cv2.drawMarker(hud, (u_star, v_star), (0, 255, 0), cv2.MARKER_CROSS, 8, 1)
                        if s_curr is not None and s_star is not None:
                            for idx in range(min(4, len(s_curr), len(s_star))):
                                u_c, v_c = int(s_curr[idx, 0]), int(s_curr[idx, 1])
                                u_s, v_s = int(s_star[idx, 0]), int(s_star[idx, 1])
                                cv2.circle(hud, (u_c, v_c), 4, (0, 255, 0), -1)
                                cv2.arrowedLine(hud, (u_c, v_c), (u_s, v_s), (0, 255, 255), 1, tipLength=0.15)
                except Exception:
                    pass

            dx_mm = float(debug.get("dist_x_mm", detection.get("dist_x_mm", 0.0) if detected else 0.0))
            dy_mm = float(debug.get("dist_y_mm", detection.get("dist_y_mm", 0.0) if detected else 0.0))
            dz_mm = float(debug.get("dist_z_mm", avg_z_mm))
            d3_mm = float(debug.get("dist_3d_mm", np.sqrt(dx_mm ** 2 + dy_mm ** 2 + dz_mm ** 2)))

            delta_z_mm = avg_z_mm - target_z_mm
            in_tol = abs(delta_z_mm) <= tol_mm

            if detected:
                d_col = (0, 255, 0) if is_docked else ((0, 255, 200) if in_tol else (0, 220, 255))
                cv2.rectangle(hud, (10, 10), (390, 42), (18, 18, 18), -1)
                cv2.putText(
                    hud, f"DIST VEC: [{dx_mm:+5.1f}, {dy_mm:+5.1f}, {dz_mm:5.1f}] mm",
                    (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.52, d_col, 1,
                )

            if is_docked:
                status_str = "DOCKING ACHIEVED"
                if not self.last_docked_print:
                    print("\n" + "=" * 62)
                    print("  >>> [IBVS MISSION CONTROL] DOCKING ACHIEVED! <<<")
                    print(f"  Standoff Depth Z:    {avg_z_mm:.1f} mm (Target: {target_z_mm:.0f} +/- {tol_mm:.1f} mm)")
                    print(f"  RMS Feature Error:   {rms_err:.2f} px")
                    print(f"  Commanded Lin Speed: {np.linalg.norm([vx_mm, vy_mm, vz_mm]):.1f} mm/s")
                    print("=" * 62 + "\n")
            elif detected:
                status_str = f"IBVS ACTIVE [{track_scale}]"
            else:
                status_str = "TARGET SEARCH"
            self.last_docked_print = is_docked

            ok_ov, jpg_ov = cv2.imencode(".jpg", hud, [cv2.IMWRITE_JPEG_QUALITY, 80])
            ok_cl, jpg_cl = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])

            telem = {
                "status": status_str,
                "detected": bool(detected),
                "docked": bool(is_docked),
                "fps": round(fps_display, 1),
                "rms_error_px": round(rms_err, 2),
                "standoff_z_mm": round(avg_z_mm, 1),
                "standoff_target_mm": round(target_z_mm, 1),
                "standoff_tol_mm": round(tol_mm, 1),
                "standoff_delta_mm": round(delta_z_mm, 1),
                "standoff_in_tol": bool(in_tol),
                "dist_x_mm": round(dx_mm, 1),
                "dist_y_mm": round(dy_mm, 1),
                "dist_z_mm": round(dz_mm, 1),
                "dist_3d_mm": round(d3_mm, 1),
                "dist_vec_mm": [round(dx_mm, 1), round(dy_mm, 1), round(dz_mm, 1)],
                "distance_vec_mm": [round(dx_mm, 1), round(dy_mm, 1), round(dz_mm, 1)],
                "vx_mms": round(vx_mm, 1),
                "vy_mms": round(vy_mm, 1),
                "vz_mms": round(vz_mm, 1),
                "wx_degps": round(wx, 2),
                "wy_degps": round(wy, 2),
                "wz_degps": round(wz, 2),
                "track_scale": track_scale,
                "w_blend": round(w_blend, 3),
                "phi_fov": round(phi_fov, 3),
                "fov_truncated": bool(fov_truncated),
                "show_overlay": do_overlay,
                "flip_180": do_flip,
                "integrated_pose": {
                    "x_mm": round(float(int_pose[0]) * 1000.0, 1),
                    "y_mm": round(float(int_pose[1]) * 1000.0, 1),
                    "z_mm": round(float(int_pose[2]) * 1000.0, 1),
                    "yaw_deg": round(float(int_pose[5]), 2),
                },
            }

            with self._lock:
                self.latest_detection = detection
                self.latest_telemetry = telem
                if ok_ov:
                    self.latest_jpeg_overlay = jpg_ov.tobytes()
                if ok_cl:
                    self.latest_jpeg_clean = jpg_cl.tobytes()

    def _make_handler_class(self):
        monitor = self

        class IBVSStreamHandler(BaseHTTPRequestHandler):
            """HTTP MJPEG video streamer and Mission Control GUI handler."""

            def do_GET(self):
                url_path = self.path.split("?")[0]

                if url_path == "/stream.mjpg":
                    query = self.path.split("?")[1] if "?" in self.path else ""
                    force_clean = ("clean=1" in query) or ("overlay=0" in query)

                    self.send_response(200)
                    self.send_header("Age", "0")
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=--jpgboundary")
                    self.end_headers()
                    try:
                        while monitor.running:
                            jpeg_bytes = monitor.get_latest_jpeg(force_clean=force_clean)
                            if jpeg_bytes is not None:
                                self.wfile.write(b"--jpgboundary\r\n")
                                self.send_header("Content-Type", "image/jpeg")
                                self.send_header("Content-Length", str(len(jpeg_bytes)))
                                self.end_headers()
                                self.wfile.write(jpeg_bytes)
                                self.wfile.write(b"\r\n")
                            time.sleep(0.033)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        pass
                    except Exception:
                        pass

                elif url_path in ("/", "/dashboard"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(HTML_DASHBOARD.encode("utf-8"))

                elif url_path == "/telemetry":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    self.wfile.write(monitor.get_telemetry_json())

                elif url_path == "/toggle_overlay":
                    val = monitor.toggle_overlay()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"show_overlay": val}).encode("utf-8"))

                elif url_path == "/toggle_flip":
                    val = monitor.toggle_flip()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"flip_180": val}).encode("utf-8"))

                elif url_path == "/save_goal":
                    msg = monitor.save_goal()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"status": "ok", "message": msg}).encode("utf-8"))

                elif url_path == "/reset_goal":
                    msg = monitor.reset_goal()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"status": "ok", "message": msg}).encode("utf-8"))

                else:
                    self.send_error(404)

            def do_POST(self):
                self.do_GET()

            def log_message(self, format, *args):
                return

        return IBVSStreamHandler

    def run(self) -> int:
        print("=" * 65)
        print("GRAVITAS LIVE IBVS VISION & VELOCITY VERIFICATION")
        print("=" * 65)
        print(f"Requested Format: {self.width}x{self.height} @ 30 FPS (MJPG)")
        print(f"Camera Orientation: {'UPSIDE-DOWN (180 deg)' if self.flip_180 else 'NORMAL UPRIGHT'}")
        print(f"Hierarchical Target: {self.outer_size_mm:.0f} mm Outer + {self.inner_size_mm:.0f} mm Inner")
        print(f"Desired Standoff: {self.standoff_mm:.0f} mm (Tolerance: +/- {self.standoff_tol_mm:.1f} mm)")
        print(f"Video Stream Overlay: {'THIN TRACKING VECTORS' if self.show_overlay else '100% CLEAN RAW VIDEO'}")
        print("=" * 65)

        if not self._init_subsystems():
            return 1

        self.running = True
        self._vision_thread = threading.Thread(target=self._vision_worker, daemon=True)
        self._vision_thread.start()

        self._server = ThreadedHTTPServer(("0.0.0.0", self.port), self._make_handler_class())
        print("\n" + "=" * 65)
        print(f" >>> Stream active at: http://192.168.55.1:{self.port} <<<")
        print(f" Interactive Dashboard: http://192.168.55.1:{self.port}/dashboard")
        print(" Press Ctrl+C to stop streaming.")
        print("=" * 65 + "\n")

        try:
            self._server.serve_forever()
        except KeyboardInterrupt:
            print("\n[Server] Shutting down...")
        finally:
            self.stop()
        return 0

    def stop(self) -> None:
        self.running = False
        if self._server is not None:
            try:
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        if self._vision_thread is not None and self._vision_thread.is_alive():
            self._vision_thread.join(timeout=1.5)
        self._vision_thread = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        print("[Server] Camera released and server stopped.")

    @staticmethod
    def build_arg_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description="Live IBVS Verification Web Streamer (HP w300 720p)")
        parser.add_argument("--device", type=int, default=0, help="Camera device ID (default: 0)")
        parser.add_argument("--width", type=int, default=1280, help="Camera width in pixels (default: 1280)")
        parser.add_argument("--height", type=int, default=720, help="Camera height in pixels (default: 720)")
        parser.add_argument("--target-type", type=str, default="circular", choices=["circular", "square", "hierarchical"], help="Target geometry type (default: circular / ISS)")
        parser.add_argument("--outer-size", type=float, default=100.0, help="Outer diameter/width in mm (default: 100)")
        parser.add_argument("--inner-size", type=float, default=20.0, help="Inner micro-target width in mm (default: 20)")
        parser.add_argument("--marker-size", type=float, default=100.0, help="Compatibility alias for outer size (default: 100)")
        parser.add_argument("--standoff", type=float, default=70.0, help="Target standoff in mm (default: 70)")
        parser.add_argument("--standoff-tol", type=float, default=20.5, help="Standoff depth tolerance in mm (default: 20.5)")
        parser.add_argument("--control-law", type=str, default="LQG", choices=["LQG", "LQR", "PID", "ESO", "AXIS"], help="Guidance law shown in the HUD (default: LQG; AXIS = per-axis controller)")
        parser.add_argument("--flip-180", dest="flip_180", action="store_true", default=True, help="Invert video 180 degrees (default: True)")
        parser.add_argument("--upside-down", dest="flip_180", action="store_true", help="Alias for --flip-180")
        parser.add_argument("--no-flip", dest="flip_180", action="store_false", help="Disable 180-degree camera inversion")
        parser.add_argument("--show-overlay", dest="show_overlay", action="store_true", default=True, help="Show thin feature tracking vectors (default: True)")
        parser.add_argument("--clean-video", dest="show_overlay", action="store_false", help="Disable feature tracking vectors (100% clean video)")
        parser.add_argument("--port", "--web-port", type=int, default=8080, help="HTTP server port (default: 8080)")
        parser.add_argument("--diagnose", action="store_true", help="Run subsystem diagnostics and exit")
        parser.add_argument("--web", action="store_true", help="Included for backwards compatibility")
        parser.add_argument("--headless", action="store_true", help="Included for backwards compatibility")
        return parser


def run_diagnostics(args) -> None:
    """Backward-compatible wrapper invoking IBVSSubsystemDiagnostics.run()."""
    IBVSSubsystemDiagnostics(device=args.device, width=args.width, height=args.height).run()


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = IBVSLiveWebMonitor.build_arg_parser().parse_args(argv)
    if args.diagnose:
        run_diagnostics(args)
        return 0
    monitor = IBVSLiveWebMonitor(
        device=args.device,
        width=args.width,
        height=args.height,
        target_type=args.target_type,
        outer_size_mm=args.outer_size,
        inner_size_mm=args.inner_size,
        standoff_mm=args.standoff,
        standoff_tol_mm=args.standoff_tol,
        flip_180=args.flip_180,
        show_overlay=args.show_overlay,
        port=args.port,
        control_law=args.control_law,
    )
    return monitor.run()


if __name__ == "__main__":
    sys.exit(main())
