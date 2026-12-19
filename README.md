# Skyguard

**Drone Detection and Command Dashboard** — an offline-capable system for defence and
emergency forces. It takes drone video (live stream, recorded footage or simulator),
detects objects with AI, and shows them on a live map for a commander.

Use cases: border and perimeter monitoring, search and rescue, disaster response,
peacekeeping support.

> **Scope limit, by design.** Skyguard has **no weapon, targeting or strike features**
> and will never have them. It observes, detects and reports. A human operator stays in
> control at all times, and the system never takes over flight control from the drone's
> own safety behaviour.

---

## Status

| Phase | Area | State |
|-------|------|-------|
| 1 | Project setup, auth, roles, audit foundation | in progress |
| 2 | Video input + YOLO detection pipeline | not started |
| 3 | Live dashboard and map | not started |
| 4 | Alerts and zones | not started |
| 5 | Drone registry, missions, MAVLink adapter | not started |
| 6 | Replay and PDF reports | not started |
| 7 | Audit log and hardening | not started |
| 8 | Demo mode | not started |
| 9 | Tests and documentation | not started |

This table is updated at the end of every phase. Nothing is marked done unless it has
actually been run and tested.

---

## Technology

| Layer | Choice |
|-------|--------|
| Frontend | React + TypeScript + Vite, Leaflet for mapping |
| Backend | Python FastAPI, WebSockets for live telemetry and detections |
| Database | PostgreSQL in production, SQLite for development and tests, Alembic migrations |
| AI | Ultralytics YOLO + OpenCV, running locally with no internet |
| Drone link | MAVLink (pymavlink) behind an adapter interface: Simulator, ArduPilot SITL, real autopilot |
| Packaging | Docker Compose, fully offline |

---

## Repository layout

```
backend/     FastAPI application, data model, services, adapters, tests
frontend/    React + TypeScript operator dashboard
ml/          Model weights, label maps, detection evaluation harness
samples/     Sample footage, offline map tiles, hand-labelled AI test set
deploy/      Docker Compose and container definitions
docs/        Architecture, API reference, presenter script, test reports
```

---

## Quick start

Full setup instructions, the demo scenario walkthrough, the presenter script, the
architecture diagram, the testing stages and the known-limitations list are added to
this README as the phases that they describe are completed.

```bash
# Backend (development, SQLite)
cd backend
python -m venv .venv
.venv/Scripts/activate        # Windows
# source .venv/bin/activate   # Linux / macOS
pip install -r requirements-dev.txt
```

---

## Safety and honesty rules this project follows

1. No simulated data is ever presented as real. Anything simulated is labelled
   **"Simulation"** on screen.
2. Every flight command requires an explicit operator confirmation, and the server
   waits for the drone to acknowledge. If there is no acknowledgement, the operator is
   told it **failed** — the app never pretends a command worked.
3. Operators and Viewers can never send flight commands. Permissions are enforced on
   every API route, not just hidden in the UI.
4. The audit log is append-only and cannot be edited or deleted from the UI.
