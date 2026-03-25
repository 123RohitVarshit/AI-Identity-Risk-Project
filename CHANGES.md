# AuthDNA — Engine Improvements Changelog

> **For**: Team handoff  
> **Author**: Rohit  
> **Date**: 25 March 2026  
> **Branch**: main  

This document covers all backend engine improvements made in this session. The project is **AuthDNA** — a multi-tenant, AI-powered identity risk scoring engine built with FastAPI + Firebase + XGBoost/Isolation Forest/Random Forest.

---

## What Was Improved

### 1. ML Engine — Weight Alignment (`engines/ml_engine.py`, `engines/risk_engine.py`)

**Problem**: The ensemble weights in `risk_engine.py` disagreed with the training-time optimal weights stored in `model_meta.json`. XGBoost (the best model, F1=0.98) was being under-weighted at 35% instead of its optimal 60%.

**Changes**:
- `risk_engine.py` — Updated `WEIGHTS` dict:
  ```python
  # Before                   # After
  "xgboost": 0.35      →     "xgboost": 0.60
  "random_forest": 0.30 →    "random_forest": 0.20
  "isolation_forest": 0.15 → "isolation_forest": 0.20
  ```
- `ml_engine.py` — Now loads `iso_ref_min` / `iso_ref_max` from `model_meta.json` at startup. Isolation Forest scores are now properly normalized across the full 0–100 range using calibrated min-max scaling, instead of the hardcoded `(raw + 0.5) * 100` heuristic that compressed output to a 34–70 band.

**Impact**: XGBoost now correctly dominates the ensemble. High-risk logins that XGBoost flags get properly high scores. IF anomaly signal is now meaningful.

---

### 2. Graph Engine — Now Live in Evaluate Pipeline (`routers/evaluate.py`, `models/schemas.py`)

**Problem**: The evaluate router had `graph_risk=0.0` hardcoded. The entire privilege graph engine (RBAC checks, lateral movement, privilege gap analysis) contributed zero to every risk score.

**Changes**:
- `evaluate.py` — Added real `GraphEngine.evaluate()` call with:
  - `role` from request payload
  - `clearance_level` from `ROLE_CLEARANCE` map
  - `resource_history` from user's DNA profile
  - Graph risk scaled 0–25 → 0–100 before feeding RiskEngine
- `schemas.py` — Added optional `role` field to `EvaluateRequest`:
  ```python
  role: str = Field(default="viewer")
  # Valid: viewer, analyst, developer, hr, manager, admin
  ```
- Login logs now include a `graph` dict: `permission_ok`, `privilege_gap`, `is_lateral_move`, `explanation`

**Impact**: RBAC violations, privilege escalation, and lateral movement are now detected and scored. A `viewer` trying `admin_panel` will get meaningfully higher risk score.

---

### 3. DNA Engine — Richer Profiling (`engines/dna_engine.py`, `engines/feature_pipeline.py`)

Four improvements to behavioral DNA profiles — all backward-compatible with existing profiles (graceful fallbacks on missing fields).

#### 3a. Login Hour Range (replaces single avg_login_hour)

**Problem**: `hour_deviation` compared current hour against a single average. An 8 AM login when avg is 10 AM got the same penalty as a 2 AM login (both 2 hours from average).

**Changes**:
- Profile now stores `login_hours` (rolling list, last 20) + derived `hour_min` / `hour_max`
- `hour_deviation` in `feature_pipeline.py` now uses range-based logic:
  - Inside `[hour_min, hour_max]` → deviation = 0
  - Outside → distance to nearest boundary / 12
  - Wrap-around handled for night-shift workers (e.g. window 22–2)
  - Falls back to avg-based formula for profiles with <3 logins

#### 3b. Day-of-Week Patterns

**Problem**: `is_weekend` was a global flag — the same for everyone. A Sunday login for a 9-to-5 employee is suspicious; for a consultant, it's normal.

**Changes**:
- Profile stores `weekday_login_counts: [Mon, Tue, Wed, Thu, Fri, Sat, Sun]`
- `typical_weekend = True` once user accumulates ≥ 2 weekend logins
- `feature_pipeline.py` personalizes `is_offhours`: if user never logs in on weekends, any weekend login forces `is_offhours = 1`
- `day_of_week` added to metadata so DNA engine can track it correctly

#### 3c. Common IP Tracking (city-level anomaly detection)

**Problem**: `country_change` only caught cross-country movement. Same-country VPN switching or corporate-to-home IP changes were invisible.

**Changes**:
- Profile stores `known_ips` (last 10 unique IPs)
- `feature_pipeline.py` computes `ip_change` (passed as metadata, not an ML feature — no model retraining needed)
- `dna_engine.py` `compute_match_score()` applies soft **-8 deduction** when IP is new but country is known
- No double-counting: if country also changed, `country_change` penalty (-25) applies separately

#### 3d. Session Count Today (burst detection)

**Problem**: `login_velocity` averaged logins over all historical days. An attacker running 20 attempts today against a user with a 100-day history appeared as velocity=0.10.

**Changes**:
- Profile stores `session_count_today` (resets daily) and `last_login_date`
- `login_velocity` now uses burst-aware formula:
  ```python
  historic_velocity = total_logins / days_active / 10
  burst_velocity = session_count_today / 5   # 5 logins/day = max
  login_velocity = max(historic_velocity, burst_velocity)
  ```
- Credential stuffing (5+ attempts/day) now immediately produces maximum velocity signal

---

## Files Changed

| File | What Changed |
|------|-------------|
| `engines/risk_engine.py` | Fixed ensemble weights (XGB: 0.60, RF: 0.20, IF: 0.20) |
| `engines/ml_engine.py` | Loads model_meta.json at startup; calibrated IF score normalization |
| `routers/evaluate.py` | GraphEngine now called on every request; step numbering updated; graph context logged |
| `models/schemas.py` | Added `role` field (optional, default="viewer") to `EvaluateRequest` |
| `engines/dna_engine.py` | Added: `login_hours`, `hour_min/max`, `weekday_login_counts`, `typical_weekend`, `known_ips`, `session_count_today`, `last_login_date` |
| `engines/feature_pipeline.py` | Range-based `hour_deviation`; personalized `is_offhours`; `ip_change` in metadata; burst-aware `login_velocity`; `day_of_week` in metadata |
| `backend/requirements.txt` | Removed duplicate `google-cloud-firestore==2.14.1` pin (firebase-admin already includes it) |
| `engines/dna_engine.py` | Added SHAP integration: `compute_match_score()` now accepts `shap_values` and `rf_score`; returns `(score, dna_factors)` tuple with per-factor breakdown |
| `routers/evaluate.py` | Added Step 3.5: SHAP inference; passes SHAP values and RF score to DNA engine; returns `dna_factors` in response |
| `models/schemas.py` | Added `DNAFactor` schema and `dna_factors` field to `EvaluateResponse` |

---

### 4. DNA Engine — SHAP Integration (`engines/dna_engine.py`, `engines/risk_engine.py`)

**Why**: The DNA engine was using rigid, static penalty values regardless of ML model insights. Features like `new_device` always got -20, even when other signals clearly indicated attack. Meanwhile, SHAP already computed exactly how much each feature contributed to the risk score — this was only used for the explainer, not for DNA scoring.

**What changed**:
- `dna_engine.py` — `compute_match_score()` now accepts `shap_values` (dict of feature → contribution) and `rf_score` (Random Forest probability)
- SHAP feature contributions now modulate behavioral penalties: if SHAP says `new_device` contributed +30 points to risk, DNA applies proportionally higher penalty (-30 vs default -20)
- Random Forest score incorporated: if RF probability > 0.7, add +10 to behavioral risk baseline (RF catches different patterns than XGBoost)
- New return field `dna_factors` with per-factor breakdown: `factor`, `shap_contribution`, `dna_penalty`, `reason`

**Impact**: DNA scoring is now ML-informed instead of rule-based. When XGBoost+RF both flag a login as suspicious via SHAP, DNA match score drops more aggressively — better alignment between behavioral and ML signals.

---

### 5. DNA Engine — Random Forest as Secondary Signal (`engines/dna_engine.py`)

**Why**: XGBoost alone was the only ML component influencing DNA match scoring. Random Forest (loaded in MLEngine but unused by DNA) catches different patterns — RF is better at some anomaly types. The risk engine already combined all three models, but DNA was operating in isolation.

**What changed**:
- Added optional `rf_score` parameter to `compute_match_score()` (0-100 probability from Random Forest)
- If `rf_score > 70`: add +10 to base risk (user behavior inconsistent with RF's learned patterns)
- If `rf_score > 85`: add +15 instead (strong RF anomaly signal)
- RF signal stacked with XGBoost: if both > 70, behavioral penalty multiplier increases by 1.5x

**Impact**: DNA match score now reflects ensemble insight, not just XGBoost. Users whose behavior triggers RF anomalies now get appropriate DNA penalties even if XGBoost was lenient.

---

## Remaining Tasks for Teammate

These are the next tasks from the project roadmap. Pick up from **1.5** and continue in order.

### Phase 1 (continued) — Core Engine Improvements

#### 1.5 Improve DNA Match Scoring ✅ DONE
Make match scoring more context-aware. Currently all deductions are rigid regardless of profile age or user history.

- [x] Weight deductions by profile confidence — newer profiles (<10 logins) penalize less
- [x] Partial match credit: known city even if country changed → reduce country_change penalty
- [x] Reduce `new_device` penalty if user has history of using 3+ devices (multi-device user)
- [x] Return match score breakdown per factor in the API response

**Files**: `engines/dna_engine.py`, `routers/evaluate.py`, `models/schemas.py`

---

#### 1.6 Load Model Config from model_meta.json
Currently weights and thresholds are partially in `model_meta.json` and partially hardcoded in Python. Consolidate them.

- [ ] Load `w_xgb`, `w_rf`, `w_iso` from `model_meta.json` in `ml_engine.py` and expose them for `risk_engine.py` to use (instead of separate hardcoded values)
- [ ] Load `threshold_f1` and `threshold_recall` from meta and use them for decision thresholds
- [ ] Log model version on every startup

**Files**: `engines/ml_engine.py`, `engines/risk_engine.py`

---

#### 1.7 Add Behavioral Biometrics to Feature Pipeline
Add support for optional typing dynamics and cursor pattern signals.

- [ ] Add optional fields to `EvaluateRequest`: `typing_avg_dwell_ms`, `typing_rhythm_variance`, `cursor_avg_speed`, `interaction_duration_ms`
- [ ] Normalize and add these as 4 features to `feature_pipeline.py` (inside the DNA profile block, so they default to 0 if not provided)
- [ ] Store biometric baselines in DNA profiles: `avg_dwell_ms`, `avg_flight_ms`, `avg_cursor_speed`
- [ ] Compare against baseline in `compute_match_score()` — deduct if significantly off

**Files**: `models/schemas.py`, `engines/feature_pipeline.py`, `engines/dna_engine.py`

> ⚠️ **Note**: These are added as additional signals in existing features rather than new ML features (to avoid retraining). Biometrics go into metadata/DNA scoring, not the 15-feature vector.

---

#### 1.8 Add Feedback Endpoint for Model Retraining
Without this, there's no way to build labeled training data from real logins.

- [ ] Create `POST /v1/feedback` router
- [ ] Request body: `{ "request_id": str, "label": "confirmed_fraud" | "false_positive" | "legitimate" }`
- [ ] Store label alongside the login log's feature vector in Firestore (`login_logs/{request_id}/label`)
- [ ] Build a utility script `scripts/export_training_data.py` that pulls `(features, label)` pairs and outputs CSV for retraining

**Files**: New `routers/feedback.py`, `services/tenant_service.py`

---

### Phase 2 — Auto-Collection & Real Integration

#### 2.1 Auto-Detect IP from Request Headers
- [ ] In `evaluate.py`: extract real client IP from `X-Forwarded-For` or `X-Real-IP` headers if `ip` field is not provided in body
- [ ] Make `ip` optional in `EvaluateRequest` (use `Optional[str] = None`)
- [ ] In `PlaygroundPage.tsx`: add "Auto-fill my IP" button

#### 2.2 Device Fingerprint Auto-Generation (Frontend)
- [ ] Create `frontend/src/lib/fingerprint.ts` — generates a hash from: canvas fingerprint + screen resolution + platform + timezone + language
- [ ] Add "Auto-fill" button to Playground that populates `device_fp` with the real fingerprint

#### 2.3 Build AuthDNA JavaScript SDK
- [ ] Create `sdk/authdna-sdk.js` — lightweight (~3KB) embeddable script
- [ ] Auto-collects: device fingerprint, user agent, timestamp, screen info
- [ ] Provides `AuthDNA.evaluate({ userId, resource, role })` method

#### 2.4 Live Login Feed on Dashboard
- [ ] Add real-time activity feed to `DashboardPage.tsx` (poll every 5s)
- [ ] Show: user, IP, country, device, risk score, decision, timestamp
- [ ] Click row to expand full risk factor breakdown

---

### Phase 3 — Model Retraining
After biometrics and feedback endpoint are in place:
- Collect labeled data + biometric baseline data from real users
- Retrain XGBoost, RF, IF on expanded feature set
- Update all `.pkl` files and `model_meta.json`
- Validate new models exceed current benchmarks (F1=0.9841, AUC=0.9993)

---

### Phase 4 — Infrastructure Fixes
Lower priority but important before production:
- Fix fake async (all Firestore calls block the event loop — wrap in `asyncio.to_thread()`)
- Cache API key validation with `TTLCache(ttl=300)` — removes 2 Firestore reads per request
- Fix usage tracking race condition — use Firestore `Increment`
- Remove hardcoded default secrets in `settings.py`
- Structured logging — replace `print()` with Python `logging` module
- Write `README.md`

---

### Phase 5 — Database Migration to Supabase (Deferred)
Migrate from Firebase/Firestore to Supabase (Postgres) for better transaction support, no race conditions by design, and generous free tier.

---

## How to Run Locally

```bash
# Backend (Python 3.11 required)
cd AuthDNA/backend
uv venv --python 3.11
.venv\Scripts\activate
uv pip install -r requirements.txt

# Create backend/.env with:
# FIREBASE_SERVICE_ACCOUNT_PATH=config/firebase_service_account.json
# FIREBASE_PROJECT_ID=your-project-id
# ADMIN_SECRET=your-secret
# API_SECRET_KEY=your-key
# MISTRAL_API_KEY=optional

python main.py   # starts on http://localhost:8000

# Frontend
cd AuthDNA/frontend
npm install
# Create frontend/.env.local with: VITE_API_BASE_URL=http://localhost:8000
npm run dev      # starts on http://localhost:5173
```

---

## Architecture Quick Reference

```
POST /v1/evaluate
    │
    ├─ 1. Auth (API key → bcrypt hash → Firestore lookup)
    ├─ 2. Rate limiting (hourly counter per tenant/tier)
    ├─ 3. Feature pipeline (5 raw inputs → 15 engineered features + metadata)
    ├─ 4. DNA Engine (behavioral profile match score 0-100)
    ├─ 5. Graph Engine ← NOW LIVE (RBAC/privilege risk 0-25 → scaled 0-100)
    ├─ 6. ML Ensemble (XGB×0.60 + RF×0.20 + IF×0.20 → weighted score)
    │       └─ scaler.pkl → iso_forest.pkl, xgb_model.pkl, rf_model.pkl
    ├─ 7. Risk Engine (weighted combine all signals → score 0-100 + decision)
    ├─ 8. LLM Explainer (Mistral AI → natural language explanation)
    ├─ 9. DNA Profile Update (async, fire-and-forget)
    └─ 10. Log + Usage tracking + Webhook
```

**Decision thresholds** (from `model_meta.json` v3):
- `≤ threshold_recall (0.61)` → ALLOW
- `≤ threshold_f1 (0.71)` → OTP
- `≤ 85` → STEPUP
- `> 85` → BLOCK
