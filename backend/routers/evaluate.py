from fastapi import APIRouter, Depends, Request, HTTPException
from models.schemas import EvaluateRequest, EvaluateResponse, Decision
from middleware.api_key_auth import verify_api_key
from middleware.rate_limiter import check_rate_limit
from middleware.tenant_context import set_tenant
from engines.feature_pipeline import build_features
from engines.ml_engine import ml_engine, FEATURES
from engines.dna_engine import DNAEngine
from engines.risk_engine import RiskEngine
from engines.graph_engine import get_graph_engine, ROLE_CLEARANCE
from engines.llm_explainer import LLMExplainer
from engines.shap_explainer import SHAPExplainer
from services.tenant_service import TenantService
from services.usage_service import UsageService
from services.webhook_service import WebhookService
from utils.hashing import generate_request_id
from datetime import datetime
import time
import asyncio
import numpy as np

router = APIRouter(prefix="/v1", tags=["Risk Evaluation"])


@router.post("/evaluate", response_model=EvaluateResponse)
async def evaluate_login(
    request: Request,
    payload: EvaluateRequest,
    tenant: dict = Depends(verify_api_key)
):
    """
    🛡️ Evaluate a login attempt for risk.
    
    Send user signals (IP, device fingerprint, etc.) and receive:
    - **decision**: ALLOW / OTP / STEPUP / BLOCK
    - **score**: 0-100 risk score
    - **explanation**: Human-readable reason (powered by Mistral AI)
    - **risk_factors**: Detailed breakdown of risk contributors
    
    Companies should call this on every login attempt.
    
    **Response time target: <300ms**
    """
    start_time = time.time()
    request_id = generate_request_id()
    tenant_id = tenant["tenant_id"]

    # Set tenant context for this request
    set_tenant(tenant_id)

    # Check rate limit
    await check_rate_limit(request)

    try:
        # === Step 1: Get user's DNA profile (tenant-scoped) ===
        dna_profile = await DNAEngine.get_or_create_profile(
            tenant_id, payload.user_id
        )
        is_new_user = dna_profile is None

        # === Step 2: Build features from raw signals ===
        pipeline_result = await build_features(
            user_id=payload.user_id,
            ip=payload.ip,
            device_fp=payload.device_fp,
            resource=payload.resource,
            failed_attempts=payload.failed_attempts,
            timestamp=payload.timestamp,
            user_agent=payload.user_agent,
            dna_profile=dna_profile
        )

        features = pipeline_result["features"]
        metadata = pipeline_result["metadata"]
        metadata["is_new_user"] = is_new_user

        # === Step 3: ML model inference ===
        ml_scores = ml_engine.predict(features)
        
        rf_score = ml_scores.get("random_forest", 0.0)

        # === Step 3.5: SHAP feature contributions ===
        shap_values = {}
        try:
            import numpy as np
            scaler = ml_engine.scaler
            feature_array = np.array([[features.get(f, 0.0) for f in FEATURES]])
            if scaler:
                feature_array_scaled = scaler.transform(feature_array)
            else:
                feature_array_scaled = feature_array
            
            xgb_model = ml_engine.xgb_model
            if xgb_model:
                shap_exp = SHAPExplainer()
                shap_exp.load_model(xgb_model)
                shap_result = shap_exp.explain(
                    feature_vector=feature_array_scaled[0],
                    feature_names=FEATURES,
                    risk_score=ml_scores.get("xgboost", 0.0),
                    decision="",
                    xgb_probability=ml_scores.get("xgboost", 0.0) / 100.0
                )
                if shap_result and not shap_result.is_fallback:
                    for f in shap_result.all_factors:
                        shap_values[f["feature"]] = f["contribution"]
        except Exception:
            pass

        # === Step 4: DNA match score (with SHAP + RF) ===
        metadata["xgb_score"] = ml_scores.get("xgboost", 0.0)
        dna_match, dna_factors = DNAEngine.compute_match_score(
            dna_profile, features, metadata, shap_values, rf_score
        )

        # === Step 5: Graph Engine — privilege/RBAC risk ===
        role = payload.role  # passed by tenant, defaults to "viewer"
        resource_history = (
            dna_profile.get("common_resources", []) if dna_profile else []
        )
        clearance_level = ROLE_CLEARANCE.get(role, 1)

        graph_engine = get_graph_engine()
        graph_result = graph_engine.evaluate(
            user_id=payload.user_id,
            role=role,
            resource=payload.resource,
            clearance_level=clearance_level,
            resource_history=resource_history,
        )
        graph_risk = graph_result.risk_score  # 0–25, scaled to 0-100 below
        # Scale graph risk from 0–25 range → 0–100 for consistent weighting
        graph_risk_scaled = (graph_risk / 25.0) * 100

        # === Step 6: Risk scoring + decision ===
        score, decision, risk_factors = RiskEngine.compute_risk(
            ml_scores=ml_scores,
            dna_match=dna_match,
            graph_risk=graph_risk_scaled,
            features=features,
            metadata=metadata
        )

        # === Step 7: LLM explanation (Mistral AI) ===
        explanation = await LLMExplainer.explain(
            score=score,
            decision=decision.value,
            risk_factors=risk_factors,
            metadata=metadata,
            dna_match=dna_match
        )

        # === Step 8: Update DNA profile (if not blocked) ===
        if decision != Decision.BLOCK:
            asyncio.create_task(
                DNAEngine.update_profile(
                    tenant_id, payload.user_id, metadata, features
                )
            )

        # === Step 9: Log the evaluation ===
        processing_time_ms = int((time.time() - start_time) * 1000)

        log_data = {
            "request_id": request_id,
            "user_id": payload.user_id,
            "ip": payload.ip,
            "device_fp": payload.device_fp,
            "resource": payload.resource,
            "role": role,
            "score": score,
            "decision": decision.value,
            "explanation": explanation,
            "dna_match": dna_match,
            "country": metadata.get("country"),
            "city": metadata.get("city"),
            "is_new_user": is_new_user,
            "processing_time_ms": processing_time_ms,
            "ml_scores": ml_scores,
            "features": features,
            "graph": {
                "risk_score": graph_risk,
                "permission_ok": graph_result.permission_ok,
                "privilege_gap": graph_result.privilege_gap,
                "is_lateral_move": graph_result.is_lateral_move,
                "explanation": graph_result.explanation,
            }
        }

        # Fire-and-forget: log + usage tracking
        asyncio.create_task(TenantService.store_login_log(tenant_id, log_data))
        asyncio.create_task(
            UsageService.log_usage(tenant_id, decision.value, processing_time_ms, score)
        )
        asyncio.create_task(TenantService.increment_api_calls(tenant_id))

        # === Step 9: Webhook for BLOCK/STEPUP/OTP ===
        if decision in (Decision.BLOCK, Decision.STEPUP, Decision.OTP):
            webhook_url = tenant.get("webhook_url")
            if webhook_url:
                event_type = f"risk.{decision.value.lower()}"
                webhook_payload = {
                    "user_id": payload.user_id,
                    "score": score,
                    "decision": decision.value,
                    "explanation": explanation,
                    "ip": payload.ip,
                    "country": metadata.get("country"),
                    "risk_factors": [
                        {"factor": f.factor, "contribution": f.contribution}
                        for f in risk_factors
                    ]
                }
                await WebhookService.fire_and_forget(
                    webhook_url, tenant_id, event_type, webhook_payload
                )

        # === Build response ===
        return EvaluateResponse(
            decision=decision,
            score=score,
            explanation=explanation,
            risk_factors=risk_factors,
            dna_match=dna_match,
            dna_factors=dna_factors,
            is_new_user=is_new_user,
            processing_time_ms=processing_time_ms,
            request_id=request_id,
            timestamp=datetime.utcnow().isoformat()
        )

    except HTTPException:
        raise
    except Exception as e:
        processing_time_ms = int((time.time() - start_time) * 1000)
        print(f"❌ Evaluation error for tenant {tenant_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "evaluation_failed",
                "message": str(e),
                "request_id": request_id
            }
        )