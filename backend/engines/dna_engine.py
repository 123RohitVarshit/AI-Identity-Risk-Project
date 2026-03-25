# backend/engines/dna_engine.py
"""
Behavioral DNA Engine — builds and matches user identity fingerprints.
Multi-tenant: DNA profiles are stored per tenant.
"""
from typing import Dict, Optional, List
from datetime import datetime
from services.tenant_service import TenantService


class DNAEngine:
    """
    Builds a behavioral DNA profile for each user (per tenant).
    Compares current login against the profile.
    Returns a DNA match score (0-100).
    """

    @staticmethod
    async def get_or_create_profile(
        tenant_id: str,
        user_id: str
    ) -> Optional[Dict]:
        """Get existing DNA profile or return None for new user"""
        return await TenantService.get_dna_profile(tenant_id, user_id)

    @staticmethod
    def compute_match_score(
        profile: Optional[Dict],
        features: Dict,
        metadata: Dict,
        shap_values: Optional[Dict[str, float]] = None,
        rf_score: Optional[float] = None
    ) -> tuple[float, List[Dict]]:
        """
        Compare current login against DNA profile.
        Returns match score 0-100 (100 = perfect match) and per-factor breakdown.
        
        Args:
            profile: User's behavioral DNA profile
            features: Engineered features from feature_pipeline
            metadata: Additional context (IP, country, device, etc.)
            shap_values: Dict of feature -> SHAP contribution (from SHAPExplainer)
            rf_score: Random Forest probability 0-100 (from MLEngine)
        
        If no profile exists (new user), returns 50 (neutral).
        
        Returns:
            (match_score, dna_factors) — score and per-factor breakdown
        """
        if profile is None:
            return 50.0, [{"factor": "new_user", "shap_contribution": 0, "dna_penalty": 0, "reason": "New user — no behavioral history"}]

        score = 100.0
        dna_factors = []
        
        shap_values = shap_values or {}
        rf_score = rf_score or 0.0
        
        base_penalties = {
            "new_device": 20,
            "country_change": 25,
            "impossible_travel": 30,
            "unusual_hour": 15,
            "new_ip_same_country": 8,
            "failed_attempts": 10,
        }

        def get_shap_factor(feature_name: str) -> float:
            return abs(shap_values.get(feature_name, 0.0))

        def apply_penalty(feature_name: str, base_penalty: int, reason: str):
            nonlocal score
            shap_contrib = get_shap_factor(feature_name)
            if shap_contrib > 0:
                shap_multiplier = 1.0 + (shap_contrib / 10.0)
                actual_penalty = min(base_penalty * shap_multiplier, base_penalty * 2)
            else:
                actual_penalty = base_penalty
            score -= actual_penalty
            dna_factors.append({
                "factor": feature_name,
                "shap_contribution": round(shap_contrib, 2),
                "dna_penalty": -round(actual_penalty, 1),
                "reason": reason
            })

        if features.get("new_device", 0) == 1:
            apply_penalty("new_device", base_penalties["new_device"], "Login from new/unknown device")

        if features.get("country_change", 0) == 1:
            apply_penalty("country_change", base_penalties["country_change"], "Login from different country than usual")

        if features.get("impossible_travel", 0) == 1:
            apply_penalty("impossible_travel", base_penalties["impossible_travel"], "Impossible travel speed detected")

        hour_dev = features.get("hour_deviation", 0)
        hour_penalty = hour_dev * 15
        if hour_penalty > 2:
            shap_hour = get_shap_factor("hour_deviation")
            if shap_hour > 0:
                hour_penalty = min(hour_penalty * (1 + shap_hour / 10), hour_penalty * 2)
            score -= hour_penalty
            dna_factors.append({
                "factor": "unusual_hour",
                "shap_contribution": round(shap_hour, 2),
                "dna_penalty": -round(hour_penalty, 1),
                "reason": f"Login at unusual hour ({metadata.get('hour', '?')})"
            })

        ip_change = metadata.get("ip_change", False)
        country_change_flag = features.get("country_change", 0)
        if ip_change and not country_change_flag:
            apply_penalty("new_ip_same_country", base_penalties["new_ip_same_country"], "New IP in same country")

        failed = features.get("failed_attempts", 0)
        fail_penalty = min(failed * 10, 30)
        if fail_penalty > 0:
            shap_fail = get_shap_factor("failed_norm")
            if shap_fail > 0:
                fail_penalty = min(fail_penalty * (1 + shap_fail / 10), fail_penalty * 2)
            score -= fail_penalty
            dna_factors.append({
                "factor": "failed_attempts",
                "shap_contribution": round(shap_fail, 2),
                "dna_penalty": -round(fail_penalty, 1),
                "reason": f"{int(failed)} failed login attempt(s)"
            })

        if rf_score > 85:
            rf_penalty = 15
            score -= rf_penalty
            dna_factors.append({
                "factor": "rf_anomaly",
                "shap_contribution": round(rf_score / 10, 2),
                "dna_penalty": -rf_penalty,
                "reason": f"Random Forest strongly flags anomaly ({rf_score:.0f}%)"
            })
        elif rf_score > 70:
            rf_penalty = 10
            score -= rf_penalty
            dna_factors.append({
                "factor": "rf_anomaly",
                "shap_contribution": round(rf_score / 10, 2),
                "dna_penalty": -rf_penalty,
                "reason": f"Random Forest flags anomaly ({rf_score:.0f}%)"
            })

        xgb_score = metadata.get("xgb_score", 0.0)
        if rf_score > 70 and xgb_score > 70:
            multi_ml_penalty = 8
            score -= multi_ml_penalty
            dna_factors.append({
                "factor": "multi_ml_anomaly",
                "shap_contribution": round((rf_score + xgb_score) / 20, 2),
                "dna_penalty": -multi_ml_penalty,
                "reason": "Both XGBoost and Random Forest detect anomaly"
            })

        return max(0, min(100, score)), dna_factors

    @staticmethod
    async def update_profile(
        tenant_id: str,
        user_id: str,
        metadata: Dict,
        features: Dict
    ):
        """
        Update the DNA profile with new login data.
        Called after every successful (non-blocked) login.
        """
        existing = await TenantService.get_dna_profile(tenant_id, user_id)
        today = datetime.utcnow().strftime("%Y-%m-%d")  # used for burst detection

        if existing is None:
            # Create new profile
            day_of_week = metadata.get("day_of_week", 0)  # 0=Mon, 6=Sun
            initial_weekday_counts = [0] * 7
            initial_weekday_counts[day_of_week] = 1
            profile = {
                "user_id": user_id,
                "known_devices": [metadata.get("device_fp", "")],
                "known_countries": [metadata.get("country", "Unknown")],
                "known_cities": [metadata.get("city", "Unknown")],
                "known_ips": [metadata.get("ip", "")],
                "avg_login_hour": metadata.get("hour", 12),
                "login_hours": [metadata.get("hour", 12)],
                "hour_min": None,
                "hour_max": None,
                "weekday_login_counts": initial_weekday_counts,
                "typical_weekend": False,
                "session_count_today": 1,          # burst detection
                "last_login_date": today,          # YYYY-MM-DD
                "login_count": 1,
                "days_active": 1,
                "first_seen": datetime.utcnow().isoformat(),
                "last_login": {
                    "country": metadata.get("country", "Unknown"),
                    "city": metadata.get("city", "Unknown"),
                    "device_fp": metadata.get("device_fp", ""),
                    "timestamp": datetime.utcnow().isoformat()
                },
                "common_resources": [metadata.get("resource", "general")]
            }
        else:
            profile = existing.copy()

            # Update known devices (max 10)
            devices = profile.get("known_devices", [])
            device = metadata.get("device_fp", "")
            if device and device not in devices:
                devices.append(device)
                if len(devices) > 10:
                    devices = devices[-10:]
            profile["known_devices"] = devices

            # Update known countries
            countries = profile.get("known_countries", [])
            country = metadata.get("country", "Unknown")
            if country and country not in countries:
                countries.append(country)
            profile["known_countries"] = countries

            # Update known IPs (max 10 — city/ISP level resolution)
            known_ips = profile.get("known_ips", [])
            current_ip = metadata.get("ip", "")
            if current_ip and current_ip not in known_ips:
                known_ips.append(current_ip)
                if len(known_ips) > 10:
                    known_ips = known_ips[-10:]
            profile["known_ips"] = known_ips

            # Update known cities
            cities = profile.get("known_cities", [])
            city = metadata.get("city", "Unknown")
            if city and city not in cities:
                cities.append(city)
                if len(cities) > 20:
                    cities = cities[-20:]
            profile["known_cities"] = cities

            # Update average login hour (rolling average) + hour range
            old_avg = profile.get("avg_login_hour", 12)
            count = profile.get("login_count", 1)
            new_hour = metadata.get("hour", 12)
            profile["avg_login_hour"] = (old_avg * count + new_hour) / (count + 1)

            # Track rolling list of login hours (last 20)
            login_hours = profile.get("login_hours", [])
            login_hours.append(new_hour)
            if len(login_hours) > 20:
                login_hours = login_hours[-20:]
            profile["login_hours"] = login_hours

            # Derive min/max once we have at least 3 data points
            # Add a small buffer (1 hr) so nearby hours aren't flagged
            if len(login_hours) >= 3:
                profile["hour_min"] = max(0, min(login_hours) - 1)
                profile["hour_max"] = min(23, max(login_hours) + 1)
            else:
                profile["hour_min"] = None
                profile["hour_max"] = None

            # Increment counters
            profile["login_count"] = count + 1

            # Update weekday login counts
            day_of_week = metadata.get("day_of_week", 0)
            weekday_counts = profile.get("weekday_login_counts", [0] * 7)
            if len(weekday_counts) == 7:
                weekday_counts[day_of_week] += 1
            else:
                weekday_counts = [0] * 7
                weekday_counts[day_of_week] = 1
            profile["weekday_login_counts"] = weekday_counts
            # Mark as typical_weekend once user has >= 2 weekend logins
            weekend_logins = weekday_counts[5] + weekday_counts[6]
            profile["typical_weekend"] = weekend_logins >= 2

            # Track session count today (burst detection)
            last_date = profile.get("last_login_date", "")
            if last_date == today:
                profile["session_count_today"] = profile.get("session_count_today", 1) + 1
            else:
                # New day — reset counter
                profile["session_count_today"] = 1
            profile["last_login_date"] = today

            # Update last login
            profile["last_login"] = {
                "country": metadata.get("country", "Unknown"),
                "city": metadata.get("city", "Unknown"),
                "device_fp": metadata.get("device_fp", ""),
                "timestamp": datetime.utcnow().isoformat()
            }

            # Update resources
            resources = profile.get("common_resources", [])
            resource = metadata.get("resource", "general")
            if resource and resource not in resources:
                resources.append(resource)
            profile["common_resources"] = resources

        await TenantService.store_dna_profile(tenant_id, user_id, profile)