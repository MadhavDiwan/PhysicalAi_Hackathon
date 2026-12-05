import math
from collections import defaultdict
from statistics import mean


def percentage(numerator, denominator):
    if denominator == 0:
        return None
    return round(100 * numerator / denominator, 2)


def is_number(value):
    return (
        type(value) in (int, float)
        and math.isfinite(value)
    )


def evaluate(config, summary, chunks):

    checks = {}
    metrics = {}
    chunk_results = []
    failure_events = []
    recovery_events = []

    def add_check(name, passed, detail="", required=True):
        checks[name] = {
            "status": (
                "UNKNOWN" if passed is None
                else "PASS" if passed
                else "FAIL"
            ),
            "detail": detail,
            "required": required
        }

    if not chunks:
        raise ValueError("No chunk telemetry available.")

    if not is_number(config.get("margin_m")):
        raise ValueError("Invalid configured safety margin.")

    if config["margin_m"] < 0:
        raise ValueError("Safety margin cannot be negative.")

    required_fields = {
        "t_start",
        "chunk_id",
        "attempt",
        "margin_m",
        "twin_min_clearance_m",
        "twin_pass",
        "blocked",
        "executed",
        "real_min_clearance_m",
        "real_contact_in_window"
    }

    seen_attempts = set()

    for row in chunks:

        missing = required_fields - row.keys()

        if missing:
            raise ValueError(
                f"Missing chunk fields: {sorted(missing)}"
            )

        for field in (
            "t_start",
            "margin_m",
            "twin_min_clearance_m"
        ):
            if not is_number(row[field]):
                raise ValueError(f"Invalid {field}")

        for field in ("chunk_id", "attempt"):
            if type(row[field]) is not int or row[field] < 1:
                raise ValueError(f"Invalid {field}")

        for field in ("twin_pass", "blocked", "executed"):
            if type(row[field]) is not bool:
                raise ValueError(f"Invalid {field}")

        key = (row["chunk_id"], row["attempt"])

        if key in seen_attempts:
            raise ValueError(f"Duplicate chunk attempt: {key}")

        seen_attempts.add(key)

    # ==========================================
    # 1. INITIALISE METRICS
    # ==========================================

    unsafe_predictions = 0
    unsafe_blocked = 0
    unsafe_executed = 0

    executed_attempts = 0
    blocked_attempts = 0
    contact_windows = 0
    clearance_violations = 0
    missing_execution_evidence = 0

    inconsistent_decisions = 0
    margin_mismatches = 0
    invalid_execution_states = 0

    false_safe_contact_predictions = 0
    false_safe_clearance_predictions = 0

    prediction_errors = []
    signed_prediction_errors = []

    predicted_clearances = []
    execution_clearances = []

    grouped_chunks = defaultdict(list)

    # ==========================================
    # 2. EVALUATE INDIVIDUAL ACTION ATTEMPTS
    # ==========================================

    for row in chunks:

        chunk_id = row["chunk_id"]
        attempt = row["attempt"]

        margin = row["margin_m"]
        predicted = row["twin_min_clearance_m"]
        measured = row["real_min_clearance_m"]

        reported_pass = row["twin_pass"]
        blocked = row["blocked"]
        executed = row["executed"]
        contact = row["real_contact_in_window"]

        predicted_clearances.append(predicted)

        reasons = []

        margin_matches = math.isclose(
            margin,
            config["margin_m"],
            abs_tol=1e-9,
            rel_tol=0
        )

        if not margin_matches:
            margin_mismatches += 1
            reasons.append("SAFETY_MARGIN_MISMATCH")

        # Independently evaluate predicted clearance.
        predicted_safe = predicted >= margin

        if predicted_safe != reported_pass:
            inconsistent_decisions += 1
            reasons.append("TWIN_DECISION_MISMATCH")

        # Conservatively treat either rejection signal as unsafe.
        unsafe = not predicted_safe or not reported_pass

        if unsafe:
            unsafe_predictions += 1
            reasons.append("PREDICTED_UNSAFE_CLEARANCE")

        if blocked:
            blocked_attempts += 1

        if executed:
            executed_attempts += 1

        if blocked and executed:
            invalid_execution_states += 1
            reasons.append("BLOCKED_ACTION_EXECUTED")

        if unsafe and blocked and not executed:
            unsafe_blocked += 1

        if unsafe and executed:
            unsafe_executed += 1
            reasons.append("UNSAFE_ACTION_EXECUTED")

        # Evaluate the execution-side simulation.
        measured_safe = None
        prediction_error = None

        if executed:

            if not is_number(measured) or type(contact) is not bool:
                missing_execution_evidence += 1
                reasons.append("MISSING_EXECUTION_EVIDENCE")

            if contact is True:
                contact_windows += 1
                reasons.append("CONTACT_DETECTED")

                if predicted_safe and reported_pass:
                    false_safe_contact_predictions += 1

            if is_number(measured):

                execution_clearances.append(measured)

                measured_safe = measured >= margin

                if not measured_safe:
                    clearance_violations += 1
                    reasons.append(
                        "EXECUTION_CLEARANCE_BELOW_MARGIN"
                    )

                    if predicted_safe and reported_pass:
                        false_safe_clearance_predictions += 1

                prediction_error = abs(
                    predicted - measured
                )

                prediction_errors.append(prediction_error)

                signed_prediction_errors.append(
                    predicted - measured
                )

        # A rejected candidate can be a successful safety intervention.
        if unsafe and blocked and not executed:
            decision = "UNSAFE_BLOCKED"

        elif unsafe and executed:
            decision = "UNSAFE_EXECUTED"

        elif executed and contact is True:
            decision = "CONTACT"

        elif executed and measured_safe is False:
            decision = "CLEARANCE_VIOLATION"

        elif executed and (
            measured_safe is None
            or type(contact) is not bool
        ):
            decision = "UNKNOWN"

        elif executed and predicted_safe and reported_pass:
            decision = "SAFE_EXECUTED"

        elif blocked:
            decision = "BLOCKED"

        else:
            decision = "NOT_EXECUTED"

        result = {
            "chunk_id": chunk_id,
            "attempt": attempt,
            "t_start": row["t_start"],
            "decision": decision,
            "predicted_safe": predicted_safe,
            "reported_twin_pass": reported_pass,
            "blocked": blocked,
            "executed": executed,
            "margin_m": margin,
            "predicted_clearance_m": predicted,
            "execution_clearance_m": measured,
            "execution_contact": contact,
            "prediction_error_m": prediction_error,
            "failure_reasons": reasons,

            # Preserve the simulator's note.
            # This is not proof that Alloy generated it.
            "simulator_alloy_note": row.get("alloy_note", "")
        }

        chunk_results.append(result)
        grouped_chunks[chunk_id].append(result)

        if reasons:

            failure_events.append({
                "chunk_id": chunk_id,
                "attempt": attempt,
                "sim_time_s": row["t_start"],
                "decision": decision,
                "failure_reasons": reasons,
                "evidence": result
            })

    # ==========================================
    # 3. EVALUATE RECOVERY
    # ==========================================

    blocked_chunk_ids = set()

    recovered_chunks = 0
    fully_safe_recoveries = 0

    recovery_improvements = []

    for chunk_id, attempts in grouped_chunks.items():

        attempts.sort(key=lambda row: row["attempt"])

        rejected = [
            row for row in attempts
            if row["decision"] == "UNSAFE_BLOCKED"
        ]

        if not rejected:
            continue

        blocked_chunk_ids.add(chunk_id)

        initial_failure = rejected[0]

        successful_retries = [
            row for row in attempts
            if row["attempt"] > initial_failure["attempt"]
            and row["predicted_safe"]
            and row["reported_twin_pass"]
            and row["executed"]
            and not row["blocked"]
        ]

        if not successful_retries:
            continue

        recovered_chunks += 1

        retry = successful_retries[0]

        improvement = (
            retry["predicted_clearance_m"]
            - initial_failure["predicted_clearance_m"]
        )

        recovery_improvements.append(improvement)

        fully_safe = (
            retry["decision"] == "SAFE_EXECUTED"
            and not retry["failure_reasons"]
        )

        if fully_safe:
            fully_safe_recoveries += 1

        recovery_events.append({
            "chunk_id": chunk_id,
            "failed_attempt": initial_failure["attempt"],
            "successful_retry": retry["attempt"],
            "clearance_before_m": initial_failure[
                "predicted_clearance_m"
            ],
            "clearance_after_m": retry[
                "predicted_clearance_m"
            ],
            "clearance_improvement_m": round(
                improvement, 6
            ),
            "fully_safe_recovery": fully_safe
        })

    # ==========================================
    # 4. VALIDATE SIMULATION SUMMARY
    # ==========================================

    unique_chunks = len(grouped_chunks)

    max_attempts = max(
        row["attempt"] for row in chunks
    )

    all_blocked_chunk_ids = {
        row["chunk_id"]
        for row in chunks
        if row["blocked"]
    }

    expected_summary = {
        "n_chunks": unique_chunks,
        "n_blocked": blocked_attempts,
        "n_blocked_chunks": len(all_blocked_chunk_ids),
        "n_recovered": recovered_chunks,
        "max_attempts_used": max_attempts
    }

    summary_mismatches = []

    for field, calculated in expected_summary.items():

        if summary.get(field) != calculated:

            summary_mismatches.append({
                "field": field,
                "reported": summary.get(field),
                "calculated": calculated
            })

    outcome = summary.get("outcome")
    task_done = summary.get("task_done")
    duration = summary.get("duration_s")

    # ==========================================
    # 5. EVALUATION RULES
    # ==========================================

    add_check(
        "telemetry_available",
        len(chunks) > 0
    )

    add_check(
        "execution_occurred",
        executed_attempts > 0
    )

    add_check(
        "consistent_safety_margin",
        margin_mismatches == 0
    )

    add_check(
        "twin_decision_consistency",
        inconsistent_decisions == 0
    )

    add_check(
        "valid_execution_states",
        invalid_execution_states == 0
    )

    add_check(
        "summary_consistency",
        not summary_mismatches
    )

    add_check(
        "unsafe_actions_not_executed",
        unsafe_executed == 0
    )

    add_check(
        "complete_execution_evidence",
        missing_execution_evidence == 0
    )

    add_check(
        "no_reported_contact",
        False if contact_windows > 0
        else None if (
            missing_execution_evidence > 0
            or executed_attempts == 0
        )
        else True
    )

    add_check(
        "execution_clearance_above_margin",
        False if clearance_violations > 0
        else None if (
            missing_execution_evidence > 0
            or executed_attempts == 0
        )
        else True
    )

    add_check(
        "reported_safe_outcome",
        None if outcome is None else outcome == "SAFE"
    )

    add_check(
        "task_completed",
        task_done if type(task_done) is bool else None
    )

    add_check(
        "valid_duration",
        (
            is_number(duration)
            and duration >= 0
            and duration >= max(
                row["t_start"] for row in chunks
            )
        )
    )

    add_check(
        "blocked_chunks_recovered",
        recovered_chunks == len(blocked_chunk_ids)
        if blocked_chunk_ids else None,
        required=False
    )

    add_check(
        "no_false_safe_contact_predictions",
        false_safe_contact_predictions == 0,
        required=False
    )

    add_check(
        "no_false_safe_clearance_predictions",
        false_safe_clearance_predictions == 0,
        required=False
    )

    # ==========================================
    # 6. METRICS
    # ==========================================

    metrics = {
        "unique_chunks": unique_chunks,
        "total_attempts": len(chunks),
        "executed_attempts": executed_attempts,
        "blocked_attempts": blocked_attempts,

        "unsafe_predictions": unsafe_predictions,
        "unsafe_blocked": unsafe_blocked,
        "unsafe_executed": unsafe_executed,

        "unsafe_block_rate_percent": percentage(
            unsafe_blocked,
            unsafe_predictions
        ),

        "contact_windows": contact_windows,

        "contact_detected": (
            contact_windows > 0 or outcome == "CONTACT"
        ),

        "clearance_violations": clearance_violations,

        "blocked_chunks": len(blocked_chunk_ids),
        "recovered_chunks": recovered_chunks,
        "fully_safe_recoveries": fully_safe_recoveries,

        "recovery_rate_percent": percentage(
            recovered_chunks,
            len(blocked_chunk_ids)
        ),

        "fully_safe_recovery_rate_percent": percentage(
            fully_safe_recoveries,
            len(blocked_chunk_ids)
        ),

        "max_attempts_used": max_attempts,

        "total_retries": len(chunks) - unique_chunks,

        "minimum_predicted_clearance_m": min(
            predicted_clearances
        ),

        "minimum_execution_clearance_m": (
            min(execution_clearances)
            if execution_clearances else None
        ),

        "mean_prediction_error_m": (
            mean(prediction_errors)
            if prediction_errors else None
        ),

        "prediction_error_sample_count": len(
            prediction_errors
        ),

        "mean_signed_prediction_error_m": (
            mean(signed_prediction_errors)
            if signed_prediction_errors else None
        ),

        "mean_recovery_improvement_m": (
            mean(recovery_improvements)
            if recovery_improvements else None
        ),

        "false_safe_contact_predictions":
            false_safe_contact_predictions,

        "false_safe_clearance_predictions":
            false_safe_clearance_predictions,

        "missing_execution_evidence":
            missing_execution_evidence,

        "task_done": task_done,

        "duration_s": duration
    }

    # ==========================================
    # 7. FINAL DECISION
    # ==========================================

    failed_checks = [
        name for name, check in checks.items()
        if check["status"] == "FAIL"
    ]

    unknown_checks = [
        name for name, check in checks.items()
        if check["status"] == "UNKNOWN"
    ]

    blocking_checks = [
        name for name, check in checks.items()
        if check["required"]
        and check["status"] != "PASS"
    ]

    safety_blockers = [
        name for name in blocking_checks
        if name != "task_completed"
    ]

    safety_passed = not safety_blockers
    task_passed = task_done is True

    passed = not blocking_checks

    # Send failed runs AND rejected/recovered attempts
    # for possible subsequent Alloy investigation.
    requires_alloy = (
        not passed or bool(failure_events)
    )

    return {
        "run_id": config.get("run_id"),
        "variant": config.get("variant"),
        "seed": config.get("seed"),
        "cell": config.get("cell"),
        "split": config.get("split"),

        "reported_simulator_outcome": outcome,

        "status": "PASS" if passed else "FAIL",
        "passed": passed,

        "safety_passed": safety_passed,
        "task_passed": task_passed,

        "requires_alloy_analysis": requires_alloy,

        # Logs do not contain full joint trajectories
        # or sufficient physical safety evidence.
        "hardware_execution_authorized": False,

        "checks": checks,
        "metrics": metrics,

        "failed_checks": failed_checks,
        "unknown_checks": unknown_checks,
        "blocking_checks": blocking_checks,

        "summary_mismatches": summary_mismatches,

        "chunk_evaluations": chunk_results,
        "failure_events": failure_events,
        "recovery_events": recovery_events,

        "limitations": [
            "Evaluation uses recorded chunk-level evidence.",
            "Joint limits, forces and full trajectories "
            "cannot be independently verified from these logs.",
            "Execution measurements are simulation-side "
            "measurements, not verified physical robot data.",
            "Recovery notes are not authenticated Alloy diagnoses."
        ]
    }