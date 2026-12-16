"""Mechanism-specific scientific scenario families (T009-B-R1)."""

from __future__ import annotations

import itertools
from typing import Any

N_RECORDS = 4
N_CONSTRAINTS = 4


def _status_from_candidates(candidates: list[Any]) -> dict[str, Any]:
    uniq: list[Any] = []
    for item in candidates:
        if item not in uniq:
            uniq.append(item)
    if len(uniq) == 1:
        return {"status": "unique", "result": uniq[0], "n_solutions": 1}
    if not uniq:
        return {"status": "none", "result": None, "n_solutions": 0}
    return {
        "status": "multiple",
        "result": None,
        "n_solutions": len(uniq),
        "candidates": uniq,
    }


def _range_text(lo: int, hi: int) -> str:
    return f"an integer from {lo} to {hi} inclusive"


def build_family_instance(family_id: str, feasibility: str) -> dict[str, Any]:
    builders = {
        "SF01": _sf01,
        "SF02": _sf02,
        "SF03": _sf03,
        "SF04": _sf04,
        "SF05": _sf05,
        "SF06": _sf06,
        "SF07": _sf07,
        "SF08": _sf08,
        "SF09": _sf09,
        "SF10": _sf10,
        "SF11": _sf11,
        "SF12": _sf12,
        "SF13": _sf13,
        "SF14": _sf14,
        "SF15": _sf15,
        "SF16": _sf16,
    }
    instance = builders[family_id](feasibility)
    if len(instance["records"]) != N_RECORDS:
        raise RuntimeError(f"{family_id} record count drifted")
    if len(instance["constraints"]) != N_CONSTRAINTS:
        raise RuntimeError(f"{family_id} constraint count drifted")
    verified = verify_family_instance(family_id, instance["payload"])
    instance["verified"] = verified
    return instance


def verify_family_instance(family_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    verifiers = {
        "SF01": _verify_sf01,
        "SF02": _verify_sf02,
        "SF03": _verify_sf03,
        "SF04": _verify_sf04,
        "SF05": _verify_sf05,
        "SF06": _verify_sf06,
        "SF07": _verify_sf07,
        "SF08": _verify_sf08,
        "SF09": _verify_sf09,
        "SF10": _verify_sf10,
        "SF11": _verify_sf11,
        "SF12": _verify_sf12,
        "SF13": _verify_sf13,
        "SF14": _verify_sf14,
        "SF15": _verify_sf15,
        "SF16": _verify_sf16,
    }
    return verifiers[family_id](payload)


def _sf01(feasibility: str) -> dict[str, Any]:
    totals = {
        "solvable": (33, 33),
        "infeasible": (20, 21),
        "ambiguous": (32, 33),
    }[feasibility]
    payload = {
        "n1": 11,
        "n2": 8,
        "n3": 6,
        "total_min": totals[0],
        "total_max": totals[1],
        "n4_min": 1,
        "n4_max": 40,
    }
    return {
        "setting": "A simulated warehouse ledger lists lot masses in kilograms.",
        "records": [
            f"Lot N1 mass is {payload['n1']}.",
            f"Lot N2 mass is {payload['n2']}.",
            f"Lot N3 mass is {payload['n3']}.",
            (
                "The ledger total is "
                f"{_range_text(payload['total_min'], payload['total_max'])}."
            ),
        ],
        "constraints": [
            "Each lot mass is a positive integer.",
            "The four lot masses sum to the ledger total.",
            "Lot N4 mass is an integer from 1 to 40 inclusive.",
            "Report only the mass of lot N4.",
        ],
        "objective": "Compute the integer mass of lot N4.",
        "quantity": "N4_mass",
        "payload": payload,
    }


def _verify_sf01(payload: dict[str, Any]) -> dict[str, Any]:
    known = payload["n1"] + payload["n2"] + payload["n3"]
    candidates = []
    for n4 in range(payload["n4_min"], payload["n4_max"] + 1):
        total = known + n4
        if payload["total_min"] <= total <= payload["total_max"]:
            candidates.append({"N4_mass": n4})
    return _status_from_candidates(candidates)


def _sf02(feasibility: str) -> dict[str, Any]:
    hops = {
        "solvable": [("GateA", "GateB"), ("GateB", "GateC"), ("GateC", "GateD")],
        "infeasible": [("GateA", "GateB"), ("GateB", "GateA"), ("GateC", "GateD")],
        "ambiguous": [("GateA", "GateB"), ("GateA", "GateB"), ("GateA", "GateB")],
    }[feasibility]
    payload = {
        "stations": ["GateA", "GateB", "GateC", "GateD"],
        "start": "GateA",
        "hops": hops,
    }
    records = [
        "The route starts at GateA and visits each gate once.",
        f"Hop record 1 lists a consecutive hop from {hops[0][0]} to {hops[0][1]}.",
        f"Hop record 2 lists a consecutive hop from {hops[1][0]} to {hops[1][1]}.",
        f"Hop record 3 lists a consecutive hop from {hops[2][0]} to {hops[2][1]}.",
    ]
    return {
        "setting": "A simulated inspection route visits four named gates.",
        "records": records,
        "constraints": [
            "The route starts at GateA.",
            "Each gate is visited exactly once.",
            "Every listed hop must appear as consecutive gates in that order.",
            "Report the ordered gate sequence.",
        ],
        "objective": "Compute the ordered gate sequence.",
        "quantity": "gate_sequence",
        "payload": payload,
    }


def _verify_sf02(payload: dict[str, Any]) -> dict[str, Any]:
    stations = list(payload["stations"])
    start = payload["start"]
    rest = [s for s in stations if s != start]
    candidates = []
    for perm in itertools.permutations(rest):
        seq = (start, *perm)
        pairs = list(zip(seq, seq[1:], strict=False))
        if all(tuple(hop) in pairs for hop in payload["hops"]):
            candidates.append({"gate_sequence": list(seq)})
    return _status_from_candidates(candidates)


def _sf03(feasibility: str) -> dict[str, Any]:
    payments = {
        "solvable": [("INV-1", 40), ("INV-2", 15)],
        "infeasible": [("INV-1", 90), ("INV-2", 15)],
        "ambiguous": [("INV-1", 40), ("INV-1", 25)],
    }[feasibility]
    payload = {
        "invoices": {"INV-1": 70, "INV-2": 20},
        "payments": [
            {"pay_id": "PAY-1", "invoice_id": payments[0][0], "amount": payments[0][1]},
            {"pay_id": "PAY-2", "invoice_id": payments[1][0], "amount": payments[1][1]},
        ],
        "target": "INV-1",
    }
    return {
        "setting": "A simulated clerk joins invoices to recorded payments.",
        "records": [
            "Invoice INV-1 amount is 70.",
            "Invoice INV-2 amount is 20.",
            (
                f"Payment PAY-1 lists invoice {payments[0][0]} "
                f"and amount {payments[0][1]}."
            ),
            (
                f"Payment PAY-2 lists invoice {payments[1][0]} "
                f"and amount {payments[1][1]}."
            ),
        ],
        "constraints": [
            "A payment matches INV-1 only when its invoice id equals INV-1.",
            "Residual equals INV-1 amount minus the matched payment amount.",
            "Residual cannot be negative.",
            "Report the residual for INV-1.",
        ],
        "objective": "Compute the residual for invoice INV-1.",
        "quantity": "residual",
        "payload": payload,
    }


def _verify_sf03(payload: dict[str, Any]) -> dict[str, Any]:
    invoice = payload["invoices"][payload["target"]]
    candidates = []
    for pay in payload["payments"]:
        if pay["invoice_id"] != payload["target"]:
            continue
        residual = invoice - pay["amount"]
        if residual >= 0:
            candidates.append({"residual": residual, "pay_id": pay["pay_id"]})
    # Distinct residuals determine uniqueness of the computed quantity.
    residuals = [{"residual": row["residual"]} for row in candidates]
    return _status_from_candidates(residuals)


def _sf04(feasibility: str) -> dict[str, Any]:
    events = {
        "solvable": [(10, 10, 18), (14, 14, 22), (21, 21, 29)],
        "infeasible": [(10, 10, 18), (14, 14, 25), (21, 21, 29)],
        "ambiguous": [(10, 11, 18), (14, 15, 22), (21, 22, 29)],
    }[feasibility]
    payload = {"events": events, "offset_min": -20, "offset_max": 20}
    records = [
        (
            f"Event E{i} local time is {_range_text(lo, hi)}; "
            f"reference time is {ref}."
        )
        for i, (lo, hi, ref) in enumerate(events, start=1)
    ]
    records.append("Clock readings are integer minutes.")
    # Keep exactly four records: three events plus the unit record.
    return {
        "setting": "A simulated lab aligns local event times to a reference clock.",
        "records": records,
        "constraints": [
            "A single integer offset applies to every event.",
            "Offset equals reference time minus a local time inside its window.",
            "Offset is an integer from -20 to 20 inclusive.",
            "Report the offset in minutes.",
        ],
        "objective": "Compute the clock offset in minutes.",
        "quantity": "offset_minutes",
        "payload": payload,
    }


def _verify_sf04(payload: dict[str, Any]) -> dict[str, Any]:
    candidates = []
    for offset in range(payload["offset_min"], payload["offset_max"] + 1):
        ok = True
        for lo, hi, ref in payload["events"]:
            local_needed = ref - offset
            if local_needed < lo or local_needed > hi:
                ok = False
                break
        if ok:
            candidates.append({"offset_minutes": offset})
    return _status_from_candidates(candidates)


def _sf05(feasibility: str) -> dict[str, Any]:
    spec = {
        "solvable": (12, [("R1", 9), ("R2", 12), ("R3", 15)]),
        "infeasible": (8, [("R1", 9), ("R2", 12), ("R3", 15)]),
        "ambiguous": (12, [("R1", 9), ("R2", 9), ("R3", 15)]),
    }[feasibility]
    budget, routes = spec
    payload = {"budget": budget, "routes": [{"name": n, "fuel": f} for n, f in routes]}
    return {
        "setting": (
            "A simulated night courier compares three depot routes against a "
            "fuel tank reading before dispatch."
        ),
        "records": [
            f"Route {routes[0][0]} uses {routes[0][1]} fuel units.",
            f"Route {routes[1][0]} uses {routes[1][1]} fuel units.",
            f"Route {routes[2][0]} uses {routes[2][1]} fuel units.",
            f"The fuel budget is {budget} units.",
        ],
        "constraints": [
            "Dispatch a route only when its fuel use is at most the tank budget.",
            "Among dispatchable routes, keep the route with the smallest fuel use.",
            "Return the kept route identifier.",
            "Use only the three listed depot routes.",
        ],
        "objective": "Select the least-fuel usable route.",
        "quantity": "route",
        "payload": payload,
    }


def _verify_sf05(payload: dict[str, Any]) -> dict[str, Any]:
    usable = [r for r in payload["routes"] if r["fuel"] <= payload["budget"]]
    if not usable:
        return _status_from_candidates([])
    best = min(r["fuel"] for r in usable)
    candidates = [{"route": r["name"]} for r in usable if r["fuel"] == best]
    return _status_from_candidates(candidates)


def _sf06(feasibility: str) -> dict[str, Any]:
    spec = {
        "solvable": (
            10,
            [("J1", 6, 5), ("J2", 5, 4), ("J3", 4, 3), ("J4", 8, 6)],
        ),
        "infeasible": (
            3,
            [("J1", 6, 5), ("J2", 5, 4), ("J3", 4, 3), ("J4", 8, 6)],
        ),
        "ambiguous": (
            10,
            [("J1", 6, 5), ("J2", 4, 5), ("J3", 6, 5), ("J4", 8, 1)],
        ),
    }[feasibility]
    ram, jobs = spec
    payload = {
        "ram_budget": ram,
        "max_jobs": 2,
        "jobs": [{"name": n, "ram": r, "value": v} for n, r, v in jobs],
    }
    return {
        "setting": "A simulated planner selects jobs under a memory budget.",
        "records": [
            f"Job {jobs[0][0]} uses {jobs[0][1]} memory and has value {jobs[0][2]}.",
            f"Job {jobs[1][0]} uses {jobs[1][1]} memory and has value {jobs[1][2]}.",
            f"Job {jobs[2][0]} uses {jobs[2][1]} memory and has value {jobs[2][2]}.",
            (
                f"Job {jobs[3][0]} uses {jobs[3][1]} memory and has value "
                f"{jobs[3][2]}. The memory budget is {ram}. At most 2 jobs "
                "may be selected."
            ),
        ],
        "constraints": [
            "Selected jobs must fit in the memory budget.",
            "At most two jobs may be selected.",
            "The selected set must maximize total value.",
            "Report the selected job names in ascending order.",
        ],
        "objective": "Select the maximum-value job set.",
        "quantity": "job_set",
        "payload": payload,
    }


def _verify_sf06(payload: dict[str, Any]) -> dict[str, Any]:
    jobs = payload["jobs"]
    scored: list[tuple[int, list[str]]] = []
    for k in range(1, payload["max_jobs"] + 1):
        for combo in itertools.combinations(jobs, k):
            ram = sum(j["ram"] for j in combo)
            if ram <= payload["ram_budget"]:
                names = sorted(j["name"] for j in combo)
                value = sum(j["value"] for j in combo)
                scored.append((value, names))
    if not scored:
        return _status_from_candidates([])
    best = max(v for v, _ in scored)
    candidates = [{"job_set": names} for v, names in scored if v == best]
    return _status_from_candidates(candidates)


def _sf07(feasibility: str) -> dict[str, Any]:
    spec = {
        "solvable": (
            15,
            [("M1", 7), ("M2", 5), ("M3", 4)],
            [("P1", 7), ("P2", 5), ("P3", 3)],
        ),
        "infeasible": (
            8,
            [("M1", 7), ("M2", 5), ("M3", 4)],
            [("P1", 7), ("P2", 5), ("P3", 3)],
        ),
        "ambiguous": (
            15,
            [("M1", 7), ("M2", 7), ("M3", 4)],
            [("P1", 7), ("P2", 4), ("P3", 3)],
        ),
    }[feasibility]
    coolant, machines, jobs = spec
    payload = {
        "coolant": coolant,
        "machines": [{"name": n, "heat": h} for n, h in machines],
        "jobs": [{"name": n, "need": h} for n, h in jobs],
    }
    return {
        "setting": "A simulated shop assigns jobs to machines under a coolant cap.",
        "records": [
            (
                f"Machine {machines[0][0]} heat limit {machines[0][1]}; "
                f"machine {machines[1][0]} heat limit {machines[1][1]}; "
                f"machine {machines[2][0]} heat limit {machines[2][1]}."
            ),
            f"Job {jobs[0][0]} heat need is {jobs[0][1]}.",
            f"Job {jobs[1][0]} heat need is {jobs[1][1]}.",
            f"Job {jobs[2][0]} heat need is {jobs[2][1]}. Coolant cap is {coolant}.",
        ],
        "constraints": [
            "Each job is assigned to exactly one machine.",
            "Each machine receives exactly one job.",
            "Job heat need cannot exceed the assigned machine heat limit.",
            "Total job heat need cannot exceed the coolant cap.",
        ],
        "objective": "Report a constraint-satisfying job-to-machine assignment.",
        "quantity": "assignment",
        "payload": payload,
    }


def _verify_sf07(payload: dict[str, Any]) -> dict[str, Any]:
    machines = payload["machines"]
    jobs = payload["jobs"]
    total_need = sum(j["need"] for j in jobs)
    if total_need > payload["coolant"]:
        return _status_from_candidates([])
    candidates = []
    for perm in itertools.permutations(machines):
        mapping = []
        ok = True
        for job, machine in zip(jobs, perm, strict=True):
            if job["need"] > machine["heat"]:
                ok = False
                break
            mapping.append({"job": job["name"], "machine": machine["name"]})
        if ok:
            mapping_sorted = sorted(mapping, key=lambda r: r["job"])
            candidates.append({"assignment": mapping_sorted})
    return _status_from_candidates(candidates)


def _sf08(feasibility: str) -> dict[str, Any]:
    spec = {
        "solvable": (
            [("S1", 4), ("S2", 3), ("S3", 5)],
            [("C1", 4), ("C2", 3), ("C3", 5)],
        ),
        "infeasible": (
            [("S1", 6), ("S2", 6), ("S3", 6)],
            [("C1", 4), ("C2", 3), ("C3", 5)],
        ),
        "ambiguous": (
            [("S1", 3), ("S2", 3), ("S3", 2)],
            [("C1", 4), ("C2", 4), ("C3", 5)],
        ),
    }[feasibility]
    streams, channels = spec
    payload = {
        "streams": [{"name": n, "bw": b} for n, b in streams],
        "channels": [{"name": n, "cap": c} for n, c in channels],
    }
    return {
        "setting": "A simulated switch allocates streams to capacity-limited channels.",
        "records": [
            f"Stream {streams[0][0]} needs bandwidth {streams[0][1]}.",
            f"Stream {streams[1][0]} needs bandwidth {streams[1][1]}.",
            f"Stream {streams[2][0]} needs bandwidth {streams[2][1]}.",
            (
                f"Channel {channels[0][0]} capacity {channels[0][1]}; "
                f"channel {channels[1][0]} capacity {channels[1][1]}; "
                f"channel {channels[2][0]} capacity {channels[2][1]}."
            ),
        ],
        "constraints": [
            "Each stream is allocated to exactly one channel.",
            "Each channel receives exactly one stream.",
            "Stream bandwidth cannot exceed the channel capacity.",
            "Report the stream-to-channel allocation.",
        ],
        "objective": "Report a constraint-satisfying stream-to-channel allocation.",
        "quantity": "allocation",
        "payload": payload,
    }


def _verify_sf08(payload: dict[str, Any]) -> dict[str, Any]:
    candidates = []
    for perm in itertools.permutations(payload["channels"]):
        mapping = []
        ok = True
        for stream, channel in zip(payload["streams"], perm, strict=True):
            if stream["bw"] > channel["cap"]:
                ok = False
                break
            mapping.append({"stream": stream["name"], "channel": channel["name"]})
        if ok:
            mapping_sorted = sorted(mapping, key=lambda r: r["stream"])
            candidates.append({"allocation": mapping_sorted})
    return _status_from_candidates(candidates)


def _option_family(
    *,
    setting: str,
    records: list[str],
    constraints: list[str],
    objective: str,
    quantity: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    return {
        "setting": setting,
        "records": records,
        "constraints": constraints,
        "objective": objective,
        "quantity": quantity,
        "payload": payload,
    }


def _sf09(feasibility: str) -> dict[str, Any]:
    spec = {
        "solvable": (5, [("Q1", 40, 4), ("Q2", 35, 6), ("Q3", 50, 3), ("Q4", 42, 5)]),
        "infeasible": (2, [("Q1", 40, 4), ("Q2", 35, 6), ("Q3", 50, 3), ("Q4", 42, 5)]),
        "ambiguous": (5, [("Q1", 40, 4), ("Q2", 40, 5), ("Q3", 50, 3), ("Q4", 42, 5)]),
    }[feasibility]
    cap, quotes = spec
    payload = {
        "day_cap": cap,
        "quotes": [{"name": n, "cost": c, "days": d} for n, c, d in quotes],
    }
    records = [
        f"Quote {n} cost {c} and days {d}." for n, c, d in quotes
    ]
    return _option_family(
        setting=(
            "A simulated procurement desk screens carrier quotes against a "
            "promised transit-day ceiling."
        ),
        records=records,
        constraints=[
            f"Keep a carrier quote only when transit days are at most {cap}.",
            "Among kept quotes, choose the quote with the smallest listed cost.",
            "Return the chosen quote identifier.",
            "Use only the four listed carrier quotes.",
        ],
        objective="Select the lowest-cost usable shipping quote.",
        quantity="quote",
        payload=payload,
    )


def _verify_sf09(payload: dict[str, Any]) -> dict[str, Any]:
    usable = [q for q in payload["quotes"] if q["days"] <= payload["day_cap"]]
    if not usable:
        return _status_from_candidates([])
    best = min(q["cost"] for q in usable)
    return _status_from_candidates(
        [{"quote": q["name"]} for q in usable if q["cost"] == best]
    )


def _sf10(feasibility: str) -> dict[str, Any]:
    spec = {
        "solvable": (8, [("K1", 10, 3), ("K2", 9, 1), ("K3", 7, 1), ("K4", 12, 6)]),
        "infeasible": (13, [("K1", 10, 3), ("K2", 9, 1), ("K3", 7, 1), ("K4", 12, 6)]),
        "ambiguous": (8, [("K1", 10, 2), ("K2", 9, 1), ("K3", 7, 1), ("K4", 12, 4)]),
    }[feasibility]
    min_yield, kits = spec
    payload = {
        "min_yield": min_yield,
        "kits": [{"name": n, "yield": y, "cost": c} for n, y, c in kits],
    }
    records = [f"Kit {n} yield {y} and cost {c}." for n, y, c in kits]
    return _option_family(
        setting=(
            "A simulated assay bench ranks diagnostic kits by yield after "
            "subtracting purchase cost."
        ),
        records=records,
        constraints=[
            f"Retain a kit only when measured yield is at least {min_yield}.",
            "Score each retained kit as yield minus cost.",
            "Choose the retained kit with the highest score.",
            "Return the chosen kit identifier.",
        ],
        objective="Select the usable kit with maximum net yield.",
        quantity="kit",
        payload=payload,
    )


def _verify_sf10(payload: dict[str, Any]) -> dict[str, Any]:
    usable = [k for k in payload["kits"] if k["yield"] >= payload["min_yield"]]
    if not usable:
        return _status_from_candidates([])
    best = max(k["yield"] - k["cost"] for k in usable)
    return _status_from_candidates(
        [
            {"kit": k["name"]}
            for k in usable
            if k["yield"] - k["cost"] == best
        ]
    )


def _sf11(feasibility: str) -> dict[str, Any]:
    spec = {
        "solvable": (
            4,
            3,
            [("O1", 2, 5), ("O2", 5, 1), ("O3", 3, 4), ("O4", 4, 2)],
        ),
        "infeasible": (
            1,
            3,
            [("O1", 2, 5), ("O2", 5, 1), ("O3", 3, 4), ("O4", 4, 2)],
        ),
        "ambiguous": (
            4,
            3,
            [("O1", 2, 5), ("O2", 5, 1), ("O3", 3, 2), ("O4", 4, 2)],
        ),
    }[feasibility]
    cap, rate, options = spec
    payload = {
        "downtime_cap": cap,
        "rate": rate,
        "options": [
            {"name": n, "downtime": d, "parts": p} for n, d, p in options
        ],
    }
    records = [
        f"Option {n} downtime {d} and parts cost {p}." for n, d, p in options
    ]
    return _option_family(
        setting=(
            "A simulated mill ranks maintenance jobs by downtime penalty plus "
            "parts expense."
        ),
        records=records,
        constraints=[
            f"Retain a maintenance job only when downtime is at most {cap}.",
            f"Score each retained job as downtime times {rate} plus parts cost.",
            "Choose the retained job with the lowest score.",
            "Return the chosen job identifier.",
        ],
        objective="Select the usable maintenance option with minimum total cost.",
        quantity="option",
        payload=payload,
    )


def _verify_sf11(payload: dict[str, Any]) -> dict[str, Any]:
    usable = [
        o for o in payload["options"] if o["downtime"] <= payload["downtime_cap"]
    ]
    if not usable:
        return _status_from_candidates([])
    def cost(row: dict[str, Any]) -> int:
        return row["downtime"] * payload["rate"] + row["parts"]

    best = min(cost(o) for o in usable)
    return _status_from_candidates(
        [{"option": o["name"]} for o in usable if cost(o) == best]
    )


def _sf12(feasibility: str) -> dict[str, Any]:
    spec = {
        "solvable": (
            400,
            8,
            [
                ("B1", 500, 7, 20),
                ("B2", 350, 6, 12),
                ("B3", 450, 9, 11),
                ("B4", 420, 8, 18),
            ],
        ),
        "infeasible": (
            600,
            5,
            [
                ("B1", 500, 7, 20),
                ("B2", 350, 6, 12),
                ("B3", 450, 9, 11),
                ("B4", 420, 8, 18),
            ],
        ),
        "ambiguous": (
            400,
            8,
            [
                ("B1", 500, 7, 15),
                ("B2", 350, 6, 12),
                ("B3", 450, 9, 11),
                ("B4", 420, 8, 15),
            ],
        ),
    }[feasibility]
    min_cycles, max_mass, packs = spec
    payload = {
        "min_cycles": min_cycles,
        "max_mass": max_mass,
        "packs": [
            {"name": n, "cycles": cyc, "mass": m, "cost": c}
            for n, cyc, m, c in packs
        ],
    }
    records = [
        f"Pack {n} cycles {cyc}, mass {m}, and cost {c}."
        for n, cyc, m, c in packs
    ]
    return _option_family(
        setting=(
            "A simulated field kit screens battery packs for cycle life and "
            "carry mass before purchase."
        ),
        records=records,
        constraints=[
            f"Retain a pack only when cycle life is at least {min_cycles}.",
            f"Retain a pack only when carry mass is at most {max_mass}.",
            "Among retained packs, choose the pack with the smallest cost.",
            "Return the chosen pack identifier.",
        ],
        objective="Select the lowest-cost usable battery pack.",
        quantity="pack",
        payload=payload,
    )


def _verify_sf12(payload: dict[str, Any]) -> dict[str, Any]:
    usable = [
        p
        for p in payload["packs"]
        if p["cycles"] >= payload["min_cycles"] and p["mass"] <= payload["max_mass"]
    ]
    if not usable:
        return _status_from_candidates([])
    best = min(p["cost"] for p in usable)
    return _status_from_candidates(
        [{"pack": p["name"]} for p in usable if p["cost"] == best]
    )


def _sf13(feasibility: str) -> dict[str, Any]:
    gauges = {
        "solvable": [(10, 12), (11, 13), (11, 11)],
        "infeasible": [(10, 11), (14, 15), (12, 13)],
        "ambiguous": [(10, 14), (11, 13), (10, 15)],
    }[feasibility]
    payload = {"gauges": gauges}
    records = [
        f"Gauge G{i} reads {_range_text(lo, hi)}."
        for i, (lo, hi) in enumerate(gauges, start=1)
    ]
    records.append("The tank level is an integer litre value.")
    return {
        "setting": "A simulated tank report combines three gauge intervals.",
        "records": records,
        "constraints": [
            "The tank level must lie inside every gauge interval.",
            "The tank level is an integer.",
            "Report the tank level in litres.",
            "Do not invent a reading outside the listed intervals.",
        ],
        "objective": "Compute the tank level in litres.",
        "quantity": "tank_level",
        "payload": payload,
    }


def _verify_sf13(payload: dict[str, Any]) -> dict[str, Any]:
    lo = max(a for a, _ in payload["gauges"])
    hi = min(b for _, b in payload["gauges"])
    if lo > hi:
        return _status_from_candidates([])
    return _status_from_candidates([{"tank_level": n} for n in range(lo, hi + 1)])


def _sf14(feasibility: str) -> dict[str, Any]:
    bits = {
        "solvable": [(1, 1), (0, 0), (0, 1)],
        "infeasible": [(1, 1), (0, 0), (0, 0)],
        "ambiguous": [(1, 1), (0, 1), (0, 1)],
    }[feasibility]
    parity = "even"
    payload = {"bits": bits, "parity": parity}
    records = [
        f"Bit R{i} is {_range_text(lo, hi)}."
        for i, (lo, hi) in enumerate(bits, start=1)
    ]
    records.append("The register parity is even.")
    return {
        "setting": "A simulated controller reconstructs a three-bit register.",
        "records": records,
        "constraints": [
            "Each bit is 0 or 1.",
            "The three bits must match the listed bit windows.",
            "The number of 1 bits is even.",
            "Report the register as a three-character bit string.",
        ],
        "objective": "Compute the three-bit register string.",
        "quantity": "register",
        "payload": payload,
    }


def _verify_sf14(payload: dict[str, Any]) -> dict[str, Any]:
    candidates = []
    for bits in itertools.product((0, 1), repeat=3):
        if any(
            bits[i] < payload["bits"][i][0] or bits[i] > payload["bits"][i][1]
            for i in range(3)
        ):
            continue
        ones = sum(bits)
        even = ones % 2 == 0
        if payload["parity"] == "even" and not even:
            continue
        if payload["parity"] == "odd" and even:
            continue
        candidates.append({"register": "".join(str(b) for b in bits)})
    return _status_from_candidates(candidates)


def _sf15(feasibility: str) -> dict[str, Any]:
    ranges = {
        "solvable": ((4, 6), (6, 8)),
        "infeasible": ((4, 5), (7, 8)),
        "ambiguous": ((4, 7), (5, 8)),
    }[feasibility]
    payload = {"range_a": ranges[0], "range_b": ranges[1]}
    return {
        "setting": "A simulated counter reconciles two independent estimator ranges.",
        "records": [
            f"Estimator A reports {_range_text(*payload['range_a'])}.",
            f"Estimator B reports {_range_text(*payload['range_b'])}.",
            "The count is an integer.",
            "Both estimators refer to the same count.",
        ],
        "constraints": [
            "The count must lie inside the estimator A range.",
            "The count must lie inside the estimator B range.",
            "The count is an integer.",
            "Report the count.",
        ],
        "objective": "Compute the reconciled integer count.",
        "quantity": "count",
        "payload": payload,
    }


def _verify_sf15(payload: dict[str, Any]) -> dict[str, Any]:
    lo = max(payload["range_a"][0], payload["range_b"][0])
    hi = min(payload["range_a"][1], payload["range_b"][1])
    if lo > hi:
        return _status_from_candidates([])
    return _status_from_candidates([{"count": n} for n in range(lo, hi + 1)])


def _sf16(feasibility: str) -> dict[str, Any]:
    sets = {
        "solvable": [("A",), ("C",), ("G",), ("T",)],
        "infeasible": [("A",), ("C",), ("G",), ()],
        "ambiguous": [("A", "C"), ("C",), ("G",), ("T",)],
    }[feasibility]
    payload = {"position_sets": [list(s) for s in sets]}
    records = [
        (
            f"Position {i} candidate letters are "
            + (", ".join(letters) if letters else "none listed")
            + "."
        )
        for i, letters in enumerate(sets, start=1)
    ]
    return {
        "setting": "A simulated decoder reconstructs a four-character code.",
        "records": records,
        "constraints": [
            "Each position uses exactly one listed candidate letter.",
            "A position with no listed candidate letter cannot be filled.",
            "The code uses the four positions in order.",
            "Report the four-character code.",
        ],
        "objective": "Compute the four-character code.",
        "quantity": "code",
        "payload": payload,
    }


def _verify_sf16(payload: dict[str, Any]) -> dict[str, Any]:
    sets = payload["position_sets"]
    if any(len(s) == 0 for s in sets):
        return _status_from_candidates([])
    candidates = [
        {"code": "".join(combo)} for combo in itertools.product(*sets)
    ]
    return _status_from_candidates(candidates)
