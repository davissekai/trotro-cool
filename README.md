# TrotroCool-48 — Digital Prototype for Accra Trotro Cooling

A physics-grounded, parametric **digital prototype** tackling unbearable heat inside packed Mercedes-Benz Sprinter, Toyota Coaster, and Toyota HiAce trotro minibuses stuck in 30–60 minute stationary Accra traffic jams (`34 °C`, `65–75% RH`, `900 W/m²` solar, `0 km/h`).

> **Current Phase:** Working Digital Prototype (Physics Simulations + Parametric 3D CAD + Blender Studio Renders + Interactive Three.js 3D & Strip-Down Explorer). Manufacturing/PCB fab packages are intentionally paused pending V1 vs. "Trotro-Lite" V2 product-direction review.

---

## Plain-English Summary: What We Built & Learned

1. **Why normal car A/C & water coolers fail in Accra traffic:**
   - A packed 23-seat Sprinter in Accra midday sun absorbs **`11.0 kW`** of heat. Without cooling, the cabin climbs to **`52.9 °C`** during a 60-minute standstill jam.
   - Belt-driven engine A/C loses half its capacity at idle (`800 rpm`) and overheats older engines. Evaporative ("water/ice") coolers fail because Accra coastal air is already `65–75%` humid.
2. **V1 Full Prototype (`TrotroCool-48`):**
   - **Double-roof shade + clear heat-blocking tint + roof insulation + fresh-air heat saver (ERV)** cuts heat load by **`43.6%`** (`11.0 kW → 6.22 kW`).
   - **Low-profile rooftop electric 48V cooling pod (`225 mm` tall)** blows cool, dry air through **dual left/right overhead ducts & 14 aimable personal jets**—holding **`26.4 °C`** cabin air that **feels like `22.6 °C`** on skin, keeping `CO₂ ≤ 1,927 ppm`, and running **`128 min`** even with the engine completely OFF.
3. **Strip-Down Sensitivity Finding (Making It Practical & Cheaper for Accra):**
   - **V2A — Drop the Solar Panel → Plain White Aluminum "Safari Shade Roof" (★ Best Value):** Keeps **100% of the cooling** (`26.4 °C` / `22.6 °C` feels-like), drops **`12 kg`** and **`~$740`**, removes rooftop solar theft risk, still runs **`97 min`** engine-OFF and survives a full 14-hour Accra shift.
   - **V2B — "Trotro-Lite" (Safari Shade + Single 4.2 kW Sleeper Pod + 2.5 kWh Battery, `~$2,740`):** Cuts cost in more than half and works cleanly for **10–15 seat HiAce / off-peak routes**, while proving honestly that a packed 23-seat Sprinter at noon needs either the ERV or `~6–7 kW` active cooling.
   - **V0 — Safari Shade + Exhaust Fans Only (`~$800`):** Still hits **`40.6 °C`** (`37.4 °C` feels-like), proving active cooling is physically required.

---

## Repository Contents (Digital Prototype)

| Directory | Contents | Command |
| :--- | :--- | :--- |
| [`spec/`](spec/) | Single-Source-of-Truth (`system_params.json`) + Pydantic validator (49 tests) | `make verify-spec` |
| [`sim/`](sim/) | `CoolProp` psychrometrics, heat load, trade study, 60-min ODE pull-down, 14-nozzle airflow, 14-hr electrical shift & **Strip-Down sensitivity model** (`fig01`–`fig07`) | `make sim` |
| [`cad/`](cad/) | Parametric `build123d` 3D B-Rep CAD (`.step`, watertight `.stl`, `.glb`), 2D `.dxf` patterns, ISO 2768-mK PDF/SVG drawings & Blender Cycles studio renders | `make cad && make renders` |
| [`web/`](web/) | Interactive Vite + Three.js 3D CAD viewer & plain-English Accra Strip-Down Simulator | `cd web && npm run dev` |
| [`outputs/`](outputs/) | Verified `simulation_summary.json`, `fig01`–`fig07`, `cad_manifest.json`, `.step`/`.stl`/`.glb`/`.dxf`/`.pdf`, and Blender studio PNG renders | — |

---

## Quick Verification

```bash
make verify-spec   # Validate SSOT parameters & invariants
make sim           # Re-run all 7 physics & strip-down simulations + plots
make cad           # Rebuild parametric 3D STEP/STL/GLB + DXF + drawings + manifest
make renders       # Re-render 5 Blender 4.0 Cycles studio views
make test          # Run full pytest suite (spec + sim + cad)
make lint          # Run ruff across Python packages
```

To open the interactive Three.js 3D CAD viewer locally:
```bash
cd web && npm install && npm run dev
```
