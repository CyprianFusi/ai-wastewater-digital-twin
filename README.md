<div align="center">
  <img src="https://raw.githubusercontent.com/CyprianFusi/ai-wastewater-digital-twin/main/assets/binati_logo.png" alt="BINATI AI Logo" width="75"/><strong></strong>

# AI-Powered Wastewater Treatment Digital Twin

Independent research demonstrator for advanced municipal wastewater treatment. **Simulation only: no real plant data, no physical equipment integration, no validated dosing recommendations.**

  _By **BINATI AInalytics**_
</div>

## Screenshots

![Dose-sensitivity](https://raw.githubusercontent.com/CyprianFusi/ai-wastewater-digital-twin/main/assets/ui_1.png)

***Figure 1. Scenario explorer and dose sensitivity.** Sliders set the simulated operating conditions, and the mechanistic, ML and hybrid models each predict removal. The chart shows predicted removal fraction against ozone dose (0–12 mg/L), with the other inputs held fixed.*

![Model-Metrics](https://raw.githubusercontent.com/CyprianFusi/ai-wastewater-digital-twin/main/assets/ui_2.png)

***Figure 2. Model accuracy, control summary and feature importance.** The hybrid model has the lowest test error (RMSE 0.012). Predictive control uses about 17% less ozone and 97% less PAC than fixed dosing, but meets the 80% removal target in only 29% of hours, against 96%. Feature importance, led by ozone, describes the random forest only.*

![Closed-loop-comparison](https://raw.githubusercontent.com/CyprianFusi/ai-wastewater-digital-twin/main/assets/ui_3.png)

***Figure 3. Closed-loop comparison over 48 simulated hours.** Removal fraction under fixed and predictive dosing. The predictive controller stays close to the 80% target, often slightly below it, while fixed dosing mostly stays above it at a higher chemical cost.*


## Quick start (Windows PowerShell / Anaconda)

```powershell
conda create -n wastewater-twin python=3.11 -y
conda activate wastewater-twin
python -m pip install -r requirements.txt
python -m pytest -q
python run.py --steps 48
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. CPU sufficient; no API key or GPU required. Run from the repository root.

## Architecture

```mermaid
flowchart TD
 A[Synthetic hourly sensor and operating data] --> B[Chronological split and median imputation]
 B --> C[Mechanistic surrogate]
 B --> D[Random forest]
 C --> E[Hybrid residual learning]
 B --> E
 E --> F[Receding horizon grid search]
 F --> G[Independent synthetic plant step]
 G --> F
 G --> H[CSV metrics and Streamlit dashboard]
 D --> H
 C --> H
```

## Research methodology

The model uses flow (m³/h), dissolved organic carbon (mg/L), UV254 absorption (1/m), nitrite (mg N/L), temperature (°C), ozone and powdered activated carbon (PAC) doses (mg/L), and previous removal fraction. The target is a synthetic aggregate removal fraction, not a specific compound or regulatory indicator.

The illustrative mechanistic surrogate computes exposure = max(ozone − 1.5 × nitrite, 0)/max(DOC, 1), then a saturating exponential response with PAC and flow terms. A first-order lag blends 35% previous state and 65% steady response. All coefficients are invented, not fitted from literature. The synthetic plant adds nonlinear UV and temperature effects; noisy observations are generated with a fixed seed. The hybrid model learns residuals relative to the surrogate. The previous state is assumed observable without error in this benchmark; this is an optimistic assumption.

The first 2,400 hourly rows train the models and the final 600 test them. No random splitting. Median imputation is fitted only on training features. The closed-loop benchmark resets each policy to the same initial state and uses the same held-out disturbance sequence. The controller uses a persistence forecast, searches constant action sequences over a four-step horizon, and applies the first action before replanning. This is a restricted MPC-style demonstration, not full nonlinear MPC. The objective penalizes squared target shortfall, dose consumption proxies and action changes. The target is soft, not guaranteed. Fixed dosing is an illustrative comparator, not an industry baseline. Energy assumes 10 kWh/kg ozone; excludes other plant loads. Hourly mass = dose × flow / 1000 kg. PAC is simplified without adsorption saturation or contact-time dynamics.

## Results (included, 48-hour synthetic run)

See results/model_metrics.csv, control_summary.csv and control.csv. The hybrid model has the lowest test RMSE in this constructed benchmark, partly because the generator shares the mechanistic structure. The predictive controller reduces chemical consumption but misses the illustrative 80% target much more frequently than the fixed policy. This is a negative control result, not evidence of superior treatment. Improve target constraints, compare at matched service levels, test uncertainty and multiple scenarios before drawing conclusions. Permutation importance describes the random forest only, not causal effects.

## Files

- twin.py: generator, mechanistic surrogate, ML and hybrid models, controller and simulator
- run.py: reproducible training, evaluation and CSV export
- app.py: interactive scenario dashboard
- tests/: reproducibility, bounds, missing-value and unit checks
- results/: generated data, predictions, metrics and policy traces

## Literature and scope

- Walpen, Joss & von Gunten (2022), Water Research 209, 117858. https://doi.org/10.1016/j.watres.2021.117858 — UV absorbance and electron-donating capacity as surrogates.
- Water Research (2016), https://doi.org/10.1016/j.watres.2016.08.010 — UV absorption for ozone process control under variable nitrite.
- Altmann et al. (2016), https://www.sciencedirect.com/science/article/pii/S0043135416301282 — UV254 monitoring of PAC treatment.
- Stuttgart vacancy: https://www.stellenwerk.de/stuttgart/wissenschaftlicher-mitarbeitin-koms-bw-mwd-datengetriebene-verfahrensinnovationsensorikki-261211-281364

These sources motivate feature selection, not the numerical coefficients or results. No institutional affiliation is implied.

## Next research steps

Obtain authorized plant data and compound-specific laboratory measurements; assess sensor drift, fouling, missingness and lag; calibrate mechanistic kinetics; validate across plants and seasons; incorporate by-products (including bromate), PAC adsorption dynamics and uncertainty; compare constrained MPC and feedback baselines at matched removal; obtain domain expert review. No real-world actuation is implemented.
