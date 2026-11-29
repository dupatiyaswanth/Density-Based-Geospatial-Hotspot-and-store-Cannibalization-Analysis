### Key Quantitative Findings (Bengaluru, N = 19,988 Orders)
1. **Top Density Hotspots (DBSCAN):** Discovered **7 dense hotspots**; largest cluster (Cluster 0) concentrates **15,899 orders** (79.5% of city demand) at **75 orders/km²**.
2. **Unserviceable Fringe Orders:** **2,152 orders (10.77%)** fall in low-density DBSCAN noise **and** lie > 3.0 km from any dark store, representing **₹980,305** (9.94% of GMV) in high-SLA-cost or unserviceable fringe demand.
3. **Ambiguous Soft-Overlap Demand (GMM, K=7):** **3,618 non-noise orders (20.37%)** sit in contested overlap corridors (`max_prob < 0.7` or `second_prob > 0.2`).
4. **Most Cannibalized Dark-Store Pairs:**
   - **#1:** `DS_01` (Koramangala Hub) ↔ `DS_02` (HSR Sector 2 Hub) — distance **2.49 km**, Cannibalization Index = **0.757**, **2884 orders** & **₹1,461,868** at risk → *High Cannibalization — Merge or Relocate*.
   - **#2:** `DS_01` (Koramangala Hub) ↔ `DS_03` (Indiranagar 100ft Hub) — distance **4.11 km**, Cannibalization Index = **0.460**, **₹898,443** at risk → *High Cannibalization — Merge or Relocate*.
5. **Under-Served Expansion Candidates:** **Zone 2** (1,984 orders, ₹1,006,086 revenue, 7.19 km from DS_04).

### Actionable Dark-Store Network Recommendations
- **Rebalance / Consolidate Overlapping Hubs:** Trim service radii or shift `DS_02` outward toward South-East ORR corridors to cut duplicate rider dispatches with `DS_01`.
- **Open New Dark Store in Whitefield:** Launch a dedicated 3.0 km hub near the eastern underserved GMM centroid to capture high-value demand currently incurring >20 min delivery times.
- **Dynamic Fringe Surcharge / Batching:** Enforce scheduled slot batching or minimum basket thresholds on the 2,152 flagged fringe orders instead of 10-minute SLA promises.

### Limitations & Next Steps
- **Limitations:** Analysis relies on synthetic Bengaluru demand, assumes elliptical Gaussian sub-markets, and uses geodesic Haversine / UTM distance rather than congested road-network travel time.
- **Next Steps:** Integrate OSRM/Google road-network travel-time isochrones, evaluate **HDBSCAN** for variable-density micro-clusters and **Bayesian Dirichlet-Process GMM** for automatic $K$ inference, and couple spatial zones with hourly demand forecasting.