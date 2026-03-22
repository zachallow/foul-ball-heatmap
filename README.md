# MLB Foul Ball Heatmap

Per-game probability heatmaps showing where foul balls are likely to land in every MLB stadium seat section.

## What It Does

Given a game's lineup, pitching rotation, and stadium, the tool:

1. Pulls historical Statcast foul ball data (via pybaseball)
2. Estimates landing locations using a physics trajectory model (projectile + drag)
3. Weights historical events by recency, pitcher/batter matchup, and pitch type
4. Generates a 2D KDE over landing points and assigns probabilities to seat sections
5. Renders a heatmap as a static PNG, interactive HTML, or JSON

## Quickstart

```bash
# Install dependencies
pip install -r requirements.txt

# Pull recent foul ball data (last 30 days, for testing)
python scripts/backfill_trajectories.py --days 30

# Generate a heatmap (PNG) for a known game
python generate_heatmap.py --game-pk 745456 --stadium fenway_park --output heatmap.png

# Or use the demo mode (synthetic data, no Statcast pull needed)
python generate_heatmap.py --demo --stadium fenway_park --output heatmap.png

# Run the API server
uvicorn foul_heatmap.api.main:app --reload
```

## Project Structure

```
foul_heatmap/
  data/          Data pipeline — Statcast ingestion, cleaning, storage
  trajectory/    Physics model — projectile + drag trajectory estimation
  stadiums/      Stadium geometry — section polygons, spatial indexing
  prediction/    Per-game predictor — matchup weighting, KDE sampling
  heatmap/       Heatmap generation — aggregation, rendering, export
  api/           FastAPI service — REST endpoints, caching
scripts/         CLI utilities — backfill, player profiles
tests/           pytest test suite
generate_heatmap.py   CLI entry point
```

## Data Sources

- **Statcast** via [pybaseball](https://github.com/jldbc/pybaseball) — free, public
- **MLB Stats API** — free, public (lineup and game metadata)
- **Stadium geometry** — hand-digitized from published seating charts

## Stadium Coverage

| Stadium | Status |
|---|---|
| Fenway Park (BOS) | ✅ MVP |
| Yankee Stadium (NYY) | ✅ MVP |
| All others | Pending digitization |

## API

```
POST /v1/heatmap/generate
GET  /v1/heatmap/{game_pk}
GET  /v1/stadiums
GET  /v1/stadiums/{stadium_id}/sections
```

See `/docs` after starting the server for full OpenAPI documentation.

## Physics Model

Foul ball trajectories are estimated using projectile motion with aerodynamic drag:

- `F_drag = 0.5 * ρ * C_d * A * v²`
- Drag coefficient C_d ≈ 0.35 (baseball, per Alan Nathan / UIUC aerodynamics research)
- Altitude adjustment for high-elevation parks (Coors Field, Chase Field)
- RK4 numerical integration via `scipy.integrate.solve_ivp`

**Note:** Statcast records contact point coordinates, not foul ball landing locations. The trajectory model estimates where the ball lands from the contact point forward. Manual calibration against broadcast footage is needed to tune drag constants for your use case.

## Prediction Model

For each projected plate appearance, historical foul events are selected using a fallback hierarchy:

1. Exact batter + pitcher combo (n > 30 events)
2. Batter + pitcher handedness
3. Batter only
4. Handedness bucket (league-average spray distribution)

Events are weighted by recency (2-season half-life exponential decay), pitch type similarity, and count situation.

## License

MIT
