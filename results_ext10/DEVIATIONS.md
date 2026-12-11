# Extension D: deviations from ext10/PLAN_DELAYCHANGE.md

1. **Restarted training attempts (procedure, no effect on results).** The first attempts of seeds 6100 and 6101 were
   started as detached processes, which this environment may stop when a session goes idle. I stopped them about 15
   seconds after launch (15:58:58 and 15:59:00 UTC; claims released at 15:59:13, `train/attempts.log`). Within those
   seconds they may have completed a few of their 500 updates. A run saves nothing until it has used its full budget,
   so nothing from these attempts was written, kept or used. Both runs then restarted from the beginning with the
   same seed, initial state and configuration, and completed the full 3,000,000 interactions
   (`train/FRS_6100.json` and `train/FRS_6101.json`, attempt 2). No outcome was looked at before or after the
   restart. Training is deterministic given the seed (development check 6 replays a run exactly; the twenty reruns of
   Extension L reproduced their stored final policies exactly), so the restarts reproduce the runs they replace.
   (An earlier version of this note said the attempts were stopped "before any update"; that was not established
   and is corrected here.)

2. **Presentation figure (added after the analysis).** `ext10/present10.py` redraws `fig_delaychange.png` from the
   same stored data with plain tick labels in newtons and a fitted y range, as
   `fig_delaychange_presentation.png`. It computes nothing new. The frozen `ext10/analyze10.py` and its figure are
   unchanged.
