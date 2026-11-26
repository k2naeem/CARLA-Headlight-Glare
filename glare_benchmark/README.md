# Glare benchmark

Closed-loop tests of oncoming headlight glare on DeepSight's camera input.

```
glare_benchmark/
├── bench2drive_scenarios/   Bench2Drive night scenarios, run with run.py
└── custom_scenarios/        scenarios Bench2Drive cannot provide; we build these
```

**bench2drive_scenarios/** saves the Bench2Drive night routes worth testing
under glare and runs them, one route at a time, with your glare on DeepSight's
six cameras. The leaderboard's NpcAgent drives by default and records the
labels; `--driver deepsight` lets DeepSight drive
([guide](../DEEPSIGHT_GLARE_SCENARIOS.md)). See [its README](bench2drive_scenarios/README.md).

**custom_scenarios/** covers what Bench2Drive cannot guarantee: glare and the
hazard at the same moment. Two scenarios are built: a pedestrian stepping out
from behind oncoming headlights, and an oncoming car or motorcycle pulling
out of another car's glare to overtake, in one variant onto a head-on course. `run.py` runs them like Bench2Drive's
(`python run.py run glare_popout`). High beams on bends, unlit roads and fixed
oncoming stacks are still planned. Sun glare is in: `run.py run <route> --sun 1`
turns a route into a clear evening with a low sun ahead and draws its glare. See
[its README](custom_scenarios/README.md).

Everything runs on the Ubuntu GPU machine (CARLA needs Linux and an NVIDIA
GPU); copy the results to your Mac to view them.
