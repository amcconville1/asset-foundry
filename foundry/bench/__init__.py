"""Benchmark: does the foundry help an agent build an asset from a reference image?

The same task is given to agents with and without the foundry (the arms). Each run is
measured the same way: what it cost (tokens, money, minutes, turns), whether the result
meets the case's limits, and how close it is to the reference according to blind judges.
See `bench/README.md`.
"""
